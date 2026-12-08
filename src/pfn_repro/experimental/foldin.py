"""Fold-in operators for PFNs (issue #9; design notes in docs/design/foldin_operator.md).

E0, a single memory: `EncDecPFN`. The context runs through a self-attention stack (the encoder); queries
then read only its final output M_D, never the per-layer context states that a standard PFN's queries see.
- `tie_decoder=True`: decoder layer l *is* encoder layer l (`PFNBlock` weights shared). With
  `read="per_layer"` it is exactly the frozen `surrogates.pfn.PFN` (tested), so `read="final"` is an
  equal-parameter, equal-FLOP twin that differs only in what the queries read.
- `tie_decoder=False`: a separate decoder stack (equal FLOPs, more parameters).

E1, a fixed-point encoder: `FixedPointPFN`. Context tokens get a per-token embedding e (linear + MLP prelude,
so e_i depends only on z_i), then one weight-tied block f is iterated with damping alpha and input injection:

    h <- (1 - alpha) h + alpha f(h, e),   f(h, e) = LN(u + FF(LN u)),  u = LN(h + e + Attn(LN(h + e)))

(post- and pre-norm, "sandwich"; spectral norm on W_Q and W_K). The memory is LN(h*) at the fixed point
h* = f(h*, e). A fold-in appends the new token (state 0) to the old solution and iterates again. The decoder
is an untied stack of cross-attention blocks reading the memory.

`n_loop_layers` > 1 makes f a stack of distinct blocks per loop (capacity ablation); `FoldinTrainer(fold_in=False)`
trains the loop encoder alone on cold solves (follow-up, notebook 08).

`FoldinTrainer` trains `FixedPointPFN` on insertion steps (design notes, Training): per batch a cold solve of
the full context (random K_cold, zero or random init) and a warm fold-in of the last k_new points into a
detached, cold-solved memory of the rest (random K_warm); loss = NLL(warm) + NLL(cold)
+ lam * KL(cold.detach() || warm). Truncated BPTT through the last `bptt` loops of each solve.
"""

import math

import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import spectral_norm

from pfn_repro.objectives.bar_distribution import BarDistribution, uniform_bin_borders
from pfn_repro.surrogates.pfn import MaskedMHA, PFNBlock, _pad_and_rescale_features
from pfn_repro.training.trainer import PFNTrainer


def _features(x: torch.Tensor, max_x_dim: int, n_features: torch.Tensor | None) -> torch.Tensor:
    if n_features is None:
        n_features = x.new_full((x.shape[0],), x.shape[-1])
    return _pad_and_rescale_features(x, max_x_dim, n_features)


def _self_half(block: nn.Module, h: torch.Tensor) -> torch.Tensor:
    """The context half of a `PFNBlock` (identical arithmetic to `PFNBlock.forward`'s train path)."""
    h = h + block.attn(block.ln1(h))
    return h + block.ff(block.ln2(h))


def _cross_half(block: nn.Module, q: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
    """The query half of a `PFNBlock`, reading `mem` (the same layer's context states in a standard PFN)."""
    q = q + block.attn(block.ln1(q), kv_input=block.ln1(mem))
    return q + block.ff(block.ln2(q))


class EncDecPFN(nn.Module):
    def __init__(
        self,
        max_x_dim: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 256,
        n_bins: int = 64,
        tie_decoder: bool = True,
        read: str = "final",
    ) -> None:
        super().__init__()
        if read not in ("final", "per_layer"):
            raise ValueError(read)
        if read == "per_layer" and not tie_decoder:
            raise ValueError("read='per_layer' is the standard PFN and needs tie_decoder=True")
        self.max_x_dim, self.tie_decoder, self.read = max_x_dim, tie_decoder, read
        self.train_embed = nn.Linear(max_x_dim + 1, d_model)
        self.test_x_embed = nn.Linear(max_x_dim, d_model)
        self.test_placeholder = nn.Parameter(torch.zeros(d_model))
        self.blocks = nn.ModuleList([PFNBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.dec_blocks = (
            None if tie_decoder else nn.ModuleList([PFNBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        )
        self.out_ln = nn.LayerNorm(d_model)
        self.out_head = nn.Linear(d_model, n_bins)
        self.bar_dist = BarDistribution(uniform_bin_borders(n_bins))

    def encode(self, x_train, y_train, n_features=None) -> list[torch.Tensor]:
        """-> the context states entering each layer, plus the final one (M_D = last element)."""
        x = _features(x_train, self.max_x_dim, n_features)
        h = self.train_embed(torch.cat([x, y_train.unsqueeze(-1)], dim=-1))
        states = [h]
        for block in self.blocks:
            h = _self_half(block, h)
            states.append(h)
        return states

    def decode(self, states: list[torch.Tensor] | torch.Tensor, x_test, n_features=None) -> torch.Tensor:
        mem = states[-1] if isinstance(states, list) else states
        q = self.test_x_embed(_features(x_test, self.max_x_dim, n_features)) + self.test_placeholder
        dec = self.blocks if self.dec_blocks is None else self.dec_blocks
        for i, block in enumerate(dec):
            kv = states[i] if self.read == "per_layer" else mem
            q = _cross_half(block, q, kv)
        return self.out_head(self.out_ln(q))

    def forward(self, x_train, y_train, x_test, n_features=None) -> torch.Tensor:
        return self.decode(self.encode(x_train, y_train, n_features), x_test, n_features)


class LoopBlock(nn.Module):
    """f(h, e): one weight-tied context block with input injection and sandwich normalisation."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, spectral_qk: bool = True) -> None:
        super().__init__()
        self.attn = MaskedMHA(d_model, n_heads)
        if spectral_qk:
            spectral_norm(self.attn.q_proj)
            spectral_norm(self.attn.k_proj)
        self.ln_a_in, self.ln_a_out = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.ln_f_in, self.ln_f_out = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, h: torch.Tensor, e: torch.Tensor | None = None) -> torch.Tensor:
        u = h if e is None else h + e
        u = self.ln_a_out(u + self.attn(self.ln_a_in(u)))
        return self.ln_f_out(u + self.ff(self.ln_f_in(u)))


class FixedPointPFN(nn.Module):
    def __init__(
        self,
        max_x_dim: int,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        n_bins: int = 64,
        n_dec_layers: int = 4,
        alpha: float = 0.5,
        spectral_qk: bool = True,
        k_eval: int = 32,
        init_std: float = 1.0,
        n_loop_layers: int = 1,
        fold_mode: str = "append",
    ) -> None:
        super().__init__()
        if fold_mode not in ("append", "belief", "twoway"):
            raise ValueError(fold_mode)
        self.fold_mode = fold_mode
        self.max_x_dim, self.alpha, self.k_eval, self.init_std = max_x_dim, alpha, k_eval, init_std
        self.train_embed = nn.Linear(max_x_dim + 1, d_model)
        self.prelude = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model)
        )
        self.phi = LoopBlock(d_model, n_heads, d_ff, spectral_qk)
        # n_loop_layers > 1: f is a stack of distinct blocks (the first gets the injection), still weight-tied
        # across loops: the capacity ablation of E1(d)
        self.phi_extra = nn.ModuleList(
            [LoopBlock(d_model, n_heads, d_ff, spectral_qk) for _ in range(n_loop_layers - 1)]
        )
        self.mem_ln = nn.LayerNorm(d_model)
        # How new points enter a converged memory (fold_in / fold_step; Phase 2 of the follow-up plan):
        # append: new tokens start at state 0, then the cold map f loops over all tokens (pilot);
        # belief: as append, but a new token starts from the model's current belief at its location: the decoder's
        #   final hidden state at x_new under the old memory (the state the bar head reads; cached from the query in
        #   a sequential process, else one decoder pass), mapped by a zero-initialised linear map (so the mode
        #   starts out identical to append). Same map f, hence the same fixed point: only the path changes;
        # twoway: new tokens read [context; new] by cross-attention, then the context reads the new tokens: O(n k)
        #   per loop instead of O(n^2), but the fixed point of a different map (consistency must be learned).
        if fold_mode == "belief":
            self.belief_proj = nn.Linear(d_model, d_model)
            nn.init.zeros_(self.belief_proj.weight)
            nn.init.zeros_(self.belief_proj.bias)
        if fold_mode == "twoway":
            self.fold_z, self.fold_c = PFNBlock(d_model, n_heads, d_ff), PFNBlock(d_model, n_heads, d_ff)
            self.fold_ln_z, self.fold_ln_c = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.test_x_embed = nn.Linear(max_x_dim, d_model)
        self.test_placeholder = nn.Parameter(torch.zeros(d_model))
        self.dec_blocks = nn.ModuleList([PFNBlock(d_model, n_heads, d_ff) for _ in range(n_dec_layers)])
        self.out_ln = nn.LayerNorm(d_model)
        self.out_head = nn.Linear(d_model, n_bins)
        self.bar_dist = BarDistribution(uniform_bin_borders(n_bins))

    # --- encoder -------------------------------------------------------------------------------------
    def inject(self, x_train, y_train, n_features=None) -> torch.Tensor:
        """e: [B, N, D], per token (e_i depends only on (x_i, y_i))."""
        x = _features(x_train, self.max_x_dim, n_features)
        t = self.train_embed(torch.cat([x, y_train.unsqueeze(-1)], dim=-1))
        return t + self.prelude(t)

    def init_state(self, e: torch.Tensor, mode: str = "zero", generator: torch.Generator | None = None):
        if mode == "zero":
            return torch.zeros_like(e)
        if mode == "random":
            z = torch.randn(e.shape, generator=generator, device="cpu" if generator is not None else e.device)
            return (z.to(e.device, e.dtype)) * self.init_std
        raise ValueError(mode)

    def f(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        h = self.phi(h, e)
        for block in self.phi_extra:
            h = block(h)
        return h

    def step(self, h: torch.Tensor, e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One damped loop -> (new state, relative residual ||f(h) - h|| / ||f(h)|| per batch item)."""
        fh = self.f(h, e)
        res = (fh - h).flatten(1).norm(dim=1) / fh.flatten(1).norm(dim=1).clamp_min(1e-8)
        return (1 - self.alpha) * h + self.alpha * fh, res

    def solve(self, e, h0, K: int, grad_last: int | None = None, trace: bool = False):
        """K loops from h0. grad_last: backpropagate only through the last `grad_last` loops (truncated BPTT).
        -> (h, residual of the last loop [B]) or, with trace, (h, residuals [K, B])."""
        return self._iterate(lambda h: self.step(h, e), e, h0, K, grad_last, trace)

    # --- fold-in -------------------------------------------------------------------------------------
    def fold_init(self, h_old: torch.Tensor, e_new: torch.Tensor, x_new=None, n_features=None) -> torch.Tensor:
        """The start state of a fold-in: the old memory's states plus the new tokens' start states.
        belief mode needs x_new (the new points' locations); the belief is treated as a cached input (no gradient)."""
        if self.fold_mode == "belief":
            if x_new is None:
                raise ValueError("fold_mode='belief' needs x_new")
            with torch.no_grad():
                b = self.decode_hidden(self.memory(h_old), x_new, n_features)
            start = self.belief_proj(b.to(e_new.dtype))
        else:
            start = torch.zeros_like(e_new)
        return torch.cat([h_old, start], 1)

    def fold_step(self, h: torch.Tensor, e: torch.Tensor, n_old: int) -> tuple[torch.Tensor, torch.Tensor]:
        """One fold-in loop on [old; new] states (the first n_old tokens are the old context)."""
        if self.fold_mode != "twoway":
            return self.step(h, e)
        hc, hz = h[:, :n_old], h[:, n_old:]
        qz = hz + e[:, n_old:]
        uz = self.fold_ln_z(_cross_half(self.fold_z, qz, torch.cat([hc, qz], 1)))
        uc = self.fold_ln_c(_cross_half(self.fold_c, hc, uz))
        fh = torch.cat([uc, uz], 1)
        res = (fh - h).flatten(1).norm(dim=1) / fh.flatten(1).norm(dim=1).clamp_min(1e-8)
        return (1 - self.alpha) * h + self.alpha * fh, res

    def fold_in(
        self,
        h_old,
        e,
        n_old: int,
        K: int,
        grad_last: int | None = None,
        trace: bool = False,
        x_new=None,
        n_features=None,
    ):
        """Fold the tokens e[:, n_old:] into the memory states h_old of e[:, :n_old] with K loops (x_new: the new
        points' locations, needed by fold_mode='belief')."""
        h0 = self.fold_init(h_old, e[:, n_old:], x_new, n_features)
        return self._iterate(lambda h: self.fold_step(h, e, n_old), e, h0, K, grad_last, trace)

    @staticmethod
    def _iterate(step, e, h0, K: int, grad_last: int | None, trace: bool):
        h, res, hist = h0, e.new_full((e.shape[0],), float("nan")), []
        for k in range(K):
            if grad_last is not None and k < K - grad_last:
                with torch.no_grad():
                    h, res = step(h)
            else:
                h, res = step(h)
            if trace:
                hist.append(res.detach())
        return (h, torch.stack(hist)) if trace else (h, res)

    def memory(self, h: torch.Tensor) -> torch.Tensor:
        return self.mem_ln(h)

    # --- decoder -------------------------------------------------------------------------------------
    def decode_hidden(self, mem: torch.Tensor, x_test, n_features=None) -> torch.Tensor:
        """The decoder's final hidden state at x_test (what the bar head reads): the belief at x_test."""
        q = self.test_x_embed(_features(x_test, self.max_x_dim, n_features)) + self.test_placeholder
        for block in self.dec_blocks:
            q = _cross_half(block, q, mem)
        return self.out_ln(q)

    def decode(self, mem: torch.Tensor, x_test, n_features=None) -> torch.Tensor:
        return self.out_head(self.decode_hidden(mem, x_test, n_features))

    def forward(self, x_train, y_train, x_test, n_features=None, K: int | None = None) -> torch.Tensor:
        """A cold solve from zero with K (default k_eval) loops, then the decoder."""
        e = self.inject(x_train, y_train, n_features)
        h, _ = self.solve(e, self.init_state(e), K or self.k_eval)
        return self.decode(self.memory(h), x_test, n_features)


def bar_kl(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    """KL(p || q) between bar distributions with the same borders (bin widths cancel), per test point."""
    lp, lq = logits_p.float().log_softmax(-1), logits_q.float().log_softmax(-1)
    return (lp.exp() * (lp - lq)).sum(-1)


# --- coherence: the martingale property of the update (design notes, "Assessment after the pilot", A) ----------
def bar_cdf_bins(bar_dist, logits: torch.Tensor) -> torch.Tensor:
    """CDF at the upper bin borders: [..., n_bins]."""
    return torch.cumsum(torch.softmax(logits.float(), -1), -1)


def cramer_split(bar_dist, logits_p: torch.Tensor, logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    """Unbiased estimate of the squared Cramer distance between the predictive p and the average of its updates.
    logits_p: [B, N, bins] (held fixed); logits_a, logits_b: [B, M, N, bins], two independent halves of the sampled
    updates. <F_p - mean_A F, F_p - mean_B F> (weighted by bin widths) has expectation ||F_p - E F||^2: a plug-in
    distance to an M-sample mean would be biased upward by the samples' spread (and push towards ignoring data)."""
    w = bar_dist.bucket_widths
    fp = bar_cdf_bins(bar_dist, logits_p).detach()
    fa = bar_cdf_bins(bar_dist, logits_a).mean(1)
    fb = bar_cdf_bins(bar_dist, logits_b).mean(1)
    return ((fp - fa) * (fp - fb) * w).sum(-1).mean()


def update_logits(model, batch: dict, x_q: torch.Tensor, y_new: torch.Tensor, h_old=None, K: int = 8, grad_last=None):
    """Predictives after one observation: p(. | D + (x_q, y_m), x_test) for every sample m.
    batch: x_train [B, n, d], y_train [B, n], x_test [B, Nt, d], n_features [B]; x_q [B, 1, d]; y_new [B, M].
    A FixedPointPFN folds (x_q, y_m) into the memory states h_old (of D, required) with K loops; any other surrogate
    re-runs with (x_q, y_m) appended to its context. -> logits [B, M, Nt, bins]."""
    x, y, xt, nf = batch["x_train"], batch["y_train"], batch["x_test"], batch["n_features"]
    B, M = y_new.shape
    rep = lambda t: t.repeat_interleave(M, 0)  # noqa: E731
    xq = rep(x_q)
    yq = y_new.reshape(B * M, 1)
    if isinstance(model, FixedPointPFN):
        if h_old is None:
            raise ValueError("FixedPointPFN updates need the memory states of D")
        e = model.inject(torch.cat([rep(x), xq], 1), torch.cat([rep(y), yq], 1), rep(nf))
        h, _ = model.fold_in(rep(h_old), e, x.shape[1], K, grad_last=grad_last, x_new=xq, n_features=rep(nf))
        logits = model.decode(model.memory(h), rep(xt), rep(nf))
    else:
        logits = model(torch.cat([rep(x), xq], 1), torch.cat([rep(y), yq], 1), rep(xt), n_features=rep(nf))
    return logits.reshape(B, M, *logits.shape[1:])


class MartingaleMixin:
    """Adds lam_mart * L_mart to the NLL. L_mart: for mart_batch functions of the batch, one query x_q (a random test
    point), 2 * mart_half samples y_m ~ p(. | D, x_q) (no gradient through the sampling); the update predictives on
    all test points must average back to p(. | D, x_test) (`cramer_split`, the current predictive held fixed)."""

    def _mart_init(self, lam_mart: float, mart_batch: int, mart_half: int, mart_k: int) -> None:
        self.lam_mart, self.mart_batch, self.mart_half, self.mart_k = lam_mart, mart_batch, mart_half, mart_k
        self._mgen = torch.Generator().manual_seed(self.seed + 104729)  # type: ignore[attr-defined]
        self._mart_log: dict[str, float] = {}

    def mart_loss(self, batch: dict, logits: torch.Tensor, h_old=None, grad_last=None) -> torch.Tensor:
        model = self.model  # type: ignore[attr-defined]
        b = min(self.mart_batch, batch["x_train"].shape[0])
        sub = {k: v[:b] for k, v in batch.items()}
        nt = sub["x_test"].shape[1]
        j = int(torch.randint(0, nt, (1,), generator=self._mgen).item())
        x_q = sub["x_test"][:, j : j + 1]
        lp = logits[:b].detach()
        y_new = model.bar_dist.sample(lp[:, j].float(), 2 * self.mart_half, generator=self._mgen)
        upd = update_logits(model, sub, x_q, y_new, None if h_old is None else h_old[:b], self.mart_k, grad_last)
        l_mart = cramer_split(model.bar_dist, lp, upd[:, : self.mart_half], upd[:, self.mart_half :])
        self._mart_log = {"mart/cramer": float(l_mart.detach())}
        return l_mart


class FoldinTrainer(MartingaleMixin, PFNTrainer):
    """PFNTrainer for `FixedPointPFN` on insertion steps (module docstring). Logged `nll/train` is the total loss."""

    def __init__(
        self,
        *args,
        k_cold: tuple[int, int] = (2, 16),
        k_warm: tuple[int, int] = (1, 8),
        max_new: int = 4,
        bptt: int = 5,
        lam_kl: float = 1.0,
        p_random_init: float = 0.5,
        fold_in: bool = True,
        lam_mart: float = 0.0,
        mart_batch: int = 16,
        mart_half: int = 4,
        mart_k: int = 8,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._mart_init(lam_mart, mart_batch, mart_half, mart_k)
        self.fold_in = fold_in  # False: cold solves only, loss = NLL(cold) (the loop encoder alone)
        self.k_cold, self.k_warm = tuple(k_cold), tuple(k_warm)
        self.max_new, self.bptt, self.lam_kl, self.p_random_init = max_new, bptt, lam_kl, p_random_init
        self._kgen = torch.Generator().manual_seed(self.seed + 7919)
        self._aux: dict[str, torch.Tensor] = {}

    def _randint(self, lo: int, hi: int) -> int:
        return int(torch.randint(lo, hi + 1, (1,), generator=self._kgen).item())

    def _init(self, m: FixedPointPFN, e: torch.Tensor) -> torch.Tensor:
        mode = "random" if torch.rand(1, generator=self._kgen).item() < self.p_random_init else "zero"
        return m.init_state(e, mode, generator=self._kgen)

    def forward(self, batch: dict) -> torch.Tensor:
        m: FixedPointPFN = self.model  # type: ignore[assignment]
        x, y, xt, nf = batch["x_train"], batch["y_train"], batch["x_test"], batch["n_features"]
        n = x.shape[1]
        e = m.inject(x, y, nf)
        k_c = self._randint(*self.k_cold)
        h_c, res_c = m.solve(e, self._init(m, e), k_c, grad_last=self.bptt)
        logits_cold = m.decode(m.memory(h_c), xt, nf)
        aux = {"res_cold": res_c.float().mean().detach(), "K_cold": torch.tensor(float(k_c))}
        if self.fold_in and n >= 2:
            k_new = self._randint(1, min(self.max_new, n - 1))
            e_old = e[:, : n - k_new]
            with torch.no_grad():
                h_old, _ = m.solve(e_old, self._init(m, e_old), self._randint(*self.k_cold))
            k_w = self._randint(*self.k_warm)
            h_w, res_w = m.fold_in(
                h_old, e, n - k_new, k_w, grad_last=self.bptt, x_new=x[:, n - k_new :], n_features=nf
            )
            logits = m.decode(m.memory(h_w), xt, nf)
            kl = bar_kl(logits_cold.detach(), logits).mean()
            aux.update(res_warm=res_w.float().mean().detach(), K_warm=torch.tensor(float(k_w)))
        else:
            logits, kl = logits_cold, logits_cold.new_zeros(())
        self._aux = dict(aux, logits_cold=logits_cold, kl=kl, h_cold=h_c, batch=batch)
        return logits

    def loss(self, logits: torch.Tensor, y_te: torch.Tensor) -> torch.Tensor:
        nll_c = self.bar_dist(self._aux["logits_cold"].float(), y_te).mean()
        self._aux.update(nll_cold=nll_c.detach())
        self._mart_log = {}
        mart = nll_c.new_zeros(())
        if self.lam_mart > 0:  # updates fold into the (detached) cold memory of D
            h_old = self._aux["h_cold"].detach()
            mart = self.lam_mart * self.mart_loss(self._aux["batch"], self._aux["logits_cold"], h_old, self.bptt)
        if not self.fold_in:  # logits are the cold logits
            self._aux.pop("kl", None)
            return nll_c + mart
        nll_w = self.bar_dist(logits.float(), y_te).mean()
        self._aux.update(nll_warm=nll_w.detach())
        return nll_w + nll_c + self.lam_kl * self._aux["kl"] + mart

    @property
    def log_extra(self) -> dict[str, float]:
        out = {}
        for k in ("nll_warm", "nll_cold", "kl", "res_cold", "res_warm", "K_cold", "K_warm"):
            if k in self._aux:
                v = float(self._aux[k].detach().float().item())
                if math.isfinite(v):
                    out[f"foldin/{k}"] = v
        return {**out, **self._mart_log}


class MartingaleTrainer(MartingaleMixin, PFNTrainer):
    """PFNTrainer + martingale loss for any re-run surrogate (the PFN + martingale-loss baseline)."""

    def __init__(self, *args, lam_mart: float = 0.0, mart_batch: int = 16, mart_half: int = 4, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._mart_init(lam_mart, mart_batch, mart_half, 0)
        self._batch: dict = {}

    def forward(self, batch: dict) -> torch.Tensor:
        self._batch = batch
        return self.model(**batch)

    def loss(self, logits: torch.Tensor, y_te: torch.Tensor) -> torch.Tensor:
        nll = self.bar_dist(logits.float(), y_te).mean()
        self._mart_log = {}
        if self.lam_mart <= 0:
            return nll
        return nll + self.lam_mart * self.mart_loss(self._batch, logits)

    @property
    def log_extra(self) -> dict[str, float]:
        return dict(self._mart_log)


__all__ = [
    "EncDecPFN",
    "FixedPointPFN",
    "FoldinTrainer",
    "MartingaleTrainer",
    "bar_kl",
    "cramer_split",
    "update_logits",
]

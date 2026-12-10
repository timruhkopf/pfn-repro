"""Contraction first (#9; docs/design/foldin_operator.md, "Contraction first"): one looped stack, no decoder.

`LoopedPFN`. Context tokens get a per-token injection e_i = embed(x_i, y_i) (linear + MLP prelude), queries
e_q = embed(x_q). One weight-tied map f of `n_loop_layers` blocks is iterated with damping alpha:
    h <- (1 - alpha) h + alpha f(h, e)
Each block is the sandwich block of `foldin.LoopBlock` (spectral norm on W_Q and W_K); the injection enters the
first block of every loop. Context tokens attend to all context tokens. Queries are read-only: in each of their
own loops they attend to the context's keys/values of the last context loop (the inputs each block saw), never
to each other, and nobody attends to them. A linear bar head reads LN(h_q). Every token starts at zero.

A query solve is therefore a separate fixed-point iteration against a fixed memory (`ContextState.cache`), so
queries can be solved cold at any x after any context loop, and its cost is counted separately.

Fold-in: append the new tokens (state 0) to a context state and keep looping the same map. The fixed points are
the cold solve's.

`marker="resbias"` (the implicit, self-erasing marker): every token j carries r_j, its relative change in the
last loop, ||h_j^k - h_j^{k-1}|| / ||h_j^k|| (detached). Each head adds beta_h * r_j to the attention logits of
key j (beta_h learned, initialised at 0). Tokens that are still moving get attended to more. At a fixed point
every r_j = 0, all keys get the same bias and softmax removes it: the fixed points are exactly those of the
unmarked map, only the path changes. A new token starts at r = 1 (from state 0), a converged context at r ~ 0.

Round 2 (`fastfold`, notebook 17; notebook 16 motivated each):
- `query_depth`: queries run exactly this many loops in training and readout (a weight-tied decoder of fixed
  depth instead of a query fixed-point solve; the query solve overfitted at 32 loops, notebook 15);
- `alpha_learn`: the damping alpha = sigmoid(a) is learned (initialised at `alpha`); alpha cannot be raised after
  training (notebook 16 §4), so training has to choose it. The fixed points do not depend on alpha.
- `start`: the state a token starts from. `zero` (as before), `learned` h0 = g(e), `belief` h0 = g(e, b), b the
  (detached) query state at x_new against the old context (the model's prior guess there; b = 0 in a cold start).
  g's output layer starts at zero, so every start begins as the zero start. Fixed points are unaffected.

`ContractTrainer`: readout at several loop counts (lever 2). Per batch:
- cold: one trajectory from zero, read out at the early K in `k_cold_early` (full backprop) and at
  K_conv ~ U{k_conv} (gradient through the last `bptt` loops);
- warm: the last k_new in 1..max_new points folded into the old context solved to K_conv without gradient,
  read out at `k_warm_early` and at K_w,conv ~ U{k_conv};
- every readout solves the queries from zero: the converged readouts for K_q ~ U{k_query} loops, an early
  readout at K for max(2, min(K, K_q)) loops (early in both); gradients through the last `bptt` query loops;
  the early readouts use the first `n_test_early` test points (memory), the converged ones all;
- loss = NLL(cold, K_conv) + mean_K NLL(cold, early K) + NLL(warm, K_w,conv) + mean_K NLL(warm, early K)
  + lam_kl * KL(cold@K_conv (detached) || warm@K_w,conv).
Empty `k_cold_early` / `k_warm_early` give the final-only arm (C1).
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

from pfn_repro.experimental.foldin import _features, bar_kl
from pfn_repro.objectives.bar_distribution import BarDistribution, uniform_bin_borders
from pfn_repro.training.trainer import PFNTrainer


class BiasedAttention(nn.Module):
    """Multi-head attention with an optional additive per-head key bias [B, H, Tk]."""

    def __init__(self, d_model: int, n_heads: int, spectral_qk: bool = True) -> None:
        super().__init__()
        self.h, self.dk = n_heads, d_model // n_heads
        self.q_proj, self.k_proj = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        self.v_proj, self.out_proj = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        if spectral_qk:
            spectral_norm(self.q_proj)
            spectral_norm(self.k_proj)

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor, key_bias: torch.Tensor | None = None) -> torch.Tensor:
        B, Tq, D = q_in.shape
        Tk = kv_in.shape[1]
        q = self.q_proj(q_in).view(B, Tq, self.h, self.dk).transpose(1, 2)
        k = self.k_proj(kv_in).view(B, Tk, self.h, self.dk).transpose(1, 2)
        v = self.v_proj(kv_in).view(B, Tk, self.h, self.dk).transpose(1, 2)
        mask = None if key_bias is None else key_bias.to(q.dtype).unsqueeze(2)  # [B, H, 1, Tk]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out_proj(out.transpose(1, 2).reshape(B, Tq, D))


class Block(nn.Module):
    """Sandwich block: u = LN(x + Attn(LN x, LN kv)); out = LN(u + FF(LN u)) (as `foldin.LoopBlock`)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, spectral_qk: bool = True) -> None:
        super().__init__()
        self.attn = BiasedAttention(d_model, n_heads, spectral_qk)
        self.ln_a_in, self.ln_a_out = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.ln_f_in, self.ln_f_out = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def kv(self, u: torch.Tensor) -> torch.Tensor:
        return self.ln_a_in(u)

    def forward(self, u: torch.Tensor, kv: torch.Tensor, key_bias: torch.Tensor | None = None) -> torch.Tensor:
        u = self.ln_a_out(u + self.attn(self.ln_a_in(u), kv, key_bias))
        return self.ln_f_out(u + self.ff(self.ln_f_in(u)))


@dataclass
class ContextState:
    """A context's loop state: h [B, n, D], r [B, n] (last relative change per token), and the cache the queries
    read (per block: the normalised keys/values input [B, n, D] and the key bias [B, H, n] or None)."""

    h: torch.Tensor
    r: torch.Tensor
    cache: list[tuple[torch.Tensor, torch.Tensor | None]] | None = None
    residual: torch.Tensor | None = None  # [B], ||f(h) - h|| / ||f(h)|| of the last loop
    residual_max: torch.Tensor | None = None  # [B], max over tokens of ||f(h)_j - h_j|| / ||f(h)_j||

    def detach(self) -> "ContextState":
        c = None if self.cache is None else [(k.detach(), None if b is None else b.detach()) for k, b in self.cache]
        res = None if self.residual is None else self.residual.detach()
        return ContextState(self.h.detach(), self.r.detach(), c, res, self.residual_max)


class LoopedPFN(nn.Module):
    def __init__(
        self,
        max_x_dim: int,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 512,
        n_bins: int = 1000,
        n_loop_layers: int = 2,
        alpha: float = 0.5,
        spectral_qk: bool = True,
        marker: str = "none",
        k_eval: int = 32,
        k_query_eval: int = 16,
        query_depth: int | None = None,
        alpha_learn: bool = False,
        start: str = "zero",
    ) -> None:
        super().__init__()
        if marker not in ("none", "resbias"):
            raise ValueError(marker)
        if start not in ("zero", "learned", "belief"):
            raise ValueError(start)
        self.max_x_dim, self.marker, self.n_heads, self.start = max_x_dim, marker, n_heads, start
        self.query_depth = query_depth
        self.k_eval, self.k_query_eval = k_eval, query_depth or k_query_eval
        self.alpha_learn = alpha_learn
        if alpha_learn:
            self.alpha_logit = nn.Parameter(torch.tensor(math.log(alpha / (1 - alpha))))
        else:
            self._alpha = alpha
        if start != "zero":
            self.g = nn.Sequential(
                nn.LayerNorm(d_model * (2 if start == "belief" else 1)),
                nn.Linear(d_model * (2 if start == "belief" else 1), d_ff),
                nn.GELU(),
                nn.Linear(d_ff, d_model),
            )
            nn.init.zeros_(self.g[-1].weight)
            nn.init.zeros_(self.g[-1].bias)
        self.ctx_embed = nn.Linear(max_x_dim + 1, d_model)
        self.ctx_prelude = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model)
        )
        self.q_embed = nn.Linear(max_x_dim, d_model)
        self.q_prelude = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model)
        )
        self.blocks = nn.ModuleList([Block(d_model, n_heads, d_ff, spectral_qk) for _ in range(n_loop_layers)])
        if marker == "resbias":
            self.beta = nn.Parameter(torch.zeros(n_loop_layers, n_heads))
        self.out_ln = nn.LayerNorm(d_model)
        self.out_head = nn.Linear(d_model, n_bins)
        self.bar_dist = BarDistribution(uniform_bin_borders(n_bins))

    @property
    def n_loop(self) -> int:
        return len(self.blocks)

    @property
    def alpha(self):
        """The damping: a float, or a 0-dim tensor when learned."""
        return torch.sigmoid(self.alpha_logit) if self.alpha_learn else self._alpha

    # --- injections ----------------------------------------------------------------------------------
    def inject(self, x_train, y_train, n_features=None) -> torch.Tensor:
        t = self.ctx_embed(torch.cat([_features(x_train, self.max_x_dim, n_features), y_train.unsqueeze(-1)], -1))
        return t + self.ctx_prelude(t)

    def inject_query(self, x_test, n_features=None) -> torch.Tensor:
        t = self.q_embed(_features(x_test, self.max_x_dim, n_features))
        return t + self.q_prelude(t)

    # --- context ---------------------------------------------------------------------------------------
    def start_state(self, e: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
        """The state new tokens start from: 0, g(e) or g(e, b) (b = 0 when there is no belief)."""
        if self.start == "zero":
            return torch.zeros_like(e)
        if self.start == "learned":
            return self.g(e)
        return self.g(torch.cat([e, torch.zeros_like(e) if b is None else b], -1))

    def init_state(self, e: torch.Tensor) -> ContextState:
        """Cold start: every token at its start state and 'pending' (r = 1)."""
        return ContextState(self.start_state(e), e.new_ones(e.shape[:2]))

    def append(self, s: ContextState, new: "int | torch.Tensor", eq_new: torch.Tensor | None = None) -> ContextState:
        """Fold-in start: the new tokens after the old state (its r kept), at their start state and r = 1.
        new: the new tokens' injections e_new [B, k, D], or an int k (zero start only). eq_new: their query
        injections (needed for the belief start: the query state at x_new against s's cache, detached)."""
        B, _, D = s.h.shape
        if isinstance(new, int):
            if self.start != "zero":
                raise ValueError("a learned start needs the new tokens' injections")
            h0 = s.h.new_zeros(B, new, D)
        else:
            b = None
            if self.start == "belief":
                assert eq_new is not None, "the belief start needs the new tokens' query injections"
                with torch.no_grad():
                    b = self.query_hidden(s, eq_new, self.k_query_eval)
            h0 = self.start_state(new, b)
        return ContextState(torch.cat([s.h, h0], 1), torch.cat([s.r, s.r.new_ones(B, h0.shape[1])], 1))

    def _bias(self, layer: int, r: torch.Tensor) -> torch.Tensor | None:
        if self.marker == "none":
            return None
        return self.beta[layer].view(1, -1, 1) * r.detach().unsqueeze(1)  # [B, H, n]

    def f(self, s: ContextState, e: torch.Tensor) -> tuple[torch.Tensor, list]:
        u, cache = s.h + e, []
        for i, blk in enumerate(self.blocks):
            kv, bias = blk.kv(u), self._bias(i, s.r)
            cache.append((kv, bias))
            u = blk(u, kv, bias)
        return u, cache

    def step(self, s: ContextState, e: torch.Tensor) -> ContextState:
        fh, cache = self.f(s, e)
        d = fh - s.h
        res = d.flatten(1).norm(dim=1) / fh.flatten(1).norm(dim=1).clamp_min(1e-8)
        res_tok = (d.norm(dim=-1) / fh.norm(dim=-1).clamp_min(1e-8)).detach()
        a = self.alpha
        h = (1 - a) * s.h + a * fh
        r = ((h - s.h).norm(dim=-1) / h.norm(dim=-1).clamp_min(1e-8)).detach()
        return ContextState(h, r, cache, res, res_tok.amax(1))

    def solve(self, e, s: ContextState, K: int, grad_last: int | None = None, readout_at=()):
        """K loops from s. grad_last: backpropagate only through the last `grad_last` loops (None: all).
        -> (final state, {k: state after loop k for k in readout_at})."""
        out = {}
        for k in range(1, K + 1):
            no_grad = grad_last is not None and k <= K - grad_last and k not in readout_at
            if no_grad:
                with torch.no_grad():
                    s = self.step(s, e)
                s = s.detach()
            else:
                s = self.step(s, e)
            if k in readout_at:
                out[k] = s
        return s, out

    # --- queries ----------------------------------------------------------------------------------------
    def query_step(self, hq: torch.Tensor, eq: torch.Tensor, cache) -> tuple[torch.Tensor, torch.Tensor]:
        u = hq + eq
        for blk, (kv, bias) in zip(self.blocks, cache, strict=True):
            u = blk(u, kv, bias)
        res = (u - hq).norm(dim=-1) / u.norm(dim=-1).clamp_min(1e-8)  # per query [B, Tq]
        a = self.alpha
        return (1 - a) * hq + a * u, res

    def query_solve(
        self, s: ContextState, eq: torch.Tensor, K: int, tol: float | None = None, grad_last: int | None = None
    ):
        """Queries from 0 for K loops against the cache of the context's last loop (stops early once every query's
        residual < tol; grad_last: backpropagate only through the last `grad_last` loops).
        -> (logits [B, Tq, n_bins], loops run, last residual [B, Tq])."""
        hq, loops, res = self._query_loops(s, eq, K, tol, grad_last)
        return self.out_head(self.out_ln(hq)), loops, res

    def query_hidden(self, s: ContextState, eq: torch.Tensor, K: int) -> torch.Tensor:
        """The query states after K loops from 0 [B, Tq, D]."""
        return self._query_loops(s, eq, K)[0]

    def _query_loops(self, s, eq, K, tol=None, grad_last=None):
        assert s.cache is not None, "a query solve needs a context state produced by `step`"
        hq, res, loops = torch.zeros_like(eq), None, 0
        while loops < K:
            if grad_last is not None and loops < K - grad_last:
                with torch.no_grad():
                    hq, res = self.query_step(hq, eq, s.cache)
            else:
                hq, res = self.query_step(hq, eq, s.cache)
            loops += 1
            if tol is not None and bool((res < tol).all()):
                break
        return hq, loops, res

    def readout(self, s: ContextState, x_test, n_features=None, K_q: int | None = None) -> torch.Tensor:
        return self.query_solve(s, self.inject_query(x_test, n_features), K_q or self.k_query_eval)[0]

    def forward(self, x_train, y_train, x_test, n_features=None, K: int | None = None, K_q: int | None = None):
        e = self.inject(x_train, y_train, n_features)
        s, _ = self.solve(e, self.init_state(e), K or self.k_eval)
        return self.readout(s, x_test, n_features, K_q)


class ContractTrainer(PFNTrainer):
    """PFNTrainer for `LoopedPFN` with readouts at several loop counts (module docstring). `nll/train` logs the
    total loss; foldin/nll_cold and foldin/nll_warm the converged readouts."""

    def __init__(
        self,
        *args,
        k_conv: tuple[int, int] = (16, 32),
        k_cold_early: tuple[int, ...] = (2, 4, 8),
        k_warm_early: tuple[int, ...] = (1, 2, 4, 8),
        k_query: tuple[int, int] = (8, 16),
        max_new: int = 4,
        bptt: int = 5,
        lam_kl: float = 1.0,
        fold_in: bool = True,
        n_test_early: int = 64,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.k_conv, self.k_query = tuple(k_conv), tuple(k_query)
        self.k_cold_early, self.k_warm_early = tuple(k_cold_early), tuple(k_warm_early)
        self.max_new, self.bptt, self.lam_kl, self.fold_in = max_new, bptt, lam_kl, fold_in
        self.n_test_early = n_test_early
        self._kgen = torch.Generator().manual_seed(self.seed + 7919)
        self._aux: dict = {}

    def _randint(self, lo: int, hi: int) -> int:
        return int(torch.randint(lo, hi + 1, (1,), generator=self._kgen).item())

    def _readouts(self, m: LoopedPFN, e, s0, early, K, kq, eq):
        s, states = m.solve(e, s0, K, grad_last=self.bptt, readout_at=set(early))
        q = lambda st, k, eq: m.query_solve(st, eq, k, grad_last=self.bptt)[0]  # noqa: E731
        eq_e = eq[:, : self.n_test_early]
        kq_early = (lambda k: kq) if m.query_depth else (lambda k: max(2, min(k, kq)))
        return s, q(s, kq, eq), {k: q(states[k], kq_early(k), eq_e) for k in early}

    def forward(self, batch: dict) -> torch.Tensor:
        m: LoopedPFN = self.model  # type: ignore[assignment]
        x, y, xt, nf = batch["x_train"], batch["y_train"], batch["x_test"], batch["n_features"]
        n = x.shape[1]
        e, eq = m.inject(x, y, nf), m.inject_query(xt, nf)
        kq = m.query_depth or self._randint(*self.k_query)
        k_c = self._randint(*self.k_conv)
        s_c, logits_c, early_c = self._readouts(m, e, m.init_state(e), self.k_cold_early, k_c, kq, eq)
        aux = dict(logits_cold=logits_c, early_cold=early_c, res_cold=s_c.residual, K_cold=float(k_c))
        if self.fold_in and n >= 2:
            k_new = self._randint(1, min(self.max_new, n - 1))
            e_old = e[:, : n - k_new]
            with torch.no_grad():
                s_old, _ = m.solve(e_old, m.init_state(e_old), self._randint(*self.k_conv))
            k_w = self._randint(*self.k_conv)
            s_w, logits_w, early_w = self._readouts(
                m,
                e,
                m.append(s_old.detach(), e[:, n - k_new :], m.inject_query(x[:, n - k_new :], nf)),
                self.k_warm_early,
                k_w,
                kq,
                eq,
            )
            aux.update(logits_warm=logits_w, early_warm=early_w, res_warm=s_w.residual, K_warm=float(k_w))
            aux["kl"] = bar_kl(logits_c.detach(), logits_w).mean()
        self._aux = aux
        return logits_c

    def _nll(self, logits, y_te) -> torch.Tensor:
        return self.bar_dist(logits.float(), y_te).mean()

    def loss(self, logits: torch.Tensor, y_te: torch.Tensor) -> torch.Tensor:
        a, log = self._aux, {}
        total = log["nll_cold"] = self._nll(a["logits_cold"], y_te)
        if a["early_cold"]:
            early = {k: self._nll(v, y_te[:, : v.shape[1]]) for k, v in a["early_cold"].items()}
            total = total + torch.stack(list(early.values())).mean()
            log.update({f"nll_cold_K{k}": v for k, v in early.items()})
        if "logits_warm" in a:
            log["nll_warm"] = self._nll(a["logits_warm"], y_te)
            total = total + log["nll_warm"] + self.lam_kl * a["kl"]
            log["kl"] = a["kl"]
            if a["early_warm"]:
                early = {k: self._nll(v, y_te[:, : v.shape[1]]) for k, v in a["early_warm"].items()}
                total = total + torch.stack(list(early.values())).mean()
                log.update({f"nll_warm_K{k}": v for k, v in early.items()})
        for k in ("res_cold", "res_warm"):
            if a.get(k) is not None:
                log[k] = a[k].float().mean()
        self._log = {k: float(v.detach().float().item()) if torch.is_tensor(v) else float(v) for k, v in log.items()}
        self._log.update({k: a[k] for k in ("K_cold", "K_warm") if k in a})
        self._log["alpha"] = float(torch.as_tensor(self.model.alpha).detach())
        return total

    @property
    def log_extra(self) -> dict[str, float]:
        return {f"foldin/{k}": v for k, v in getattr(self, "_log", {}).items() if math.isfinite(v)}


__all__ = ["BiasedAttention", "Block", "ContextState", "ContractTrainer", "LoopedPFN"]

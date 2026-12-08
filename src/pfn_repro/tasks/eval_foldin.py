"""Fold-in E0/E1 evaluation (#9; docs/design/foldin_operator.md; notebooks/*_foldin.ipynb).

Loads the trained checkpoints of experiment `foldin` (paths relative to the runs root) and evaluates them on
held-out RFF-GP draws (fixed functions and points per d, seed `data_seed + d`, disjoint from training
validation at 10_000 + d). Nested context prefixes, so every n shares functions and test points.

Tables:
  e0           (model, K, d, n, function, nll, sq_err): per-function predictive quality. Fixed-point models
               are decoded after K loops of a cold solve from zero (K = NaN for the others).
  e0_paired    (model, ref, mean, lo, hi, n_units): mean NLL difference model - ref over the (d, function)
               units, averaged over n; 95% paired bootstrap over units.
  e1_cold      (model, d, n, init, k, function, residual, nll): cold solves from zero / random states.
  e1_init      (model, d, n, function, kl): KL(zero-init || random-init prediction) after k_max loops.
  e1_warm      (model, d, n_old, start, k, function, residual, kl, surprise): fold one point into the
               converged memory of n_old points (start=warm) vs a cold solve of all n_old + 1 (start=cold);
               kl = KL(converged cold || this) on the test points, k = 0 is the warm start state itself.
  e1_seq       (model, d, k_warm, order, t, function, kl_cold, nll, kl_ref): one-at-a-time insertions from
               one point to t; kl_cold to the converged cold solve of the same set; kl_ref = KL(order A ||
               this order) where the sets coincide (order B20 at t = 20, B100 at t = 100).
  memory       (model, d, n, function, mean_cos): mean pairwise cosine similarity of the memory tokens.
Summary: the E0 deltas and the E1 headline numbers (notebook description, GO/NO-GO).
"""

from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig

from ..experimental.foldin import EncDecPFN, FixedPointPFN, bar_kl
from ..priors import build_prior
from ..tracking.sink import Run
from .common import device_of, to_dict


def load_model(path: Path, device: str) -> tuple[torch.nn.Module, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = hydra.utils.get_class(ck["surrogate"])(**ck["config"])
    model.load_state_dict(ck["model_state"])
    return model.to(device).eval(), ck


def held_out(prior_cfg: dict, dims, n_functions, n_max, n_test, seed, device):
    out, priors = {}, {}
    for d in dims:
        p = build_prior(
            batch_size=n_functions, x_dim=d, seed=seed + d, device=device, variable_dim_min=None, **prior_cfg
        )
        out[d] = (p.sample_episode(n_max, n_test), p.active_dim)
        priors[d] = p
    return out, priors


@torch.no_grad()
def gp_oracle(priors, sets, ns, nugget: float) -> list[pd.DataFrame]:
    """Reference: the exact SE-ARD GP posterior with each function's true lengthscales and outputscale (an
    oracle: the PFN has to infer them), on the cdf scale (change of variables through the prior's marginal
    CDF). The draws are RFF approximations of that GP, hence the nugget (relative to the outputscale)."""
    rows = []
    for d, ((x, _, xt, _), _) in sets.items():
        p = priors[d]
        ls = p.lengthscale.double()[:, None, :]
        s2 = p.outputscale.double()[:, None, None]
        f, ft = p.raw(x).double(), p.raw(xt).double()
        X, Xt = x.double() / ls, xt.double() / ls

        def k(a, b, s2=s2):
            return s2 * torch.exp(-0.5 * torch.cdist(a, b).square())

        # log g'(f): density of the prior's marginal CDF (mixture over outputscales), the change of variables
        var, w = p._cdf_var.double(), p._cdf_w.double()
        z = ft[..., None] / var.sqrt()
        logdens = torch.logsumexp(torch.log(w) - 0.5 * z.square() - 0.5 * torch.log(2 * torch.pi * var), -1)
        for n in ns:
            K = k(X[:, :n], X[:, :n]) + nugget * s2 * torch.eye(n, dtype=torch.float64, device=x.device)
            L = torch.linalg.cholesky(K)
            Ks = k(X[:, :n], Xt)
            A = torch.cholesky_solve(Ks, L)
            mu = (A * f[:, :n, None]).sum(1)
            v = (s2[:, :, 0] * (1 + nugget) - (Ks * A).sum(1)).clamp_min(1e-12)
            nll_f = 0.5 * ((ft - mu).square() / v + torch.log(2 * torch.pi * v))
            nll = (nll_f + logdens).mean(-1)
            rows.append(
                pd.DataFrame(
                    dict(
                        model="gp_oracle",
                        K=np.nan,
                        d=d,
                        n=n,
                        function=np.arange(len(x)),
                        nll=nll.float().cpu().numpy(),
                        sq_err=np.nan,
                    )
                )
            )
    return rows


class RefLogits:
    """Predictions of the reference model (`task.kl_ref`) on the held-out sets, cached per (d, n): outputs of other
    models are compared to it by KL(ref || model) on the test points (output space, not hidden states)."""

    def __init__(self, model, sets):
        self.model, self.sets, self._key, self._logits = model, sets, None, None

    @torch.no_grad()
    def __call__(self, d: int, n: int) -> torch.Tensor:
        if self._key != (d, n) or self._logits is None:
            (x, y, xt, _), nf = self.sets[d]
            self._key, self._logits = (d, n), self.model(x[:, :n], y[:, :n], xt, n_features=nf)
        return self._logits


def kl_to(ref, d, n, logits, n_fn) -> np.ndarray:
    if ref is None:
        return np.full(n_fn, np.nan, dtype=np.float32)
    return bar_kl(ref(d, n), logits).mean(-1).float().cpu().numpy()


def fn_nll(model, logits, y) -> torch.Tensor:
    return model.bar_dist(logits.float(), y).mean(-1)


def mean_cos(mem: torch.Tensor) -> torch.Tensor:
    z = torch.nn.functional.normalize(mem.float(), dim=-1)
    n = z.shape[1]
    s = z @ z.transpose(1, 2)
    return (s.sum((1, 2)) - n) / max(n * (n - 1), 1)


@torch.no_grad()
def e0_plain(name, model, sets, ns, ref=None) -> tuple[list[pd.DataFrame], list[pd.DataFrame]]:
    rows, mem_rows = [], []
    for d, ((x, y, xt, yt), nf) in sets.items():
        for n in ns:
            logits = model(x[:, :n], y[:, :n], xt, n_features=nf)
            kl_r = kl_to(ref, d, n, logits, len(x))
            mean = model.bar_dist.mean(logits.float())
            rows.append(
                pd.DataFrame(
                    dict(
                        model=name,
                        K=np.nan,
                        d=d,
                        n=n,
                        function=np.arange(len(x)),
                        nll=fn_nll(model, logits, yt).cpu().numpy(),
                        sq_err=(mean - yt).square().mean(-1).cpu().numpy(),
                        kl_ref=kl_r,
                    )
                )
            )
            if isinstance(model, EncDecPFN) and n > 1:
                mem = model.encode(x[:, :n], y[:, :n], nf)[-1]
                mem_rows.append(
                    pd.DataFrame(
                        dict(model=name, d=d, n=n, function=np.arange(len(x)), mean_cos=mean_cos(mem).cpu().numpy())
                    )
                )
    return rows, mem_rows


@torch.no_grad()
def e1_cold(name, m: FixedPointPFN, sets, ns, ks, k_max, seed, e0_ks=None, ref=None):
    """Cold solves from zero and random states; E0 rows from the zero-init solve at e0_ks (default: all ks)."""
    e0, cold, init, mem_rows = [], [], [], []
    g = torch.Generator().manual_seed(seed)
    for d, ((x, y, xt, yt), nf) in sets.items():
        for n in ns:
            e = m.inject(x[:, :n], y[:, :n], nf)
            final = {}
            for mode in ("zero", "random"):
                h = m.init_state(e, mode, generator=g)
                for k in range(1, k_max + 1):
                    h, res = m.step(h, e)
                    if k in ks:
                        logits = m.decode(m.memory(h), xt, nf)
                        nll = fn_nll(m, logits, yt).cpu().numpy()
                        kl_r = kl_to(ref, d, n, logits, len(x))
                        cold.append(
                            pd.DataFrame(
                                dict(
                                    model=name,
                                    d=d,
                                    n=n,
                                    init=mode,
                                    k=k,
                                    function=np.arange(len(x)),
                                    residual=res.cpu().numpy(),
                                    nll=nll,
                                    kl_ref=kl_r,
                                )
                            )
                        )
                        if mode == "zero" and (e0_ks is None or k in e0_ks):
                            mean = m.bar_dist.mean(logits.float())
                            e0.append(
                                pd.DataFrame(
                                    dict(
                                        model=name,
                                        K=k,
                                        d=d,
                                        n=n,
                                        function=np.arange(len(x)),
                                        nll=nll,
                                        sq_err=(mean - yt).square().mean(-1).cpu().numpy(),
                                        kl_ref=kl_r,
                                    )
                                )
                            )
                final[mode] = m.decode(m.memory(h), xt, nf)
                if mode == "zero" and n > 1:
                    mem_rows.append(
                        pd.DataFrame(
                            dict(
                                model=name,
                                d=d,
                                n=n,
                                function=np.arange(len(x)),
                                mean_cos=mean_cos(m.memory(h)).cpu().numpy(),
                            )
                        )
                    )
            init.append(
                pd.DataFrame(
                    dict(
                        model=name,
                        d=d,
                        n=n,
                        function=np.arange(len(x)),
                        kl=bar_kl(final["zero"], final["random"]).mean(-1).cpu().numpy(),
                    )
                )
            )
    return e0, cold, init, mem_rows


@torch.no_grad()
def e1_warm(name, m: FixedPointPFN, sets, n_olds, k_trace, k_max, keep_ks=None, tols=(1e-2, 1e-3, 1e-4)):
    """-> (trace rows at k = 0 and keep_ks (default: every k), per-unit rows: loops to each residual tol).
    shift = KL(converged new || converged old) on the test points: how far the point moves the belief."""
    rows, loops = [], []
    for d, ((x, y, xt, _), nf) in sets.items():
        for n_old in n_olds:
            e = m.inject(x[:, : n_old + 1], y[:, : n_old + 1], nf)
            h_old, _ = m.solve(e[:, :n_old], m.init_state(e[:, :n_old]), k_max)
            # surprise of the new point under the converged old memory
            lg_new = m.decode(m.memory(h_old), x[:, n_old : n_old + 1], nf)
            surprise = m.bar_dist(lg_new.float(), y[:, n_old : n_old + 1])[:, 0].cpu().numpy()
            h_t, _ = m.solve(e, m.init_state(e), k_max)
            target = m.decode(m.memory(h_t), xt, nf)
            shift = bar_kl(target, m.decode(m.memory(h_old), xt, nf)).mean(-1).cpu().numpy()
            starts = {"warm": m.fold_init(h_old, e[:, -1:], x[:, n_old : n_old + 1], nf), "cold": m.init_state(e)}
            for start, h in starts.items():
                res = torch.full((len(x),), float("nan"), device=e.device)
                hit = {tol: np.full(len(x), np.inf) for tol in tols}
                for k in range(0, k_trace + 1):
                    if k > 0:
                        h, res = m.fold_step(h, e, n_old) if start == "warm" else m.step(h, e)
                        r = res.cpu().numpy()
                        for tol in tols:
                            hit[tol] = np.where(np.isinf(hit[tol]) & (r < tol), k, hit[tol])
                    if k > 0 and keep_ks is not None and k not in keep_ks:
                        continue
                    kl = bar_kl(target, m.decode(m.memory(h), xt, nf)).mean(-1)
                    rows.append(
                        pd.DataFrame(
                            dict(
                                model=name,
                                d=d,
                                n_old=n_old,
                                start=start,
                                k=k,
                                function=np.arange(len(x)),
                                residual=res.cpu().numpy(),
                                kl=kl.cpu().numpy(),
                                surprise=surprise,
                                shift=shift,
                            )
                        )
                    )
                loops.append(
                    pd.DataFrame(
                        dict(
                            model=name,
                            d=d,
                            n_old=n_old,
                            start=start,
                            function=np.arange(len(x)),
                            surprise=surprise,
                            shift=shift,
                            **{f"loops_{tol:g}": hit[tol] for tol in tols},
                        )
                    )
                )
    return rows, loops


@torch.no_grad()
def e1_seq(name, m: FixedPointPFN, sets, k_warms, ts, k_max, seed):
    rows = []
    for d, ((x, y, xt, yt), nf) in sets.items():
        n_max = x.shape[1]
        g = torch.Generator().manual_seed(seed + d)
        orders = {
            "A": torch.arange(n_max),
            "B100": torch.randperm(n_max, generator=g),
            "B20": torch.cat([torch.randperm(20, generator=g), torch.arange(20, n_max)]),
        }
        e_all = m.inject(x, y, nf)
        cold = {}
        for t in ts:  # converged cold solves of the first t points (a set: the same for every order at t = 20, 100)
            h, _ = m.solve(e_all[:, :t], m.init_state(e_all[:, :t]), k_max)
            cold[t] = m.decode(m.memory(h), xt, nf)
        for k_w in k_warms:
            ref = {}
            for oname, perm in orders.items():
                e, xp = e_all[:, perm.to(e_all.device)], x[:, perm.to(x.device)]
                h, _ = m.solve(e[:, :1], m.init_state(e[:, :1]), k_max)
                t_last = 20 if oname == "B20" else n_max
                for t in range(2, t_last + 1):
                    h, _ = m.fold_in(h, e[:, :t], t - 1, k_w, x_new=xp[:, t - 1 : t], n_features=nf)
                    if t not in ts:
                        continue
                    logits = m.decode(m.memory(h), xt, nf)
                    if oname == "A":
                        ref[t] = logits
                    same_set = oname == "A" or (oname == "B20" and t == 20) or (oname == "B100" and t == n_max)
                    kl_cold = bar_kl(cold[t], logits).mean(-1).cpu().numpy() if same_set else np.full(len(x), np.nan)
                    kl_ref = (
                        bar_kl(ref[t], logits).mean(-1).cpu().numpy()
                        if same_set and oname != "A"
                        else np.full(len(x), np.nan)
                    )
                    rows.append(
                        pd.DataFrame(
                            dict(
                                model=name,
                                d=d,
                                k_warm=k_w,
                                order=oname,
                                t=t,
                                function=np.arange(len(x)),
                                kl_cold=kl_cold,
                                nll=fn_nll(m, logits, yt).cpu().numpy(),
                                kl_ref=kl_ref,
                            )
                        )
                    )
    return rows


def paired(e0: pd.DataFrame, model: str, ref: str, ns, n_boot: int, seed: int) -> dict:
    a = e0[(e0.model == model) & e0.n.isin(ns)].groupby(["d", "function"]).nll.mean()
    b = e0[(e0.model == ref) & e0.n.isin(ns)].groupby(["d", "function"]).nll.mean()
    diff = (a - b).dropna().to_numpy()
    if len(diff) == 0:  # a model missing (e.g. a failed training run): keep the row, NaN
        return dict(model=model, ref=ref, mean=np.nan, lo=np.nan, hi=np.nan, n_units=0)
    rng = np.random.default_rng(seed)
    boot = diff[rng.integers(0, len(diff), (n_boot, len(diff)))].mean(1)
    return dict(
        model=model,
        ref=ref,
        mean=diff.mean(),
        lo=np.quantile(boot, 0.025),
        hi=np.quantile(boot, 0.975),
        n_units=len(diff),
    )


def eval_foldin(cfg: DictConfig, run: Run) -> float:
    t = cfg.task
    dev = device_of(t.device)
    torch.backends.cuda.matmul.allow_tf32 = False  # fp32 diagnostics: residuals near 1e-3 must not be TF32 noise
    torch.backends.cudnn.allow_tf32 = False
    prior_cfg = to_dict(cfg.prior)
    sets, priors = held_out(prior_cfg, list(t.dims), t.n_functions, t.n_max, t.n_test, t.data_seed, dev)
    runs_root = Path(cfg.paths.runs)
    e0, mem, per_model = [], [], {}
    records = []
    e1 = t.e1
    ref = None
    if t.get("kl_ref"):
        ref_model, _ = load_model(runs_root / t.checkpoints[t.kl_ref], dev)
        ref = RefLogits(ref_model, sets)
    for name, rel in t.checkpoints.items():
        model, ck = load_model(runs_root / rel, dev)
        records.append(
            dict(
                model=name,
                path=str(rel),
                step=ck.get("step"),
                sweep_id=ck.get("sweep_id"),
                git_commit=ck.get("git_commit"),
                n_params=sum(p.numel() for p in model.parameters()),
            )
        )
        print(f"{name}: {records[-1]}", flush=True)
        if isinstance(model, FixedPointPFN):
            e0_ks = set(e1.e0_ks) if e1.get("e0_ks") else None
            a, b, c, mm = e1_cold(
                name, model, sets, list(t.context_sizes), set(e1.ks), e1.k_max, cfg.seed, e0_ks=e0_ks, ref=ref
            )
            keep = set(e1.warm_ks) if e1.get("warm_ks") else None
            w, wl = e1_warm(name, model, sets, list(e1.n_olds), e1.k_trace, e1.k_max, keep_ks=keep)
            sq = e1_seq(name, model, sets, list(e1.k_warms), list(e1.ts), e1.k_max, cfg.seed)
            e0 += a
            mem += mm
            per_model[name] = dict(e1_cold=b, e1_init=c, e1_warm=w, e1_warm_loops=wl, e1_seq=sq)
        else:
            a, mm = e0_plain(name, model, sets, list(t.context_sizes), ref=ref)
            e0 += a
            mem += mm
        print(f"{name}: done", flush=True)

    if t.gp_oracle_nugget is not None:
        e0 += gp_oracle(priors, sets, list(t.context_sizes), t.gp_oracle_nugget)
    e0_df = pd.concat(e0, ignore_index=True)
    e0_df["key"] = np.where(e0_df.K.isna(), e0_df.model, e0_df.model + "@K" + e0_df.K.fillna(0).astype(int).astype(str))
    pairs = []
    for model, ref in t.pairs:
        pairs.append(
            paired(
                e0_df.rename(columns={"model": "_m"}).rename(columns={"key": "model"}),
                model,
                ref,
                list(t.decision_ns),
                t.n_boot,
                cfg.seed,
            )
        )
    pairs_df = pd.DataFrame(pairs)
    run.log_table("e0", e0_df)
    run.log_table("e0_paired", pairs_df)
    run.log_table("checkpoints", pd.DataFrame(records))
    if mem:
        run.log_table("memory", pd.concat(mem, ignore_index=True))
    # E1 tables: one per model when per_model_tables (each stays under the 2 MB commit limit), else one per kind
    kinds = ("e1_cold", "e1_init", "e1_warm", "e1_warm_loops", "e1_seq")
    for kind in kinds:
        if t.get("per_model_tables", False):
            for name, tabs in per_model.items():
                if tabs[kind]:
                    run.log_table(f"{kind}__{name}", pd.concat(tabs[kind], ignore_index=True))
        else:
            rows = [r for tabs in per_model.values() for r in tabs[kind]]
            if rows:
                run.log_table(kind, pd.concat(rows, ignore_index=True))
    summary = {}
    for r in pairs:
        key = f"e0/{r['model']}-{r['ref']}".replace("@", "_")
        summary.update({f"{key}/mean": r["mean"], f"{key}/lo": r["lo"], f"{key}/hi": r["hi"]})
    run.log_summary(**{k: float(v) for k, v in summary.items()})
    print(pairs_df.to_string(), flush=True)
    return float(pairs[0]["mean"]) if pairs else float("nan")

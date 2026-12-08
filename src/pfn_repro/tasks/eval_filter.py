"""The fixed-point PFN as a Bayesian filter (#9, follow-up Phase 3; notebook 10, docs/design/foldin_operator.md).

Evaluates trained `FixedPointPFN` checkpoints (experiment `foldin`) on held-out RFF-GP draws (same sets as
eval_foldin: seed data_seed + d). Everything is compared on outputs (predictive distributions on the test points).

Tables (one per model: <kind>__<model>):
  batch      (model, d, n_old, k_new, mode, loops, function, kl, residual): fold k_new points into the converged
             memory of n_old points, all at once (mode=joint, `loops` loops) or one after the other (mode=seq,
             loops/k_new loops each, same total; only where k_new divides loops);
             kl = KL(cold solve of all n_old + k_new || this).
  batch_surprise (model, d, n_old, k_new, function, marginal, chain, shift): surprise of the k_new new points:
             marginal = sum_i -log p(y_i | D) (one decoder pass), chain = the chain rule through converged
             sequential fold-ins (-log p(y_Z | D) under the model), shift = KL(converged new || converged old).
  budget     (model, d, policy, param, t, function, loops, kl_cold, nll): one-at-a-time chains of 1..n_max points
             with a loop budget per insertion: fixed K; residual stop (loop until residual < tol, cap k_cap);
             surprise budget (K_t = a + b * surprise_t + c * log t, fit on the calibration functions to the loops
             the residual stop at `budget.fit_tol` needed). kl_cold: KL(converged cold solve of the same t points
             || chain) at t in ts; loops: loops spent on the insertion of point t.
  budget_fit (model, d, a, b, c, r2): the surprise-budget regression (calibration functions only).
  monitor    (one table per model and source, monitor__<model>__<source>; columns model, source, design, d, t,
             function, surprise, entropy, pit, loops, oracle): chains on data
             from `source` (in_prior; noise: observation noise the prior has not; short_ls: lengthscales below the
             prior's range; changepoint: the function switches to another draw after `monitor.t_change`), points
             uniform (design=random) or the lowest predicted mean among candidates (design=greedy). surprise =
             -log p(y_t | first t-1) under a near-converged fold-in (residual stop); entropy = the predictive's
             entropy at x_t (the expected surprise); pit = predictive CDF at y_t; oracle = the exact GP's surprise
             with the true hyperparameters (in_prior and short_ls, random design only; NaN otherwise).
Summary: headline numbers per model (notebook 10).
"""

import math
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig

from ..experimental.foldin import FixedPointPFN, bar_kl
from ..priors import build_prior
from ..priors.rff_gp import RFFGPPrior
from ..tracking.sink import Run
from .common import device_of, to_dict
from .eval_foldin import held_out, load_model


# --- bar-distribution helpers ---------------------------------------------------------------------------
def _bars(m: FixedPointPFN) -> tuple[torch.Tensor, torch.Tensor, int]:
    """(borders, widths, number of bins) of the model's bar distribution."""
    bd = m.bar_dist
    return cast(torch.Tensor, bd.borders), cast(torch.Tensor, bd.bucket_widths), int(bd.num_bars)


def bar_entropy(m: FixedPointPFN, logits: torch.Tensor) -> torch.Tensor:
    """Differential entropy of the bar distribution (piecewise-constant density)."""
    logp = torch.log_softmax(logits.float(), -1)
    logw = torch.log(_bars(m)[1])
    return -(logp.exp() * (logp - logw)).sum(-1)


def bar_cdf(m: FixedPointPFN, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """P(Y <= y) under the bar distribution (linear within the bin)."""
    p = torch.softmax(logits.float(), -1)
    b, w, nb = _bars(m)
    idx = m.bar_dist.map_to_bucket_idx(y.clamp(b[0], b[-1])).clamp(0, nb - 1)
    below = torch.cumsum(p, -1) - p
    frac = ((y - b[idx]) / w[idx]).clamp(0, 1)
    return below.gather(-1, idx[..., None])[..., 0] + frac * p.gather(-1, idx[..., None])[..., 0]


def nll_at(m: FixedPointPFN, h: torch.Tensor, x: torch.Tensor, y: torch.Tensor, nf) -> torch.Tensor:
    """-log p(y | memory h) at x: [B, N] -> [B, N]."""
    return m.bar_dist(m.decode(m.memory(h), x, nf).float(), y)


# --- fold-ins with a per-function budget ----------------------------------------------------------------
def fold_budget(m: FixedPointPFN, h_old, e, n_old: int, K: torch.Tensor | None, tol: float | None, k_cap: int):
    """Fold e[:, n_old:] into h_old. Per function, stop after K[i] loops, or once the residual < tol (at most
    k_cap loops). -> (h, loops [B])."""
    h = m.fold_init(h_old, e[:, n_old:])
    B = h.shape[0]
    done = torch.zeros(B, dtype=torch.bool, device=h.device)
    loops = torch.zeros(B, dtype=torch.long, device=h.device)
    k_max = int(K.max()) if K is not None else k_cap
    for _ in range(k_max):
        active = ~done
        if not active.any():
            break
        h_new, res = m.fold_step(h, e, n_old)
        h = torch.where(active[:, None, None], h_new, h)
        loops = loops + active.long()
        if K is not None:
            done = done | (loops >= K)
        if tol is not None:
            done = done | (res < tol)
    return h, loops


# --- (a) several points at once -------------------------------------------------------------------------
@torch.no_grad()
def batch_foldin(name, m, sets, n_olds, k_news, loop_grid, k_max):
    rows, srows = [], []
    for d, ((x, y, xt, _), nf) in sets.items():
        for n_old in n_olds:
            for k_new in k_news:
                n = n_old + k_new
                e = m.inject(x[:, :n], y[:, :n], nf)
                h_old, _ = m.solve(e[:, :n_old], m.init_state(e[:, :n_old]), k_max)
                h_t, _ = m.solve(e, m.init_state(e), k_max)
                target = m.decode(m.memory(h_t), xt, nf)
                old = m.decode(m.memory(h_old), xt, nf)
                # surprise: marginal (one pass) vs chain rule (converged sequential fold-ins)
                marginal = nll_at(m, h_old, x[:, n_old:n], y[:, n_old:n], nf).sum(-1)
                chain, h = torch.zeros_like(marginal), h_old
                for i in range(k_new):
                    j = n_old + i
                    chain = chain + nll_at(m, h, x[:, j : j + 1], y[:, j : j + 1], nf)[:, 0]
                    h, _ = m.solve(e[:, : j + 1], m.fold_init(h, e[:, j : j + 1]), k_max)
                srows.append(
                    pd.DataFrame(
                        dict(
                            model=name,
                            d=d,
                            n_old=n_old,
                            k_new=k_new,
                            function=np.arange(len(x)),
                            marginal=marginal.cpu().numpy(),
                            chain=chain.cpu().numpy(),
                            shift=bar_kl(target, old).mean(-1).cpu().numpy(),
                        )
                    )
                )
                for loops in loop_grid:
                    # joint: all k_new tokens at once
                    hj, res = m.fold_in(h_old, e, n_old, loops)
                    modes = [("joint", hj, res, loops)]
                    if loops % k_new == 0:  # sequential: one at a time, the same total loops
                        hs, res_s = h_old, res
                        for i in range(k_new):
                            hs, res_s = m.fold_in(hs, e[:, : n_old + i + 1], n_old + i, loops // k_new)
                        modes.append(("seq", hs, res_s, loops))
                    for mode, hh, rr, tot in modes:
                        rows.append(
                            pd.DataFrame(
                                dict(
                                    model=name,
                                    d=d,
                                    n_old=n_old,
                                    k_new=k_new,
                                    mode=mode,
                                    loops=tot,
                                    function=np.arange(len(x)),
                                    kl=bar_kl(target, m.decode(m.memory(hh), xt, nf)).mean(-1).cpu().numpy(),
                                    residual=rr.cpu().numpy(),
                                )
                            )
                        )
    return rows, srows


# --- (b) loop budgets along chains ----------------------------------------------------------------------
@torch.no_grad()
def chain(m, x, y, xt, yt, nf, ts, k_max, policy, param, coef=None, cold=None):
    """One-at-a-time chain over all points of x. -> rows dict per t in ts, loops [B, T], surprise [B, T]."""
    T = x.shape[1]
    e_all = m.inject(x, y, nf)
    h, _ = m.solve(e_all[:, :1], m.init_state(e_all[:, :1]), k_max)
    B = x.shape[0]
    loops = torch.zeros(B, T, dtype=torch.long, device=x.device)
    surprise = torch.zeros(B, T, device=x.device)
    out = {}
    for t in range(2, T + 1):
        s = nll_at(m, h, x[:, t - 1 : t], y[:, t - 1 : t], nf)[:, 0]
        surprise[:, t - 1] = s
        K, tol = None, None
        if policy == "fixed":
            K = torch.full((B,), int(param), device=x.device)
        elif policy == "resid":
            tol = float(param)
        elif policy == "surprise":
            assert coef is not None
            a, b, c = coef
            K = torch.clamp(torch.ceil(a + b * s + c * math.log(t)), 1, k_max).long()
        h, lp = fold_budget(m, h, e_all[:, :t], t - 1, K, tol, k_max)
        loops[:, t - 1] = lp
        if t in ts:
            assert cold is not None
            logits = m.decode(m.memory(h), xt, nf)
            out[t] = dict(
                kl_cold=bar_kl(cold[t], logits).mean(-1).cpu().numpy(),
                nll=m.bar_dist(logits.float(), yt).mean(-1).cpu().numpy(),
            )
    return out, loops, surprise


def fit_budget(
    loops: torch.Tensor, surprise: torch.Tensor, units: np.ndarray
) -> tuple[tuple[float, float, float], float]:
    """Least squares loops_t ~ a + b surprise_t + c log t over t >= 2 of the calibration units."""
    L, S = loops[units, 1:].double().cpu().numpy(), surprise[units, 1:].double().cpu().numpy()
    t = np.broadcast_to(np.log(np.arange(2, loops.shape[1] + 1)), L.shape)
    X = np.stack([np.ones(L.size), S.ravel(), t.ravel()], 1)
    beta, *_ = np.linalg.lstsq(X, L.ravel(), rcond=None)
    pred = X @ beta
    r2 = 1 - ((L.ravel() - pred) ** 2).sum() / ((L.ravel() - L.mean()) ** 2).sum()
    return (float(beta[0]), float(beta[1]), float(beta[2])), float(r2)


@torch.no_grad()
def budgets(name, m, sets, cfg_b, ts, k_max):
    rows, fits = [], []
    for d, ((x, y, xt, yt), nf) in sets.items():
        B = x.shape[0]
        e_all = m.inject(x, y, nf)
        cold = {}
        for t in ts:
            h, _ = m.solve(e_all[:, :t], m.init_state(e_all[:, :t]), k_max)
            cold[t] = m.decode(m.memory(h), xt, nf)
        cal = np.arange(B) < B // 2  # calibration functions; the rest are for evaluation
        runs = [("fixed", k) for k in cfg_b.fixed] + [("resid", tol) for tol in cfg_b.tols]
        fit_src = None
        results = {}
        for policy, param in runs:
            out, lp, sp = chain(m, x, y, xt, yt, nf, ts, cfg_b.k_cap, policy, param, cold=cold)
            results[(policy, param)] = (out, lp)
            if policy == "resid" and param == cfg_b.fit_tol:
                fit_src = (lp, sp)
        if fit_src is None:
            raise ValueError(f"budget.fit_tol {cfg_b.fit_tol} must be one of budget.tols {list(cfg_b.tols)}")
        coef, r2 = fit_budget(fit_src[0], fit_src[1], np.where(cal)[0])
        fits.append(dict(model=name, d=d, a=coef[0], b=coef[1], c=coef[2], r2=r2))
        out, lp, _ = chain(m, x, y, xt, yt, nf, ts, cfg_b.k_cap, "surprise", cfg_b.fit_tol, coef=coef, cold=cold)
        results[("surprise", cfg_b.fit_tol)] = (out, lp)
        for (policy, param), (out, lp) in results.items():
            for t, r in out.items():
                rows.append(
                    pd.DataFrame(
                        dict(
                            model=name,
                            d=d,
                            policy=policy,
                            param=float(param),
                            t=t,
                            function=np.arange(B),
                            calibration=cal,
                            loops_mean=lp[:, 1:t].float().mean(1).cpu().numpy(),
                            loops_t=lp[:, t - 1].cpu().numpy(),
                            **r,
                        )
                    )
                )
    return rows, fits


# --- (c) the misspecification monitor -------------------------------------------------------------------
def gp_seq_surprise(p: RFFGPPrior, x: torch.Tensor, nugget: float) -> torch.Tensor:
    """Exact GP (true hyperparameters of the prior draws p) one-step-ahead surprise on the cdf scale, [B, T]."""
    ls = p.lengthscale.double()[:, None, :]
    s2 = p.outputscale.double()[:, None, None]
    f = p.raw(x).double()
    X = x.double() / ls

    def k(a, b):
        return s2 * torch.exp(-0.5 * torch.cdist(a, b).square())

    var, w = p._cdf_var.double(), p._cdf_w.double()
    out = torch.zeros(f.shape, dtype=torch.float64, device=x.device)
    for t in range(f.shape[1]):
        xt, ft = X[:, t : t + 1], f[:, t]
        if t == 0:
            mu, v = torch.zeros_like(ft), s2[:, 0, 0] * (1 + nugget)
        else:
            K = k(X[:, :t], X[:, :t]) + nugget * s2 * torch.eye(t, dtype=torch.float64, device=x.device)
            L = torch.linalg.cholesky(K)
            Ks = k(X[:, :t], xt)
            A = torch.cholesky_solve(Ks, L)[..., 0]
            mu = (A * f[:, :t]).sum(1)
            v = (s2[:, 0, 0] * (1 + nugget) - (Ks[..., 0] * A).sum(1)).clamp_min(1e-12)
        z = ft[:, None] / var.sqrt()
        logdens = torch.logsumexp(torch.log(w) - 0.5 * z.square() - 0.5 * torch.log(2 * torch.pi * var), -1)
        out[:, t] = 0.5 * ((ft - mu).square() / v + torch.log(2 * torch.pi * v)) + logdens
    return out.float()


@torch.no_grad()
def monitor(name, m, prior_cfg, cfg_m, dims, n_functions, T, seed, tol, k_cap, nugget, dev):
    rows = []
    for d in dims:
        for source in cfg_m.sources:
            pc = dict(prior_cfg)
            if source == "short_ls":
                pc["lengthscale_range"] = list(cfg_m.short_ls_range)

            def make(s, pc=pc, d=d) -> RFFGPPrior:
                pr = build_prior(batch_size=n_functions, x_dim=d, seed=s, device=dev, variable_dim_min=None, **pc)
                if not isinstance(pr, RFFGPPrior):
                    raise ValueError("eval_filter's monitor needs the rff_gp prior")
                return pr

            p = make(seed + d)
            p2 = make(seed + 1000 + d)  # changepoint: the function after t_change
            nf = p.active_dim
            g = torch.Generator(device=dev).manual_seed(seed + 77 * d)

            def observe(xq, t0, p=p, p2=p2, source=source, g=g):
                if source == "noise":
                    f = p.raw(xq)
                    noise = torch.randn(f.shape, device=dev, generator=g) * cfg_m.noise_rel
                    return p.to_unit(f + noise * p.outputscale.sqrt()[:, None])
                if source == "changepoint" and t0 > cfg_m.t_change:
                    return p2.evaluate(xq)
                return p.evaluate(xq)

            for design in cfg_m.designs:
                xs, ys = [], []
                s_l, h_l, u_l, k_l = [], [], [], []
                h = None
                for t in range(1, T + 1):
                    if design == "greedy" and t > cfg_m.n_random_start:
                        cand = torch.rand(n_functions, cfg_m.n_candidates, d, device=dev, generator=g)
                        cand = cand * p.active_dim_mask[:, None, :]
                        mean = m.bar_dist.mean(m.decode(m.memory(h), cand, nf).float())
                        xq = torch.gather(cand, 1, mean.argmin(1)[:, None, None].expand(-1, 1, d))
                    else:
                        xq = torch.rand(n_functions, 1, d, device=dev, generator=g) * p.active_dim_mask[:, None, :]
                    yq = observe(xq, t)
                    if h is None:  # prior predictive: the memory of no points is not defined; start at t = 2
                        xs.append(xq)
                        ys.append(yq)
                        e = m.inject(torch.cat(xs, 1), torch.cat(ys, 1), nf)
                        h, _ = m.solve(e, m.init_state(e), k_cap)
                        for lst in (s_l, h_l, u_l):
                            lst.append(torch.full((n_functions,), float("nan"), device=dev))
                        k_l.append(torch.zeros(n_functions, device=dev))
                        continue
                    logits = m.decode(m.memory(h), xq, nf)
                    s_l.append(m.bar_dist(logits.float(), yq)[:, 0])
                    h_l.append(bar_entropy(m, logits)[:, 0])
                    u_l.append(bar_cdf(m, logits, yq)[:, 0])
                    xs.append(xq)
                    ys.append(yq)
                    e = m.inject(torch.cat(xs, 1), torch.cat(ys, 1), nf)
                    h, lp = fold_budget(m, h, e, t - 1, None, tol, k_cap)
                    k_l.append(lp.float())
                X = torch.cat(xs, 1)
                oracle = torch.full((n_functions, T), float("nan"), device=dev)
                if design == "random" and source in ("in_prior", "short_ls"):
                    oracle = gp_seq_surprise(p, X, nugget)
                S, H, U, Kl = (torch.stack(v, 1) for v in (s_l, h_l, u_l, k_l))
                for t in range(T):
                    rows.append(
                        pd.DataFrame(
                            dict(
                                model=name,
                                source=source,
                                design=design,
                                d=d,
                                t=t + 1,
                                function=np.arange(n_functions),
                                surprise=S[:, t].cpu().numpy(),
                                entropy=H[:, t].cpu().numpy(),
                                pit=U[:, t].cpu().numpy(),
                                loops=Kl[:, t].cpu().numpy(),
                                oracle=oracle[:, t].cpu().numpy(),
                            )
                        )
                    )
    return rows


def eval_filter(cfg: DictConfig, run: Run) -> float:
    t = cfg.task
    dev = device_of(t.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    prior_cfg = to_dict(cfg.prior)
    sets, _ = held_out(prior_cfg, list(t.dims), t.n_functions, t.n_max, t.n_test, t.data_seed, dev)
    runs_root = Path(cfg.paths.runs)
    records, summary = [], {}
    for name, rel in t.checkpoints.items():
        m, ck = load_model(runs_root / rel, dev)
        if not isinstance(m, FixedPointPFN):
            raise ValueError(f"{name}: eval_filter needs a FixedPointPFN")
        records.append(
            dict(
                model=name,
                path=str(rel),
                step=ck.get("step"),
                sweep_id=ck.get("sweep_id"),
                git_commit=ck.get("git_commit"),
                fold_mode=m.fold_mode,
                n_loop_layers=len(m.phi_extra) + 1,
            )
        )
        print(f"{name}: {records[-1]}", flush=True)
        b, bs = batch_foldin(name, m, sets, list(t.batch.n_olds), list(t.batch.k_news), list(t.batch.loops), t.k_max)
        run.log_table(f"batch__{name}", pd.concat(b, ignore_index=True))
        run.log_table(f"batch_surprise__{name}", pd.concat(bs, ignore_index=True))
        print(f"{name}: batch done", flush=True)
        bu, fits = budgets(name, m, sets, t.budget, set(t.budget.ts), t.k_max)
        bu_df = pd.concat(bu, ignore_index=True)
        run.log_table(f"budget__{name}", bu_df)
        run.log_table(f"budget_fit__{name}", pd.DataFrame(fits))
        print(f"{name}: budget done", flush=True)
        mo = monitor(
            name,
            m,
            prior_cfg,
            t.monitor,
            list(t.dims),
            t.monitor.n_functions,
            t.monitor.T,
            t.monitor.seed,
            t.monitor.tol,
            t.k_max,
            t.gp_oracle_nugget,
            dev,
        )
        mo_df = pd.concat(mo, ignore_index=True)
        for source, g in mo_df.groupby("source"):  # one table per source: each stays under the commit limit
            run.log_table(f"monitor__{name}__{source}", g.reset_index(drop=True))
        print(f"{name}: monitor done", flush=True)
        ev = bu_df[(~bu_df.calibration) & (bu_df.t == max(t.budget.ts))]
        for (policy, param), g in ev.groupby(["policy", "param"]):  # type: ignore[misc]
            key = f"{name}/budget_{policy}_{float(param):g}"
            summary[f"{key}/loops"] = float(g.loops_mean.mean())
            summary[f"{key}/kl_cold"] = float(g.kl_cold.mean())
        ip = mo_df[(mo_df.source == "in_prior") & (mo_df.design == "random") & (mo_df.t > 1)]
        summary[f"{name}/monitor_in_prior_surprise_minus_entropy"] = float((ip.surprise - ip.entropy).mean())
    run.log_table("checkpoints", pd.DataFrame(records))
    run.log_summary(**summary)
    print(pd.Series(summary).to_string(), flush=True)
    return float("nan")

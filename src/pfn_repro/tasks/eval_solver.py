"""Solver and locality probes of fixed-point PFNs (#9; docs/design/foldin_operator.md; notebook 13).

Loads `FixedPointPFN` checkpoints (paths relative to the runs root; a plain PFN may be given as the reference) and
evaluates them on the held-out RFF-GP sets of eval_foldin (`data_seed`, nested context prefixes).

Solvers of the fixed point h* = G(h*), G = the model's damped step (one evaluation of G = n_loop_layers block
applications; `step` / `fold_step` also return the relative residual ||f(h) - h|| / ||f(h)|| of the state they
were evaluated at):
  picard     h <- G(h)                                                   (what the models were trained with)
  anderson   type-II Anderson acceleration of G with memory `anderson_m`: the next state is the combination of the
             last m evaluations G(h_j) whose residuals G(h_j) - h_j have the smallest norm (weights sum to 1).

Tables (one per model where it says so):
  curve__<m>    (model, solver, d, n, k, block_apps, function, residual, nll): cold solve from zero, decoded after
                k evaluations of G, at the k of `curve_ks`.
  stop__<m>     (model, solver, tol, d, n, function, k_stop, block_apps, nll, nll_conv): residual stopping, the
                first k whose residual is < tol (k_max if never); nll_conv = nll of a k_target-step Anderson solve
                (conv_residual: its last residual), the converged reference.
  warm__<m>     (model, solver, d, n_old, variant, function, k, residual, kl, surprise, shift): fold one point into
                the converged memory of n_old points; kl = KL(target || decoded) on the test points, target = the
                converged cold solve of the n_old + 1 points; k = 0 is the warm start itself. variant: `natural`
                (the next point of the held-out sequence) or `q<p>` (the same x, y set to the p-quantile of the
                old predictive at x: the same context and location with controlled surprise).
  warm_stop__<m> (as stop, for the fold-ins: loops to each tol, KL at that loop, surprise, shift)
  locality__<m> (model, d, n_old, variant, function, i, dist, disp, rel_disp): per context token i, the movement of
                its memory state between the converged old and new solves (disp = ||m_new_i - m_old_i||, rel_disp =
                disp / ||m_old_i||), against its distance to x_new; per-update columns surprise, shift.
  ref           (model, d, n, function, nll): plain (non-fixed-point) reference models, e.g. the PFN.
  checkpoints   (model, path, step, sweep_id, git_commit, n_params, n_loop_layers)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig

from ..experimental.foldin import FixedPointPFN, bar_kl
from ..tracking.sink import Run
from .common import device_of, to_dict
from .eval_foldin import fn_nll, held_out, load_model


class Anderson:
    """Type-II Anderson acceleration for a batch of fixed-point problems x = G(x), x: [B, ...]."""

    def __init__(self, m: int = 5, lam: float = 1e-4):
        self.m, self.lam = m, lam
        self.xs: list[torch.Tensor] = []
        self.gs: list[torch.Tensor] = []

    def __call__(self, x: torch.Tensor, gx: torch.Tensor) -> torch.Tensor:
        """x: the current iterate, gx = G(x) -> the next iterate."""
        B = x.shape[0]
        self.xs.append(x.reshape(B, -1).float())
        self.gs.append(gx.reshape(B, -1).float())
        self.xs, self.gs = self.xs[-self.m :], self.gs[-self.m :]
        if len(self.xs) == 1:
            return gx
        X, Gm = torch.stack(self.xs, 1), torch.stack(self.gs, 1)  # [B, m, D]
        R = Gm - X
        H = R @ R.transpose(1, 2)  # [B, m, m]
        scale = H.diagonal(dim1=1, dim2=2).mean(-1).clamp_min(1e-12)[:, None, None]
        H = H + self.lam * scale * torch.eye(H.shape[1], device=H.device)
        w = torch.linalg.solve(H, torch.ones(B, H.shape[1], 1, device=H.device))
        w = w / w.sum(1, keepdim=True)
        nxt = (w.transpose(1, 2) @ Gm)[:, 0]
        return nxt.reshape(gx.shape).to(gx.dtype)


def iterate(step, h0: torch.Tensor, K: int, solver: str, anderson_m: int):
    """Yield (k, h_k, residual of h_{k-1}) for k = 1..K; `step(h) -> (G(h), residual of h)`."""
    acc = Anderson(anderson_m) if solver == "anderson" else None
    h = h0
    for k in range(1, K + 1):
        gh, res = step(h)
        h = gh if acc is None else acc(h, gh)
        yield k, h, res


def n_loop(m) -> int:
    """Blocks per loop: one evaluation of G costs this many block applications."""
    return 1 + sum(1 for _ in m.phi_extra)


def first_below(res: np.ndarray, tol: float, k_max: int) -> np.ndarray:
    """res: [K, B] residuals at k = 1..K -> first k with res < tol, k_max if never."""
    hit = res < tol
    return np.where(hit.any(0), hit.argmax(0) + 1, k_max)


@torch.no_grad()
def converge(step, h0, k: int, anderson_m: int) -> tuple[torch.Tensor, torch.Tensor]:
    out = (h0, torch.empty(0))
    for _, h, res in iterate(step, h0, k, "anderson", anderson_m):
        out = (h, res)
    return out


@torch.no_grad()
def cold_curve(name, m: FixedPointPFN, sets, ns, k_max, solvers, curve_ks, tols, anderson_m, k_target):
    L = n_loop(m)
    curve, stop = [], []
    for d, ((x, y, xt, yt), nf) in sets.items():
        fn = np.arange(len(x))
        for n in ns:
            e = m.inject(x[:, :n], y[:, :n], nf)
            h_c, res_c = converge(lambda h, e=e: m.step(h, e), m.init_state(e), k_target, anderson_m)
            conv = fn_nll(m, m.decode(m.memory(h_c), xt, nf), yt).cpu().numpy()
            res_c = res_c.cpu().numpy()
            for solver in solvers:
                R, N = [], []
                for k, h, res in iterate(lambda h, e=e: m.step(h, e), m.init_state(e), k_max, solver, anderson_m):
                    nll = fn_nll(m, m.decode(m.memory(h), xt, nf), yt).cpu().numpy()
                    R.append(res.cpu().numpy())
                    N.append(nll)
                    if k in curve_ks:
                        curve.append(
                            pd.DataFrame(
                                dict(
                                    model=name,
                                    solver=solver,
                                    d=d,
                                    n=n,
                                    k=k,
                                    block_apps=k * L,
                                    function=fn,
                                    residual=R[-1],
                                    nll=nll,
                                )
                            )
                        )
                R, N = np.stack(R), np.stack(N)
                for tol in tols:
                    ks = first_below(R, tol, k_max)
                    stop.append(
                        pd.DataFrame(
                            dict(
                                model=name,
                                solver=solver,
                                tol=tol,
                                d=d,
                                n=n,
                                function=fn,
                                k_stop=ks,
                                block_apps=ks * L,
                                nll=N[ks - 1, fn],
                                nll_conv=conv,
                                conv_residual=res_c,
                            )
                        )
                    )
    return curve, stop


@torch.no_grad()
def warm_and_locality(
    name, m: FixedPointPFN, sets, n_olds, k_warm_max, k_target, solvers, quantiles, tols, anderson_m, loc_functions
):
    L = n_loop(m)
    warm, wstop, loc = [], [], []
    for d, ((x, y, xt, _), nf) in sets.items():
        fn = np.arange(len(x))
        for n_old in n_olds:
            e_old = m.inject(x[:, :n_old], y[:, :n_old], nf)
            h_old, _ = converge(lambda h, e=e_old: m.step(h, e), m.init_state(e_old), k_target, anderson_m)
            mem_old = m.memory(h_old)
            x_new = x[:, n_old : n_old + 1]
            lg_new = m.decode(mem_old, x_new, nf).float()  # [B, 1, bins]
            old_pred = m.decode(mem_old, xt, nf)
            variants = {"natural": y[:, n_old : n_old + 1]}
            for q in quantiles:
                variants[f"q{q:g}"] = m.bar_dist.icdf(lg_new, q).reshape(-1, 1).to(y.dtype)
            for variant, y_new in variants.items():
                xs, ys = torch.cat([x[:, :n_old], x_new], 1), torch.cat([y[:, :n_old], y_new], 1)
                e = m.inject(xs, ys, nf)
                surprise = m.bar_dist(lg_new, y_new)[:, 0].cpu().numpy()
                h_t, res_t = converge(lambda h, e=e: m.step(h, e), m.init_state(e), k_target, anderson_m)
                target = m.decode(m.memory(h_t), xt, nf)
                shift = bar_kl(target, old_pred).mean(-1).cpu().numpy()
                for solver in solvers:
                    h0 = m.fold_init(h_old, e[:, -1:], x_new, nf)
                    K, R = [bar_kl(target, m.decode(m.memory(h0), xt, nf)).mean(-1).cpu().numpy()], []
                    fold = lambda h, e=e, n=n_old: m.fold_step(h, e, n)  # noqa: E731
                    for _, h, res in iterate(fold, h0, k_warm_max, solver, anderson_m):
                        K.append(bar_kl(target, m.decode(m.memory(h), xt, nf)).mean(-1).cpu().numpy())
                        R.append(res.cpu().numpy())
                    K, R = np.stack(K), np.stack(R)
                    for k in range(0, k_warm_max + 1):
                        warm.append(
                            pd.DataFrame(
                                dict(
                                    model=name,
                                    solver=solver,
                                    d=d,
                                    n_old=n_old,
                                    variant=variant,
                                    function=fn,
                                    k=k,
                                    residual=R[k - 1] if k > 0 else np.nan,
                                    kl=K[k],
                                    surprise=surprise,
                                    shift=shift,
                                )
                            )
                        )
                    for tol in tols:
                        ks = first_below(R, tol, k_warm_max)
                        wstop.append(
                            pd.DataFrame(
                                dict(
                                    model=name,
                                    solver=solver,
                                    tol=tol,
                                    d=d,
                                    n_old=n_old,
                                    variant=variant,
                                    function=fn,
                                    k_stop=ks,
                                    block_apps=ks * L,
                                    kl=K[ks, fn],
                                    surprise=surprise,
                                    shift=shift,
                                    target_residual=res_t.cpu().numpy(),
                                )
                            )
                        )
                # locality: how far each context token's memory state moves, against its distance to x_new
                nl = min(loc_functions, len(x))
                mem_new = m.memory(h_t)[:nl, :n_old]
                disp = (mem_new - mem_old[:nl]).norm(dim=-1)
                rel = disp / mem_old[:nl].norm(dim=-1).clamp_min(1e-8)
                dist = (x[:nl, :n_old] - x_new[:nl]).norm(dim=-1)
                loc.append(
                    pd.DataFrame(
                        dict(
                            model=name,
                            d=d,
                            n_old=n_old,
                            variant=variant,
                            function=np.repeat(np.arange(nl), n_old),
                            i=np.tile(np.arange(n_old), nl),
                            dist=dist.flatten().cpu().numpy(),
                            disp=disp.flatten().cpu().numpy(),
                            rel_disp=rel.flatten().cpu().numpy(),
                            surprise=np.repeat(surprise[:nl], n_old),
                            shift=np.repeat(shift[:nl], n_old),
                        )
                    )
                )
    return warm, wstop, loc


def eval_solver(cfg: DictConfig, run: Run) -> float:
    t = cfg.task
    dev = device_of(t.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not t.checkpoints:
        raise ValueError("eval_solver needs task.checkpoints='{name: path relative to the runs root, ...}'")
    sets, _ = held_out(to_dict(cfg.prior), list(t.dims), t.n_functions, t.n_max, t.n_test, t.data_seed, dev)
    runs_root = Path(cfg.paths.runs)
    records, refs, summary = [], [], {}
    solvers, tols = list(t.solvers), list(t.tols)
    for name, rel in t.checkpoints.items():
        model, ck = load_model(runs_root / rel, dev)
        fp = isinstance(model, FixedPointPFN)
        records.append(
            dict(
                model=name,
                path=str(rel),
                step=ck.get("step"),
                sweep_id=ck.get("sweep_id"),
                git_commit=ck.get("git_commit"),
                n_params=sum(p.numel() for p in model.parameters()),
                n_loop_layers=n_loop(model) if fp else np.nan,
            )
        )
        print(f"{name}: {records[-1]}", flush=True)
        if not fp:
            with torch.no_grad():
                for d, ((x, y, xt, yt), nf) in sets.items():
                    for n in t.ns:
                        nll = fn_nll(model, model(x[:, :n], y[:, :n], xt, n_features=nf), yt).cpu().numpy()
                        refs.append(pd.DataFrame(dict(model=name, d=d, n=n, function=np.arange(len(x)), nll=nll)))
            continue
        curve, stop = cold_curve(
            name, model, sets, list(t.ns), t.k_max, solvers, set(t.curve_ks), tols, t.anderson_m, t.k_target
        )
        warm, wstop, loc = warm_and_locality(
            name,
            model,
            sets,
            list(t.n_olds),
            t.k_warm_max,
            t.k_target,
            solvers,
            list(t.quantiles),
            tols,
            t.anderson_m,
            t.loc_functions,
        )
        for kind, rows in (("curve", curve), ("stop", stop), ("warm", warm), ("warm_stop", wstop), ("locality", loc)):
            run.log_table(f"{kind}__{name}", pd.concat(rows, ignore_index=True))
        st = pd.concat(stop, ignore_index=True)
        for solver in solvers:
            s = st[(st.solver == solver) & (st.tol == 1e-3)]
            summary[f"{name}/{solver}/block_apps_tol1e-3"] = float(s.block_apps.mean())
            summary[f"{name}/{solver}/dnll_tol1e-3"] = float((s.nll - s.nll_conv).mean())
        print(f"{name}: done", flush=True)
    run.log_table("checkpoints", pd.DataFrame(records))
    if refs:
        run.log_table("ref", pd.concat(refs, ignore_index=True))
    run.log_summary(**summary)
    print(summary, flush=True)
    return float(next(iter(summary.values()), float("nan")))

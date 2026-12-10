"""Compute–accuracy and fold-in probes of `LoopedPFN` (#9, design "Contraction first", notebook 15).

Loads `LoopedPFN` checkpoints (paths relative to the runs root; plain PFNs are references) and evaluates them on
the held-out RFF-GP sets of eval_foldin (`data_seed`, nested context prefixes). Plain Picard iteration (the
solver probe, notebook 13, found Anderson not useful). Costs are block applications: a context loop costs
n_loop_layers block applications over all n context tokens; a query loop costs n_loop_layers (read-only) block
applications per query.

Tables (one per model where it says so):
  curve__<m>   (d, n, function, k, kq, ctx_residual, q_residual, nll): cold context solve from zero, read out after
               k context loops (`curve_ks`) with kq query loops (`query_ks`); nll and q_residual are means over the
               test points.
  stop__<m>    (tol, d, n, function, k_stop, kq_stop, nll, nll_conv, conv_residual): residual stopping, the context at
               its first loop with residual < tol (k_max if never), each query at its first loop with residual < tol
               (kq_max if never; kq_stop is the mean over queries); nll_conv: k_target context and kq_max query loops.
  warm__<m>    (d, n_old, variant, function, k, residual, kl, surprise, shift): fold one point into the converged
               context of n_old points; kl = KL(target || readout after k warm loops), queries solved for `kq_conv`
               loops, target = the converged cold solve of the n_old + 1 points; k = 0: the old context with the new
               token appended at 0, before any loop. variant: `natural` (the next point of the held-out sequence)
               or `q<p>` (the same x, y = the p-quantile of the old predictive there: controlled surprise).
  warm_stop__<m> (tol, d, n_old, variant, function, k_stop, kl, surprise, shift)
  locality__<m> (d, n_old, variant, function, i, dist, disp, rel_disp, surprise, shift): per old context token i, the
               movement of its state between the converged old and new solves against its distance to x_new.
  seq__<m>     (d, mode, order, t, function, kl_cold, kl_ref, nll, loops): points inserted one at a time from t = 1,
               each fold-in running `k_warm` loops (mode `k<K>`) or until its residual < tol (mode `tol<tol>`, at
               most k_warm_max); kl_cold = KL(cold converged solve of the same first t points || sequential);
               kl_ref = KL(order A || this order) when both hold the same set (t = n_max); loops = mean warm loops
               per insertion up to t.
  coldpc__<m>  (d, n, function, k, res, res_max, pchange_max, pchange_mean, kl_conv_mean, kl_conv_q95, nll): the cold
               solve read out after every context loop k with the model's query depth (`kq_conv`): res_max = the
               per-token maximum residual; pchange = KL(readout after k - 1 || after k) over the test queries (k = 1:
               against the readout after loop 1 itself, i.e. inf); kl_conv = KL(converged || readout after k).
  ref          (model, d, n, function, nll): plain reference models (the PFN).

Round 2 (notebook 18): `kq_conv: null` uses each model's own query depth (`LoopedPFN.k_query_eval`, the trained
fixed depth when `query_depth` is set). A fixed-depth model's queries in `stop` run that depth (no query residual
stopping). `stop` and `warm_stop` carry a `rule`: `res` (whole-state residual), `resmax` (per-token maximum) and,
in warm_stop, `pchange` (max over the test queries of KL(readout after k - 1 || after k); k = 1 compares with the
old predictive). warm adds res_max, kl_q95 (95% quantile over queries of the KL to the target), pchange_max and
pchange_mean. seq modes: `k<K>`, `tol<tol>` (residual), `rmax<tol>` (per-token maximum), `pc<tol>` (pchange_max).
New tokens start at the model's start state (`LoopedPFN.append` with their injections).
  checkpoints  (model, path, step, sweep_id, git_commit, n_params, n_loop_layers, marker)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig

from ..experimental.contract import ContextState, LoopedPFN
from ..experimental.foldin import bar_kl
from ..tracking.sink import Run
from .common import device_of, to_dict
from .eval_foldin import fn_nll, held_out, load_model
from .eval_solver import first_below


@torch.no_grad()
def query_traj(m: LoopedPFN, s: ContextState, xt, yt, nf, kq_max: int):
    """Queries from 0 for kq_max loops -> (nll [kq_max, B, T], residual [kq_max, B, T]) on the test points."""
    eq = m.inject_query(xt, nf)
    hq, nll, res = torch.zeros_like(eq), [], []
    for _ in range(kq_max):
        hq, r = m.query_step(hq, eq, s.cache)
        lg = m.out_head(m.out_ln(hq)).float()
        nll.append(m.bar_dist(lg, yt))
        res.append(r)
    return torch.stack(nll).cpu().numpy(), torch.stack(res).cpu().numpy()


@torch.no_grad()
def predict(m: LoopedPFN, s: ContextState, xt, nf, kq: int) -> torch.Tensor:
    return m.query_solve(s, m.inject_query(xt, nf), kq)[0].float()


@torch.no_grad()
def converge(m: LoopedPFN, e, s: ContextState, k: int) -> ContextState:
    return m.solve(e, s, k)[0]


def resid(s: ContextState) -> torch.Tensor:
    assert s.residual is not None, "a state produced by `step`"
    return s.residual


def resid_max(s: ContextState) -> torch.Tensor:
    assert s.residual_max is not None, "a state produced by `step`"
    return s.residual_max


def kl_stats(p: torch.Tensor, q: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """KL(p || q) over the test points [B, T] -> (mean, 95% quantile, max) per function."""
    kl = bar_kl(p, q).float()
    return kl.mean(-1).cpu().numpy(), kl.quantile(0.95, dim=-1).cpu().numpy(), kl.amax(-1).cpu().numpy()


def first_below_q(res: np.ndarray, tol: float) -> np.ndarray:
    """res [K, B, T] -> index (0-based loop) of the first residual < tol per (B, T), K - 1 if never."""
    hit = res < tol
    return np.where(hit.any(0), hit.argmax(0), res.shape[0] - 1)


@torch.no_grad()
def cold(name, m: LoopedPFN, sets, ns, k_max, curve_ks, query_ks, kq_max, tols, k_target, kq_conv):
    curve, stop, cpc = [], [], []
    for d, ((x, y, xt, yt), nf) in sets.items():
        fn = np.arange(len(x))
        for n in ns:
            e = m.inject(x[:, :n], y[:, :n], nf)
            sc = converge(m, e, m.init_state(e), k_target)
            p_conv = predict(m, sc, xt, nf, kq_conv)
            nll_conv = (
                fn_nll(m, p_conv, yt).cpu().numpy()
                if m.query_depth
                else query_traj(m, sc, xt, yt, nf, kq_max)[0][-1].mean(-1)
            )
            s, R, RM, QN, QR, prev = m.init_state(e), [], [], {}, {}, None
            for k in range(1, k_max + 1):
                s = m.step(s, e)
                R.append(resid(s).cpu().numpy())
                RM.append(resid_max(s).cpu().numpy())
                QN[k], QR[k] = query_traj(m, s, xt, yt, nf, kq_max)
                p = predict(m, s, xt, nf, kq_conv)
                pc_mean, _, pc_max = kl_stats(prev, p) if prev is not None else (np.full(len(fn), np.inf),) * 3
                kl_mean, kl_q95, _ = kl_stats(p_conv, p)
                prev = p
                cpc.append(
                    pd.DataFrame(
                        dict(
                            model=name,
                            d=d,
                            n=n,
                            function=fn,
                            k=k,
                            res=R[-1],
                            res_max=RM[-1],
                            pchange_max=pc_max,
                            pchange_mean=pc_mean,
                            kl_conv_mean=kl_mean,
                            kl_conv_q95=kl_q95,
                            nll=fn_nll(m, p, yt).cpu().numpy(),
                        )
                    )
                )
                if k in curve_ks:
                    for kq in query_ks:
                        curve.append(
                            pd.DataFrame(
                                dict(
                                    model=name,
                                    d=d,
                                    n=n,
                                    function=fn,
                                    k=k,
                                    kq=kq,
                                    ctx_residual=R[-1],
                                    ctx_res_max=RM[-1],
                                    q_residual=QR[k][kq - 1].mean(-1),
                                    nll=QN[k][kq - 1].mean(-1),
                                )
                            )
                        )
            for rule, RR in (("res", np.stack(R)), ("resmax", np.stack(RM))):
                for tol in tols:
                    ks = first_below(RR, tol, k_max)
                    nll, kqs = np.empty(len(fn)), np.empty(len(fn))
                    for b, kk in enumerate(ks):
                        if m.query_depth:  # fixed depth: no query stopping
                            j = np.full(QR[int(kk)].shape[-1], m.query_depth - 1)
                        else:
                            j = first_below_q(QR[int(kk)][:, b : b + 1], tol)[0]  # [T]
                        nll[b] = QN[int(kk)][j, b, np.arange(len(j))].mean()
                        kqs[b] = (j + 1).mean()
                    stop.append(
                        pd.DataFrame(
                            dict(
                                model=name,
                                rule=rule,
                                tol=tol,
                                d=d,
                                n=n,
                                function=fn,
                                k_stop=ks,
                                kq_stop=kqs,
                                nll=nll,
                                nll_conv=nll_conv,
                                conv_residual=resid(sc).cpu().numpy(),
                            )
                        )
                    )
    return curve, stop, cpc


@torch.no_grad()
def warm_and_locality(name, m: LoopedPFN, sets, n_olds, k_warm_max, k_target, kq_conv, quantiles, tols, loc_functions):
    warm, wstop, loc = [], [], []
    for d, ((x, y, xt, _), nf) in sets.items():
        fn = np.arange(len(x))
        for n_old in n_olds:
            e_old = m.inject(x[:, :n_old], y[:, :n_old], nf)
            s_old = converge(m, e_old, m.init_state(e_old), k_target)
            x_new = x[:, n_old : n_old + 1]
            lg_new = predict(m, s_old, x_new, nf, kq_conv)  # [B, 1, bins]
            old_pred = predict(m, s_old, xt, nf, kq_conv)
            variants = {"natural": y[:, n_old : n_old + 1]}
            for q in quantiles:
                variants[f"q{q:g}"] = m.bar_dist.icdf(lg_new, q).reshape(-1, 1).to(y.dtype)
            for variant, y_new in variants.items():
                e = m.inject(torch.cat([x[:, :n_old], x_new], 1), torch.cat([y[:, :n_old], y_new], 1), nf)
                surprise = m.bar_dist(lg_new, y_new)[:, 0].cpu().numpy()
                s_t = converge(m, e, m.init_state(e), k_target)
                target = predict(m, s_t, xt, nf, kq_conv)
                shift = bar_kl(target, old_pred).mean(-1).cpu().numpy()
                s = m.append(s_old, e[:, -1:], m.inject_query(x_new, nf))
                # k = 0: the appended state has no cache yet; one loop's keys are needed to read it, so k = 0 is
                # reported as the old predictive (what the queries read before any fold-in loop)
                kl0 = kl_stats(target, old_pred)
                KL, KQ, R, RM, PCM, PCA, prev = [kl0[0]], [kl0[1]], [], [], [], [], old_pred
                for _ in range(k_warm_max):
                    s = m.step(s, e)
                    p = predict(m, s, xt, nf, kq_conv)
                    kl_mean, kl_q95, _ = kl_stats(target, p)
                    pc_mean, _, pc_max = kl_stats(prev, p)
                    prev = p
                    KL.append(kl_mean)
                    KQ.append(kl_q95)
                    PCM.append(pc_max)
                    PCA.append(pc_mean)
                    R.append(resid(s).cpu().numpy())
                    RM.append(resid_max(s).cpu().numpy())
                KL, KQ, R, RM, PCM, PCA = map(np.stack, (KL, KQ, R, RM, PCM, PCA))
                nan = np.full(len(fn), np.nan)
                for k in range(k_warm_max + 1):
                    warm.append(
                        pd.DataFrame(
                            dict(
                                model=name,
                                d=d,
                                n_old=n_old,
                                variant=variant,
                                function=fn,
                                k=k,
                                residual=R[k - 1] if k > 0 else nan,
                                res_max=RM[k - 1] if k > 0 else nan,
                                pchange_max=PCM[k - 1] if k > 0 else nan,
                                pchange_mean=PCA[k - 1] if k > 0 else nan,
                                kl=KL[k],
                                kl_q95=KQ[k],
                                surprise=surprise,
                                shift=shift,
                            )
                        )
                    )
                for rule, RR in (("res", R), ("resmax", RM), ("pchange", PCM)):
                    for tol in tols:
                        ks = first_below(RR, tol, k_warm_max)
                        wstop.append(
                            pd.DataFrame(
                                dict(
                                    model=name,
                                    rule=rule,
                                    tol=tol,
                                    d=d,
                                    n_old=n_old,
                                    variant=variant,
                                    function=fn,
                                    k_stop=ks,
                                    kl=KL[ks, fn],
                                    kl_q95=KQ[ks, fn],
                                    surprise=surprise,
                                    shift=shift,
                                )
                            )
                        )
                nl = min(loc_functions, len(x))
                h_old, h_new = s_old.h[:nl], s_t.h[:nl, :n_old]
                disp = (h_new - h_old).norm(dim=-1)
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
                            rel_disp=(disp / h_old.norm(dim=-1).clamp_min(1e-8)).flatten().cpu().numpy(),
                            surprise=np.repeat(surprise[:nl], n_old),
                            shift=np.repeat(shift[:nl], n_old),
                        )
                    )
                )
    return warm, wstop, loc


@torch.no_grad()
def seq(name, m: LoopedPFN, sets, modes, ts, k_target, k_warm_max, kq_conv, seed):
    rows = []
    for d, ((x, y, xt, yt), nf) in sets.items():
        n_max, fn = x.shape[1], np.arange(len(x))
        g = torch.Generator().manual_seed(seed + d)
        orders = {"A": torch.arange(n_max), "B100": torch.randperm(n_max, generator=g)}
        e_all = m.inject(x, y, nf)
        cold_pred = {}
        for t in ts:
            cold_pred[t] = predict(m, converge(m, e_all[:, :t], m.init_state(e_all[:, :t]), k_target), xt, nf, kq_conv)
        eq_all = m.inject_query(x, nf)
        for mode in modes:
            ref = {}
            for oname, perm in orders.items():
                e, eqp = e_all[:, perm.to(e_all.device)], eq_all[:, perm.to(e_all.device)]
                s = converge(m, e[:, :1], m.init_state(e[:, :1]), k_target)
                loops = np.zeros(len(x))
                for t in range(2, n_max + 1):
                    prev = predict(m, s, xt, nf, kq_conv) if mode.startswith("pc") else None
                    s = m.append(s, e[:, t - 1 : t], eqp[:, t - 1 : t])
                    if mode.startswith("k"):
                        s = converge(m, e[:, :t], s, int(mode[1:]))
                        loops += int(mode[1:])
                    else:  # stopping per function: loop until every function's criterion < tol
                        kind = next(k for k in ("tol", "rmax", "pc") if mode.startswith(k))
                        tol, done = float(mode[len(kind) :]), torch.zeros(len(x), dtype=torch.bool, device=e.device)
                        for _ in range(k_warm_max):
                            s_n = m.step(s, e[:, :t])
                            keep = done.view(-1, 1, 1)  # functions already below tol keep their state
                            s = ContextState(
                                torch.where(keep, s.h, s_n.h),
                                torch.where(done.view(-1, 1), s.r, s_n.r),
                                s_n.cache,
                                s_n.residual,
                            )
                            loops += (~done).cpu().numpy()
                            if kind == "tol":
                                crit = resid(s_n)
                            elif kind == "rmax":
                                crit = resid_max(s_n)
                            else:  # the queries read s_n's cache: the readout after this loop
                                assert prev is not None
                                p = predict(m, s_n, xt, nf, kq_conv)
                                crit = bar_kl(prev, p).amax(-1)
                                prev = torch.where(done.view(-1, 1, 1), prev, p)
                            done = done | (crit < tol)
                            if bool(done.all()):
                                break
                        # the cache must be the final states': one more read-only pass is not counted as a loop
                        s = ContextState(s.h, s.r, m.f(s, e[:, :t])[1], s.residual)
                    if t not in ts:
                        continue
                    pred = predict(m, s, xt, nf, kq_conv)
                    if oname == "A":
                        ref[t] = pred
                    kl_cold = (
                        bar_kl(cold_pred[t], pred).mean(-1).cpu().numpy()
                        if oname == "A" or t == n_max
                        else np.full(len(x), np.nan)
                    )
                    kl_ref = (
                        bar_kl(ref[t], pred).mean(-1).cpu().numpy()
                        if oname != "A" and t == n_max
                        else np.full(len(x), np.nan)
                    )
                    rows.append(
                        pd.DataFrame(
                            dict(
                                model=name,
                                d=d,
                                mode=mode,
                                order=oname,
                                t=t,
                                function=fn,
                                kl_cold=kl_cold,
                                kl_ref=kl_ref,
                                nll=fn_nll(m, pred, yt).cpu().numpy(),
                                loops=loops / (t - 1),
                            )
                        )
                    )
    return rows


def eval_contract(cfg: DictConfig, run: Run) -> float:
    t = cfg.task
    dev = device_of(t.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not t.checkpoints:
        raise ValueError("eval_contract needs task.checkpoints='{name: path relative to the runs root, ...}'")
    sets, _ = held_out(to_dict(cfg.prior), list(t.dims), t.n_functions, t.n_max, t.n_test, t.data_seed, dev)
    runs_root = Path(cfg.paths.runs)
    records, refs, summary = [], [], {}
    for name, rel in t.checkpoints.items():
        model, ck = load_model(runs_root / rel, dev)
        lp = isinstance(model, LoopedPFN)
        records.append(
            dict(
                model=name,
                path=str(rel),
                step=ck.get("step"),
                sweep_id=ck.get("sweep_id"),
                git_commit=ck.get("git_commit"),
                n_params=sum(p.numel() for p in model.parameters()),
                n_loop_layers=model.n_loop if lp else np.nan,
                marker=model.marker if lp else None,
                query_depth=model.query_depth if lp else None,
                start=model.start if lp else None,
                alpha=float(torch.as_tensor(model.alpha).detach()) if lp else np.nan,
            )
        )
        print(f"{name}: {records[-1]}", flush=True)
        if not lp:
            with torch.no_grad():
                for d, ((x, y, xt, yt), nf) in sets.items():
                    for n in t.ns:
                        nll = fn_nll(model, model(x[:, :n], y[:, :n], xt, n_features=nf), yt).cpu().numpy()
                        refs.append(pd.DataFrame(dict(model=name, d=d, n=n, function=np.arange(len(x)), nll=nll)))
            continue
        kq_conv = t.kq_conv or model.k_query_eval
        curve, stop, cpc = cold(
            name,
            model,
            sets,
            list(t.ns),
            t.k_max,
            set(t.curve_ks),
            list(t.query_ks),
            t.kq_max,
            list(t.tols),
            t.k_target,
            kq_conv,
        )
        warm, wstop, loc = warm_and_locality(
            name,
            model,
            sets,
            list(t.n_olds),
            t.k_warm_max,
            t.k_target,
            kq_conv,
            list(t.quantiles),
            list(t.tols),
            t.loc_functions,
        )
        sq = seq(name, model, sets, list(t.seq_modes), list(t.seq_ts), t.k_target, t.k_warm_max, kq_conv, cfg.seed)
        for kind, rows in (
            ("curve", curve),
            ("stop", stop),
            ("coldpc", cpc),
            ("warm", warm),
            ("warm_stop", wstop),
            ("locality", loc),
            ("seq", sq),
        ):
            run.log_table(f"{kind}__{name}", pd.concat(rows, ignore_index=True))
        st = pd.concat(stop, ignore_index=True)
        s = st[(st.tol == 1e-2) & (st.rule == "res")]
        summary[f"{name}/nll_conv"] = float(s.nll_conv.mean())
        summary[f"{name}/ctx_loops_tol1e-2"] = float(s.k_stop.mean())
        summary[f"{name}/dnll_tol1e-2"] = float((s.nll - s.nll_conv).mean())
        print(f"{name}: done", flush=True)
    run.log_table("checkpoints", pd.DataFrame(records))
    if refs:
        run.log_table("ref", pd.concat(refs, ignore_index=True))
    run.log_summary(**summary)
    print(summary, flush=True)
    return float(next(iter(summary.values()), float("nan")))

"""Coherence (A) and self-certification (B) of PFN-style surrogates (#9; design notes "Assessment after the pilot";
notebook 09). Compares surrogates on outputs only, with the exact GP (true hyperparameters of each RFF draw; an exact
Bayesian model, hence an exact martingale) put through the same estimators as the null.

Update rule of a surrogate: a FixedPointPFN folds (x, y) into its converged memory (`fold_k` loops); any other surrogate
re-runs with (x, y) appended to its context; the oracle conditions the GP.

Tables (per model where large: <kind>__<model>):
  gap        (model, d, n, function, dist, cramer, cramer_shift, kl_mix, epig_bias, shift, mi): one query x (a random
             test point; `dist` = distance to the nearest context point), 2M outcomes y_m ~ p(.|D, x), update
             predictives q_m on the test points. cramer = unbiased split-half estimate of the squared Cramer distance
             ||F_p - E F_q||^2 (0 for a martingale); cramer_shift = E_m ||F_p - F_q_m||^2 (its scale); kl_mix =
             KL(p || mean_m q_m); shift = E_m KL(q_m || p) ("expected belief shift"); mi = E_m KL(q_m || mean q) (the
             EPIG-style mutual information); epig_bias = shift - mi = KL(mean q || p).
  drift      (model, d, n, r, function, cramer_avg): predictive-resampling chains of R steps (x uniform, y from the
             model, updated), C chains: Cramer distance between the starting predictive and the chain-averaged
             predictive after r steps on the test points (finite C: compare with the oracle).
  xstar      (model, d, n, function, logp_true, entropy, tv_oracle, tv_null): p(x* | D) on a grid of G points by
             predictive resampling (the grid's y imputed one at a time in random order, updating after each; noise-free,
             so the imputed values are the function); `indep` = no updates (each grid y from p(.|D)) as a null.
             logp_true: log-probability of the true argmin cell (add-half smoothing); tv_oracle: total variation to the
             oracle's p(x*|D) (exact joint GP samples); tv_null: TV between two halves of the oracle samples (floor).
  certificate (model, source, d, n, function, nll, nll_oracle, residual, loops, init_kl, seed_js): per function, the
             error (nll - nll_oracle; the oracle scored on the same bars) and label-free diagnostics: fixed-point
             residual at k_eval, loops to residual 1e-3 (cap k_cert), KL between zero- and random-start predictions;
             seed_js = JS divergence to the `seed_partner` model's predictions (the ensemble certificate).
             source: in_prior or short_ls. The oracle knows each draw's hyperparameters; the models' target
             marginalises them, so nll - nll_oracle includes that knowledge gap (rank-based use only).
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig

from ..experimental.foldin import FixedPointPFN, bar_kl, update_logits
from ..priors import build_prior
from ..priors.rff_gp import RFFGPPrior
from ..tracking.sink import Run
from .common import device_of, to_dict
from .eval_foldin import load_model


# --- the exact GP as a surrogate on the bar grid ----------------------------------------------------------------
class Oracle:
    """Exact SE-ARD GP with each draw's true hyperparameters; predictive bar logits on the prior's cdf scale."""

    def __init__(self, p: RFFGPPrior, borders: torch.Tensor, nugget: float):
        self.p, self.nugget = p, nugget
        self.ls = p.lengthscale.double()[:, None, :]
        self.s2 = p.outputscale.double()
        # raw-scale values of the bar borders: invert the (monotone) marginal cdf by bisection
        b = borders.double().to(p.lengthscale.device)
        lo, hi = torch.full_like(b, -60.0), torch.full_like(b, 60.0)
        for _ in range(80):
            mid = (lo + hi) / 2
            below = p.to_unit(mid.float()).double() < b
            lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
        r = (lo + hi) / 2
        r[0], r[-1] = -math.inf, math.inf
        self.raw_borders = r

    def k(self, a, b):
        return self.s2[:, None, None] * torch.exp(-0.5 * torch.cdist(a / self.ls, b / self.ls).square())

    def predict(self, x, f, xs):
        """Posterior mean and variance of f at xs given raw values f at x (float64). x may have zero points."""
        s2 = self.s2[:, None]
        if x.shape[1] == 0:
            return torch.zeros(xs.shape[:2], dtype=torch.float64, device=xs.device), s2.expand(-1, xs.shape[1]) * (
                1 + self.nugget
            )
        n = x.shape[1]
        K = self.k(x.double(), x.double()) + self.nugget * self.s2[:, None, None] * torch.eye(
            n, dtype=torch.float64, device=x.device
        )
        L = torch.linalg.cholesky(K)
        Ks = self.k(x.double(), xs.double())
        A = torch.cholesky_solve(Ks, L)
        mu = (A * f.double()[..., None]).sum(1)
        v = (s2 * (1 + self.nugget) - (Ks * A).sum(1)).clamp_min(1e-12)
        return mu, v

    def logits(self, mu, v):
        z = (self.raw_borders[None, None, :] - mu[..., None]) / v.sqrt()[..., None]
        cdf = 0.5 * (1 + torch.erf(z / math.sqrt(2)))
        return torch.log((cdf[..., 1:] - cdf[..., :-1]).clamp_min(1e-30)).float()

    def raw(self, x):
        return self.p.raw(x)


# --- estimators -------------------------------------------------------------------------------------------------
def cdf(logits):
    return torch.cumsum(torch.softmax(logits.float(), -1), -1)


def gap_stats(w, lp, up):
    """lp [B, N, bins]; up [B, 2M, N, bins] -> per-function stats (dict of [B] tensors)."""
    M2 = up.shape[1]
    fp, fq = cdf(lp), cdf(up)
    fa, fb = fq[:, : M2 // 2].mean(1), fq[:, M2 // 2 :].mean(1)
    cramer = ((fp - fa) * (fp - fb) * w).sum(-1).mean(-1)
    cramer_shift = ((fq - fp[:, None]) ** 2 * w).sum(-1).mean((1, 2))
    q = torch.softmax(up.float(), -1)
    mix = torch.log(q.mean(1).clamp_min(1e-30))
    kl_mix = bar_kl(lp, mix).mean(-1)
    shift = torch.stack([bar_kl(up[:, m], lp).mean(-1) for m in range(M2)], 1).mean(1)
    mi = torch.stack([bar_kl(up[:, m], mix).mean(-1) for m in range(M2)], 1).mean(1)
    return dict(cramer=cramer, cramer_shift=cramer_shift, kl_mix=kl_mix, shift=shift, mi=mi, epig_bias=shift - mi)


class Surrogate:
    """Uniform interface: predictive logits for a context, and its update rule."""

    def __init__(self, name, model, fold_k: int, k_eval: int):
        self.name, self.m, self.fold_k, self.k_eval = name, model, fold_k, k_eval

    @property
    def fixed(self):
        return isinstance(self.m, FixedPointPFN)

    def state(self, x, y, nf):
        if self.fixed:
            e = self.m.inject(x, y, nf)
            h, _ = self.m.solve(e, self.m.init_state(e), self.k_eval)
            return h
        return None

    def predict(self, x, y, xt, nf, h=None):
        if self.fixed:
            h = self.state(x, y, nf) if h is None else h
            return self.m.decode(self.m.memory(h), xt, nf)
        return self.m(x, y, xt, n_features=nf)

    def sample(self, logits, n, g):
        return self.m.bar_dist.sample(logits.float(), n, generator=g)

    def append(self, x, y, h, x_new, y_new, nf):
        """Condition on one more point per function: -> new state (fixed point) or None."""
        if not self.fixed:
            return None
        e = self.m.inject(torch.cat([x, x_new], 1), torch.cat([y, y_new], 1), nf)
        h2, _ = self.m.fold_in(h, e, x.shape[1], self.fold_k, x_new=x_new, n_features=nf)
        return h2


# --- (1) martingale gap -----------------------------------------------------------------------------------------
@torch.no_grad()
def gap(s: Surrogate | None, oracle: Oracle | None, name, d, x, y, xt, nf, ns, M2, g, w, chunk: int = 32):
    """In chunks of `chunk` functions: [chunk, M2, n_test, bins] update logits at a time."""
    rows = []
    B = x.shape[0]
    for n in ns:
        stats: dict[str, list] = {}
        for i in range(0, B, chunk):
            sl = slice(i, i + chunk)
            xc, yc, xtc, nfc = x[sl, :n], y[sl, :n], xt[sl], nf[sl]
            xq, xs = xtc[:, :1], xtc[:, 1:]
            if s is not None:
                h = s.state(xc, yc, nfc)
                lp_all = s.predict(xc, yc, xtc, nfc, h)
                lp, lq = lp_all[:, 1:], lp_all[:, 0]
                yq = s.sample(lq, M2, g)
                batch = dict(x_train=xc, y_train=yc, x_test=xs, n_features=nfc)
                up = update_logits(s.m, batch, xq, yq, h_old=h, K=s.fold_k)
            else:
                assert oracle is not None
                ls, s2 = oracle.ls, oracle.s2
                oracle.ls, oracle.s2 = ls[sl], s2[sl]
                f = oracle.raw(x[:, :n])[sl].double()
                mu, v = oracle.predict(xc, f, xs)
                lp = oracle.logits(mu, v)
                mq, vq = oracle.predict(xc, f, xq)
                fq = mq + vq.sqrt() * torch.randn(mq.shape[0], M2, dtype=torch.float64, generator=g).to(mq.device)
                ups = []
                for m in range(M2):
                    mu2, v2 = oracle.predict(torch.cat([xc, xq], 1), torch.cat([f, fq[:, m : m + 1]], 1), xs)
                    ups.append(oracle.logits(mu2, v2))
                up = torch.stack(ups, 1)
                oracle.ls, oracle.s2 = ls, s2
            for k, v_ in gap_stats(w, lp, up).items():
                stats.setdefault(k, []).append(v_.float().cpu())
            del up
        xq = xt[:, :1]
        dist = torch.cdist(xq, x[:, :n]).amin(-1)[:, 0].cpu() if n > 0 else torch.full((B,), float("nan"))
        rows.append(
            pd.DataFrame(
                dict(
                    model=name,
                    d=d,
                    n=n,
                    function=np.arange(B),
                    dist=dist.numpy(),
                    **{k: torch.cat(v_).numpy() for k, v_ in stats.items()},
                )
            )
        )
    return rows


# --- (2) predictive-resampling drift ----------------------------------------------------------------------------
@torch.no_grad()
def drift(s: Surrogate | None, oracle: Oracle | None, name, d, x, y, xt, nf, mask, ns, R, rs, C, g, w, f_raw=None):
    """x .. mask: the first B functions of the oracle's batch; f_raw: their raw values at x (oracle only)."""
    rows = []
    if s is None:
        assert oracle is not None
    orc: Oracle = oracle  # type: ignore[assignment]
    B = x.shape[0]
    rep = lambda t: t.repeat_interleave(C, 0)  # noqa: E731
    for n in ns:
        X, Y = rep(x[:, :n]), rep(y[:, :n])
        XT, NF = rep(xt), rep(nf)
        if s is not None:
            h = s.state(X, Y, NF)
            start = s.predict(x[:, :n], y[:, :n], xt, nf)
        else:
            assert f_raw is not None
            ls, s2 = orc.ls, orc.s2
            orc.ls, orc.s2 = ls[:B], s2[:B]
            F = f_raw[:, :n].double()
            start = orc.logits(*orc.predict(x[:, :n], F, xt))
            F = rep(F)
            orc.ls, orc.s2 = rep(ls[:B]), rep(s2[:B])
        f0 = cdf(start)
        for r in range(1, R + 1):
            xn = torch.rand(B * C, 1, x.shape[-1], generator=g).to(x.device) * rep(mask)[:, None, :]
            if s is not None:
                lq = s.predict(X, Y, xn, NF, h)
                yn = s.sample(lq[:, 0], 1, g)
                h = s.append(X, Y, h, xn, yn, NF)
                X, Y = torch.cat([X, xn], 1), torch.cat([Y, yn], 1)
            else:
                mq, vq = orc.predict(X, F, xn)
                fn = mq + vq.sqrt() * torch.randn(mq.shape, dtype=torch.float64, generator=g).to(mq.device)
                X, F = torch.cat([X, xn], 1), torch.cat([F, fn], 1)
            if r in rs:
                lg = s.predict(X, Y, XT, NF, h) if s is not None else orc.logits(*orc.predict(X, F, XT))
                favg = cdf(lg).reshape(B, C, *lg.shape[1:]).mean(1)
                rows.append(
                    pd.DataFrame(
                        dict(
                            model=name,
                            d=d,
                            n=n,
                            r=r,
                            function=np.arange(B),
                            cramer_avg=((favg - f0) ** 2 * w).sum(-1).mean(-1).cpu().numpy(),
                        )
                    )
                )
        if s is None:
            orc.ls, orc.s2 = ls, s2
    return rows


# --- (3) p(x* | D) by predictive resampling ---------------------------------------------------------------------
def grid_points(d, G, dev):
    k = round(G ** (1 / d))
    axes = [torch.linspace(0.05, 0.95, k, device=dev)] * d
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, d)


def counts(idx, G):
    return torch.zeros(idx.shape[0], G, device=idx.device).scatter_add_(1, idx, torch.ones_like(idx, dtype=torch.float))


@torch.no_grad()
def xstar(s: Surrogate | None, oracle: Oracle, name, d, x, y, nf, p: RFFGPPrior, ns, G, C, C_oracle, g):
    rows = []
    B = x.shape[0]
    grid = grid_points(d, G, x.device)
    G = grid.shape[0]
    Xg = grid[None].expand(B, -1, -1)
    true_idx = p.raw(Xg).argmin(1)
    rep = lambda t: t.repeat_interleave(C, 0)  # noqa: E731
    for n in ns:
        # oracle: exact joint posterior samples on the grid
        F = oracle.raw(x[:, :n]).double()
        Kxx = oracle.k(x[:, :n].double(), x[:, :n].double()) + oracle.nugget * oracle.s2[:, None, None] * torch.eye(
            n, dtype=torch.float64, device=x.device
        )
        L = torch.linalg.cholesky(Kxx)
        Kxg = oracle.k(x[:, :n].double(), Xg.double())
        A = torch.cholesky_solve(Kxg, L)
        mu = (A * F[..., None]).sum(1)
        cov = oracle.k(Xg.double(), Xg.double()) - Kxg.transpose(1, 2) @ A
        Lg = torch.linalg.cholesky(
            cov + 1e-6 * oracle.s2[:, None, None] * torch.eye(G, dtype=torch.float64, device=x.device)
        )
        z = torch.randn(B, G, C_oracle, dtype=torch.float64, generator=g).to(x.device)
        samp = mu[..., None] + Lg @ z
        p_or = counts(samp.argmin(1), G)
        p_or_a, p_or_b = counts(samp[..., ::2].argmin(1), G), counts(samp[..., 1::2].argmin(1), G)
        p_or, p_or_a, p_or_b = (c / c.sum(1, keepdim=True) for c in (p_or, p_or_a, p_or_b))
        tv_null = 0.5 * (p_or_a - p_or_b).abs().sum(1)
        variants = []
        if s is None:
            z2 = torch.randn(B, G, C, dtype=torch.float64, generator=g).to(x.device)  # independent of the reference
            variants.append(("gp_oracle", counts((mu[..., None] + Lg @ z2).argmin(1), G)))
        else:
            X, Y, NF = rep(x[:, :n]), rep(y[:, :n]), rep(nf)
            h = s.state(X, Y, NF)
            order = torch.stack([torch.randperm(G, generator=g) for _ in range(B * C)])
            order = order.to(x.device)
            vals = torch.zeros(B * C, G, device=x.device)
            for t in range(G):
                xn = torch.gather(rep(Xg), 1, order[:, t, None, None].expand(-1, 1, d))
                lq = s.predict(X, Y, xn, NF, h)
                yn = s.sample(lq[:, 0], 1, g)
                vals.scatter_(1, order[:, t : t + 1], yn)
                h = s.append(X, Y, h, xn, yn, NF)
                X, Y = torch.cat([X, xn], 1), torch.cat([Y, yn], 1)
            variants.append((name, counts(vals.reshape(B, C, G).argmin(-1), G)))
            # null: no updates (independent marginals at every grid point)
            lg = s.predict(x[:, :n], y[:, :n], Xg, nf)
            ind = s.sample(lg, C, g)  # [B, G, C]
            variants.append((name + "/indep", counts(ind.argmin(1), G)))
        for vname, cnt in variants:
            pm = (cnt + 0.5) / (cnt + 0.5).sum(1, keepdim=True)
            pe = cnt / cnt.sum(1, keepdim=True)
            rows.append(
                pd.DataFrame(
                    dict(
                        model=vname,
                        d=d,
                        n=n,
                        function=np.arange(B),
                        logp_true=torch.log(pm.gather(1, true_idx[:, None])[:, 0]).cpu().numpy(),
                        entropy=-(pe * torch.log(pe.clamp_min(1e-12))).sum(1).cpu().numpy(),
                        tv_oracle=(0.5 * (pe - p_or).abs().sum(1)).cpu().numpy(),
                        tv_null=tv_null.cpu().numpy(),
                    )
                )
            )
    return rows


# --- (4) certificate --------------------------------------------------------------------------------------------
@torch.no_grad()
def certificate(
    s: Surrogate, partner: Surrogate | None, oracle: Oracle, name, source, d, x, y, xt, yt, nf, ns, k_cert, g
):
    rows = []
    B = x.shape[0]
    for n in ns:
        lg = s.predict(x[:, :n], y[:, :n], xt, nf)
        nll = s.m.bar_dist(lg.float(), yt).mean(-1)
        f = oracle.raw(x[:, :n])
        mu, v = oracle.predict(x[:, :n], f, xt)
        nll_or = s.m.bar_dist(oracle.logits(mu, v), yt).mean(-1)  # the oracle on the same bars (equal resolution)
        nan = torch.full((B,), float("nan"), device=x.device)
        residual, loops, init_kl = nan, nan, nan
        if s.fixed:
            m = s.m
            e = m.inject(x[:, :n], y[:, :n], nf)
            h, res = m.solve(e, m.init_state(e), s.k_eval)
            residual = res
            hk, done = m.init_state(e), torch.zeros(B, dtype=torch.bool, device=x.device)
            loops = torch.full((B,), float(k_cert), device=x.device)
            for k in range(1, k_cert + 1):
                hk, r = m.step(hk, e)
                newly = (~done) & (r < 1e-3)
                loops = torch.where(newly, torch.full_like(loops, k), loops)
                done = done | newly
            hr, _ = m.solve(e, m.init_state(e, "random", generator=g), s.k_eval)
            init_kl = bar_kl(m.decode(m.memory(h), xt, nf), m.decode(m.memory(hr), xt, nf)).mean(-1)
        seed_js = nan
        if partner is not None:
            lq = partner.predict(x[:, :n], y[:, :n], xt, nf)
            pa, pb = torch.softmax(lg.float(), -1), torch.softmax(lq.float(), -1)
            mm = torch.log((0.5 * (pa + pb)).clamp_min(1e-30))
            seed_js = 0.5 * (bar_kl(lg, mm) + bar_kl(lq, mm)).mean(-1)
        rows.append(
            pd.DataFrame(
                dict(
                    model=name,
                    source=source,
                    d=d,
                    n=n,
                    function=np.arange(B),
                    nll=nll.cpu().numpy(),
                    nll_oracle=nll_or.float().cpu().numpy(),
                    residual=residual.float().cpu().numpy(),
                    loops=loops.float().cpu().numpy(),
                    init_kl=init_kl.float().cpu().numpy(),
                    seed_js=seed_js.float().cpu().numpy(),
                )
            )
        )
    return rows


def eval_coherence(cfg: DictConfig, run: Run) -> float:
    t = cfg.task
    dev = device_of(t.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    prior_cfg = to_dict(cfg.prior)
    runs_root = Path(cfg.paths.runs)
    if not t.checkpoints:
        raise ValueError("eval_coherence needs task.checkpoints='{name: path relative to the runs root, ...}'")
    surr, records = {}, []
    for name, rel in t.checkpoints.items():
        m, ck = load_model(runs_root / rel, dev)
        surr[name] = Surrogate(name, m, t.fold_k, t.k_eval)
        records.append(
            dict(
                model=name,
                path=str(rel),
                step=ck.get("step"),
                sweep_id=ck.get("sweep_id"),
                git_commit=ck.get("git_commit"),
            )
        )
    run.log_table("checkpoints", pd.DataFrame(records))
    borders = next(iter(surr.values())).m.bar_dist.borders
    w = next(iter(surr.values())).m.bar_dist.bucket_widths
    tabs: dict[str, list] = {}
    for source in t.sources:
        pc = dict(prior_cfg)
        if source == "short_ls":
            pc["lengthscale_range"] = list(t.short_ls_range)
        for d in t.dims:
            p = build_prior(
                batch_size=t.n_functions, x_dim=d, seed=t.data_seed + d, device=dev, variable_dim_min=None, **pc
            )
            assert isinstance(p, RFFGPPrior)
            x, y, xt, yt = p.sample_episode(t.n_max, t.n_test)
            nf, mask = p.active_dim, p.active_dim_mask
            oracle = Oracle(p, borders, t.gp_oracle_nugget)
            g = torch.Generator().manual_seed(cfg.seed + 31 * d)  # cpu: draws are moved
            if source == "in_prior":
                for name, s in [(None, None), *surr.items()]:
                    key = name or "gp_oracle"
                    tabs.setdefault(f"gap__{key}", []).extend(
                        gap(
                            s, oracle if s is None else None, key, d, x, y, xt, nf, list(t.gap.ns), 2 * t.gap.half, g, w
                        )
                    )
                    nd = t.drift.n_functions
                    tabs.setdefault(f"drift__{key}", []).extend(
                        drift(
                            s,
                            oracle if s is None else None,
                            key,
                            d,
                            x[:nd],
                            y[:nd],
                            xt[:nd, : t.drift.n_test],
                            nf[:nd],
                            mask[:nd],
                            list(t.drift.ns),
                            t.drift.R,
                            set(t.drift.rs),
                            t.drift.C,
                            g,
                            w,
                            oracle.raw(x)[:nd],
                        )
                    )
                    if d in t.xstar.dims:
                        nx = t.xstar.n_functions
                        sub = build_prior(
                            batch_size=nx, x_dim=d, seed=t.data_seed + d, device=dev, variable_dim_min=None, **pc
                        )
                        assert isinstance(sub, RFFGPPrior)
                        xs_, ys_, _, _ = sub.sample_episode(t.n_max, 1)
                        osub = Oracle(sub, borders, t.gp_oracle_nugget)
                        tabs.setdefault(f"xstar__{key}", []).extend(
                            xstar(
                                s,
                                osub,
                                key,
                                d,
                                xs_,
                                ys_,
                                sub.active_dim,
                                sub,
                                list(t.xstar.ns),
                                t.xstar.G,
                                t.xstar.C,
                                t.xstar.C_oracle,
                                g,
                            )
                        )
                    print(f"{key}: d={d} in_prior done", flush=True)
            for name, s in surr.items():
                partner = surr.get(t.seed_partner.get(name, "")) if t.get("seed_partner") else None
                tabs.setdefault("certificate", []).extend(
                    certificate(
                        s, partner, oracle, name, source, d, x, y, xt, yt, nf, list(t.cert.ns), t.cert.k_cert, g
                    )
                )
            print(f"{source} d={d}: certificate done", flush=True)
    summary = {}
    for kind, rows in tabs.items():
        df = pd.concat(rows, ignore_index=True)
        run.log_table(kind, df)
        if kind.startswith("gap__"):
            summary[f"{kind}/cramer_n5"] = float(df[df.n == 5].cramer.mean())
    run.log_summary(**summary)
    print(pd.Series(summary).to_string(), flush=True)
    return float("nan")

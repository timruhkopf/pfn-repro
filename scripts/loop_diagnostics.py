"""Scratch loop diagnostics (#9): query NLL vs loops next to residuals; warm fold-in split by how far each query's
predictive must move; query rollout. Held-out sets of eval_contract (data seed 666000). Queries at K_q = 8."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pfn_repro.experimental.foldin import bar_kl
from pfn_repro.tasks.eval_foldin import held_out, load_model

torch.backends.cuda.matmul.allow_tf32 = False
dev, KQ = "cuda", 8
PRIOR = dict(name="rff_gp", n_rff=1024, lengthscale_range=[0.01, 5.0], outputscale_range=[1.0, 2.0], y_scale="cdf")
CK = {"final": "133612", "multik": "133614", "multik_resbias": "133617"}
sets, _ = held_out(PRIOR, [1, 2, 3, 4], 64, 100, 100, 666000, dev)


def tokres(s_prev_h, s):  # per-token relative change of f(h) vs h is not stored: use the damped step's own change
    d = (s.h - s_prev_h).norm(dim=-1) / s.h.norm(dim=-1).clamp_min(1e-8)  # [B, n] = alpha * per-token residual
    return d


@torch.no_grad()
def run(m, name):
    cold, roll, warm = [], [], []
    for d, ((x, y, xt, yt), nf) in sets.items():
        eq = m.inject_query(xt, nf)

        for n in (20, 50):
            e = m.inject(x[:, :n], y[:, :n], nf)
            s = m.init_state(e)
            for k in range(1, 33):
                hp = s.h
                s = m.step(s, e)
                lg, _, qr = m.query_solve(s, eq, KQ)
                cold.append(
                    dict(
                        model=name,
                        d=d,
                        n=n,
                        k=k,
                        res=s.residual.mean().item(),
                        res_tokmax=(2 * tokres(hp, s)).max(1).values.mean().item(),
                        nll=m.bar_dist(lg.float(), yt).mean().item(),
                        q_res=qr.mean().item(),
                    )
                )
            sc, _ = m.solve(e, s, 64)
            hq = torch.zeros_like(eq)
            for kq in range(1, 33):
                hq, r = m.query_step(hq, eq, sc.cache)
                roll.append(
                    dict(
                        model=name,
                        d=d,
                        n=n,
                        kq=kq,
                        nll=m.bar_dist(m.out_head(m.out_ln(hq)).float(), yt).mean().item(),
                        q_res=r.mean().item(),
                    )
                )
        for n_old in (9, 49):
            e_old = m.inject(x[:, :n_old], y[:, :n_old], nf)
            s_old, _ = m.solve(e_old, m.init_state(e_old), 96)
            old = m.query_solve(s_old, eq, KQ)[0].float()
            x_new = x[:, n_old : n_old + 1]
            lg_new = m.query_solve(s_old, m.inject_query(x_new, nf), KQ)[0].float()
            for variant, y_new in {
                "natural": y[:, n_old : n_old + 1],
                "q0.5": m.bar_dist.icdf(lg_new, 0.5).reshape(-1, 1),
                "q0.999": m.bar_dist.icdf(lg_new, 0.999).reshape(-1, 1),
            }.items():
                e = m.inject(torch.cat([x[:, :n_old], x_new], 1), torch.cat([y[:, :n_old], y_new.to(y.dtype)], 1), nf)
                st, _ = m.solve(e, m.init_state(e), 96)
                tgt = m.query_solve(st, eq, KQ)[0].float()
                shift = bar_kl(tgt, old)  # [B, T] how far each query's predictive must move
                nll_t = m.bar_dist(tgt, yt)
                s = m.append(s_old, 1)
                for k in range(1, 33):
                    hp = s.h if k > 1 else torch.cat([s_old.h, torch.zeros_like(s_old.h[:, :1])], 1)
                    s = m.step(s, e)
                    tr = 2 * tokres(hp, s)
                    lg = m.query_solve(s, eq, KQ)[0].float()
                    warm.append(
                        pd.DataFrame(
                            dict(
                                model=name,
                                d=d,
                                n_old=n_old,
                                variant=variant,
                                k=k,
                                function=np.repeat(np.arange(64), 100),
                                shift=shift.flatten().cpu().numpy(),
                                kl=bar_kl(tgt, lg).flatten().cpu().numpy(),
                                moved=bar_kl(lg, old).flatten().cpu().numpy(),
                                dnll=(m.bar_dist(lg, yt) - nll_t).flatten().cpu().numpy(),
                                res=np.repeat(s.residual.cpu().numpy(), 100),
                                res_tokmax=np.repeat(tr.max(1).values.cpu().numpy(), 100),
                                res_new=np.repeat(tr[:, -1].cpu().numpy(), 100),
                            )
                        )
                    )
    return pd.DataFrame(cold), pd.DataFrame(roll), pd.concat(warm)


C, R, W = [], [], []
for name, sid in CK.items():
    m, _ = load_model(Path(f"runs/contract/pilot_20261209-{sid}/0/checkpoint.pt"), dev)
    c, r, w = run(m, name)
    C.append(c)
    R.append(r)
    W.append(w)
    print(name, "done", flush=True)
pd.concat(C).to_parquet("/tmp/ld_cold.parquet")
pd.concat(R).to_parquet("/tmp/ld_roll.parquet")
pd.concat(W).to_parquet("/tmp/ld_warm.parquet")

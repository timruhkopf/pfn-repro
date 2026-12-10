"""Scratch probe (#9): is a context token's own location and local posterior predictive linearly/MLP-decodable?"""

import numpy as np
import torch
import torch.nn as nn

from pfn_repro.experimental.contract import LoopedPFN
from pfn_repro.experimental.foldin import _features, bar_kl
from pfn_repro.priors import build_prior
from pfn_repro.tasks.eval_foldin import load_model

torch.backends.cuda.matmul.allow_tf32 = False
dev = "cuda"
PRIOR = dict(name="rff_gp", n_rff=1024, lengthscale_range=[0.01, 5.0], outputscale_range=[1.0, 2.0], y_scale="cdf")
CK = {
    "pfn": "runs/foldin/pilot_20261207-194224/0/checkpoint.pt",
    "multik": "runs/contract/pilot_20261209-133614/0/checkpoint.pt",
}


def episodes(seed, n_batches, ns=(10, 50)):
    out = []
    for d in (1, 2, 3, 4):
        p = build_prior(batch_size=64, x_dim=d, seed=seed + d, device=dev, variable_dim_min=None, **PRIOR)
        for b in range(n_batches):
            n = ns[b % len(ns)]
            x, y, _, _ = p.sample_episode(n, 1)
            out.append((x, y, p.active_dim, d))
    return out


@torch.no_grad()
def feats(m, x, y, nf):
    """-> {stage: [B, n, D]}, own predictive logits at x_i [B, n, bins], features fed to the model [B, n, 4]."""
    if isinstance(m, LoopedPFN):
        e = m.inject(x, y, nf)
        s, mid = m.solve(e, m.init_state(e), 32, readout_at={4})
        tgt = m.readout(s, x, nf, K_q=8).float()
        st = {"input": e, "k4": mid[4].h, "final": s.h}
    else:
        logits, hid = m(x, y, x, n_features=nf, return_hidden=True)
        n = x.shape[1]
        st = {"input": hid[0][:, :n], "l3": hid[3][:, :n], "final": hid[-1][:, :n]}
        tgt = logits.float()
    return st, tgt, _features(x, m.max_x_dim, nf)


def collect(m, eps):
    S, T, X, A = {}, [], [], []
    for x, y, nf, d in eps:
        st, tgt, xf = feats(m, x, y, nf)
        for k, v in st.items():
            S.setdefault(k, []).append(v.reshape(-1, v.shape[-1]).float())
        T.append(tgt.reshape(-1, tgt.shape[-1]))
        X.append(xf.reshape(-1, xf.shape[-1]).float())
        A.append(torch.full((xf.shape[0] * xf.shape[1],), d, device=dev))
    return {k: torch.cat(v) for k, v in S.items()}, torch.cat(T), torch.cat(X), torch.cat(A)


def mlp(i, o):
    return nn.Sequential(nn.Linear(i, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, o)).to(dev)


def fit(Z, Y, Zt, kind, steps=3000):
    torch.manual_seed(0)
    mu, sd = Z.mean(0), Z.std(0) + 1e-6
    net = mlp(Z.shape[1], Y.shape[1])
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = torch.randint(0, len(Z), (1024,), device=dev)
        out = net((Z[i] - mu) / sd)
        loss = ((out - Y[i]) ** 2).mean() if kind == "x" else bar_kl(Y[i], out).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        return net((Zt - mu) / sd)


res = []
tr_eps, te_eps = episodes(777000, 12), episodes(888000, 3)
for name, path in CK.items():
    m, _ = load_model(__import__("pathlib").Path(path), dev)
    S, T, X, A = collect(m, tr_eps)
    St, Tt, Xt, At = collect(m, te_eps)
    uni = torch.zeros_like(Tt)
    kl_uni = bar_kl(Tt, uni).mean().item()
    for stage in S:
        px = fit(S[stage], X, St[stage], "x")
        r2 = []
        for d in (1, 2, 3, 4):
            sel = At == d
            yt, yp = Xt[sel][:, :d], px[sel][:, :d]
            r2.append((1 - ((yt - yp) ** 2).sum(0) / ((yt - yt.mean(0)) ** 2).sum(0)).mean().item())
        pb = fit(S[stage], T, St[stage], "bar")
        kl = bar_kl(Tt, pb).mean().item()
        res.append((name, stage, np.round(r2, 3).tolist(), round(kl, 4), round(kl_uni, 3), round(1 - kl / kl_uni, 3)))
        print(res[-1], flush=True)
print("\nmodel, stage, R2(x) by d=1..4, KL(own predictive || probe), KL(own || uniform), fraction explained")
for r in res:
    print(r)

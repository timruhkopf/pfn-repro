"""Where is the noise-profile signal lost? Per hetero function (eval's calibration seeds), Spearman of
the true s(x_test) against:
  oracle   kernel smoother of log|y - f| (knows f)
  plugin   kernel smoother of log|y - mu_latent(x_i)| (model's own latent mean at the context points)
  rob      the eval's robust scale sqrt(IQR_noisy^2 - IQR_latent^2)/1.349 at x_test
  iqr_n    noisy-head IQR alone at x_test
  near     rob, restricted to test points within 0.1 of a context point
  head     the noise head's median (models with a noise head only)
Usage: uv run --extra cpu python scripts/diagnostics/hetero_tracking.py <checkpoint.pt> [<out.parquet>]
(the parquet holds one row per function and n, for notebooks that cannot load checkpoints)
Log 2026-11-10_eval-noisy-pfn §5; motivates the noise head (noisy_pfn_aux).
"""

import sys

import numpy as np
import pandas as pd
import torch

from pfn_repro.checkpoints import load_pfn_file
from pfn_repro.priors.noisy_bnn import ASSETS, FAMILIES
from pfn_repro.tasks.eval_noisy_pfn import _prior, bar_moments, noise_head_median, robust_noise_scale

torch.set_num_threads(8)
model, ckpt = load_pfn_file(sys.argv[1], "cpu")
prior_cfg = dict(ckpt["prior"])
ecdf = torch.load(ASSETS / ckpt["ecdf_file"], map_location="cpu")
seed, chunk, n_fn, n_test, sizes, bw = 333_000, 64, 256, 200, [10, 20, 50, 100], 0.3


def smooth(xq, xc, r, mask):
    d2 = (((xq[:, :, None, :] - xc[:, None, :, :]) * mask[:, None, None, :]) ** 2).sum(-1)
    w = torch.exp(-0.5 * d2 / bw**2) + 1e-12
    return (w * r[:, None, :]).sum(-1) / w.sum(-1), d2.min(-1).values.sqrt()


def sp(a, b):
    return pd.Series(a).corr(pd.Series(b), method="spearman")


rows = []
with torch.no_grad():
    for c in range(n_fn // chunk):
        prior = _prior(prior_cfg, chunk, seed + 1000 * 2 + c, "cpu", ecdf)
        prior.reset(regime="hetero")
        e = prior.sample_noisy_episode(max(sizes), n_test)
        s_true = prior.noise_scale(e.x_test, e.f_test).numpy()
        ok = (prior.family != FAMILIES.index("contaminated")).numpy()
        mask = prior.active_dim_mask.float()
        for n in sizes:
            xtr, ytr = e.x_train[:, :n], e.y_train[:, :n]
            xq = torch.cat([e.x_test, xtr], 1)
            lat, noi = model.forward_both(xtr, ytr, xq, prior.active_dim)
            lat, noi = lat.float(), noi.float()
            mu_l = bar_moments(model.bar_dist, lat)[0]
            m = n_test
            rob = robust_noise_scale(model.bar_dist, lat[:, :m], model.noisy_bar_dist, noi[:, :m]).numpy()
            iqr_n = (model.noisy_bar_dist.icdf(noi[:, :m], 0.75) - model.noisy_bar_dist.icdf(noi[:, :m], 0.25)).numpy()
            orc, dist = smooth(e.x_test, xtr, (ytr - e.f_train[:, :n]).abs().clamp(min=1e-8).log(), mask)
            plug, _ = smooth(e.x_test, xtr, (ytr - mu_l[:, m:]).abs().clamp(min=1e-8).log(), mask)
            dist = dist.numpy()
            head = noise_head_median(model, xtr, ytr, e.x_test, prior.active_dim)
            for b in np.flatnonzero(ok):
                near = dist[b] < 0.1
                rows.append(
                    {
                        "n": n,
                        "amp": float(prior.hetero_amp[b]),
                        "oracle": sp(orc[b].numpy(), s_true[b]),
                        "plugin": sp(plug[b].numpy(), s_true[b]),
                        "rob": sp(rob[b], s_true[b]),
                        "iqr_n": sp(iqr_n[b], s_true[b]),
                        "rob_near": sp(rob[b][near], s_true[b][near]) if near.sum() > 10 else np.nan,
                        "head": sp(head[b], s_true[b]) if head is not None else np.nan,
                        "fn": 2 * 10_000 + c * chunk + int(b),
                    }
                )
D = pd.DataFrame(rows)
D["strong"] = D.amp > D.amp.median()
cols = ["oracle", "plugin", "rob", "iqr_n", "rob_near", "head"]
if len(sys.argv) > 2:
    D.assign(checkpoint=sys.argv[1]).to_parquet(sys.argv[2])
print(D.groupby("n")[cols].mean().round(3))
print(D.groupby(["strong", "n"])[cols].mean().round(3))

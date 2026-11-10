"""Is the hetero-vs-homo gap between the model's probe and the oracle_f ceiling a model problem or a feature problem?

The eval's `oracle_f` probe uses residual statistics of r = y - f (it knows f): R^2 of log|r| ~ 1 + x + x^2 + f,
corr(log|r|, f), kurtosis, log median |r|. The model probe uses generic summaries of the two heads
(noise_cv, robust_noise_cv, ...). This script adds two feature sets on the *same* probe episodes:
  plugin_f      the oracle_f statistics with the model's latent mean mu(x_i) in place of f (no privileged
                information: what a selector could compute from the model)
  plugin_loo_f  the same with the leave-one-out latent mean mu_{-i}(x_i) (context without point i): the
                in-sample mean is pulled toward y_i and absorbs part of the noise, LOO does not (n in LOO_N)
  model+plugin  the model's features and plugin_f together
and fits the eval's own probe (`identifiability`: class-balanced logistic regression, even functions train,
odd ones test) on each. Reading:
  plugin_f ~ oracle_f   the information is in the latent head; the noisy head's summaries lose it
  plugin_f ~ model      localising f is the bottleneck
Usage: uv run --extra cpu python scripts/diagnostics/hetero_probe_plugin.py <checkpoint.pt> <eval snapshot>
       [<out.parquet>]
The eval snapshot must be the eval of this checkpoint (its probe_features table supplies the model and
oracle features; alignment is checked on oracle_corr_f).
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from pfn_repro.checkpoints import load_pfn_file
from pfn_repro.priors.noisy_bnn import ASSETS

# the module, not the task function that pfn_repro.tasks re-exports under the same name
ev = importlib.import_module("pfn_repro.tasks.eval_noisy_pfn")
torch.set_num_threads(8)
ckpt_path, snap = sys.argv[1], Path(sys.argv[2])
out = sys.argv[3] if len(sys.argv) > 3 else None
model, ckpt = load_pfn_file(ckpt_path, "cpu")
prior_cfg = dict(ckpt["prior"])
ecdf = torch.load(ASSETS / ckpt["ecdf_file"], map_location="cpu")
t = OmegaConf.load(Path(ev.__file__).parents[1] / "configs/task/eval_noisy_pfn.yaml")
p, seed = t.probes, int(t.data_seed)
PLUG = [f"plugin_{c.removeprefix('oracle_')}" for c in ev.ORACLE_F]
LOO = [f"plugin_loo_{c.removeprefix('oracle_')}" for c in ev.ORACLE_F]
LOO_N = (12, 24, 48)

feats = pd.read_parquet(snap / "tables/probe_features.parquet")
rows = []
with torch.no_grad():
    for c in range(p.n_functions // p.chunk):
        prior = ev._prior(prior_cfg, p.chunk, seed + 90_000 + c, "cpu", ecdf)  # as in probe_features
        prior.reset()
        e = prior.sample_noisy_episode(max(p.context_sizes), 1)
        for n in p.context_sizes:
            x_tr, y_tr = e.x_train[:, :n], e.y_train[:, :n]
            lat, _ = model.forward_both(x_tr, y_tr, x_tr, prior.active_dim)
            mu = ev.bar_moments(model.bar_dist, lat.float())[0]
            plug = ev.oracle_features(prior, x_tr, y_tr, mu)
            check = ev.oracle_features(prior, x_tr, y_tr, e.f_train[:, :n])["oracle_corr_f"]
            frame = pd.DataFrame({"fn": np.arange(p.chunk) + c * p.chunk, "n": n, "check_corr_f": check.numpy()})
            for k, name in zip(ev.ORACLE_F, PLUG, strict=True):
                frame[name] = plug[k].numpy()
            if n in LOO_N:
                mu_loo = torch.empty_like(mu)
                for i in range(n):
                    keep = [j for j in range(n) if j != i]
                    lat_i, _ = model.forward_both(x_tr[:, keep], y_tr[:, keep], x_tr[:, i : i + 1], prior.active_dim)
                    mu_loo[:, i] = ev.bar_moments(model.bar_dist, lat_i.float())[0][:, 0]
                loo = ev.oracle_features(prior, x_tr, y_tr, mu_loo)
                for k, name in zip(ev.ORACLE_F, LOO, strict=True):
                    frame[name] = loo[k].numpy()
            rows.append(frame)
P = pd.concat(rows, ignore_index=True)
F = feats.merge(P, on=["fn", "n"], how="inner")
assert len(F) == len(feats) == len(P), (len(F), len(feats), len(P))
err = float(np.nanmax(np.abs(F.check_corr_f - F.oracle_corr_f)))
print(f"alignment with the eval's episodes: max |corr_f diff| = {err:.2e}")
assert err < 1e-4, "episodes do not match the eval snapshot"


def probe(feature_cols, label, frame=None):
    """The eval's probe on a different feature set: identifiability() reads its oracle set from ev.ORACLE_F."""
    saved = ev.ORACLE_F
    ev.ORACLE_F = feature_cols
    try:
        r = ev.identifiability((F if frame is None else frame).drop(columns=["oracle_corr_h"]), seed)
    finally:
        ev.ORACLE_F = saved
    r = r[r.features == "oracle_f"].copy()
    r["features"] = label
    return r


model_cols = ev.FEATURES + [c for c in ev.HEAD_FEATURES if c in F]
ref = ev.identifiability(F, seed)
res = pd.concat(
    [
        ref[ref.features.isin(["model", "oracle_f"])],
        probe(PLUG, "plugin_f"),
        probe(model_cols + PLUG, "model+plugin"),
        probe(LOO, "plugin_loo_f", F[F.n.isin(LOO_N)]),
        probe(model_cols + LOO, "model+plugin_loo", F[F.n.isin(LOO_N)]),
    ],
    ignore_index=True,
)
res = res[res.target.isin(["hetero_vs_homo", "regime", "noisy_vs_free"]) & (res.metric != "auc")]
res["checkpoint"] = ckpt_path
print(res.pivot_table(index=["target", "n"], columns="features", values="value").round(3).to_string())
if out:
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    res.to_parquet(out)

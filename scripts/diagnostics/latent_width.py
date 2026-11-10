"""Latent central-50% interval width against the actual error, per width quartile (H1 follow-up, notebook 08).

On the eval's calibration episodes (same seeds; regimes free and homo, 128 functions each, 200 test points),
per context size n in {20, 50, 100}: the latent head's interval [q25, q75], its width, |f - q50| and whether
f is inside. Written aggregated per (regime, n, d_eff, width quartile within regime and n), so notebooks can
read it without the checkpoint. For a calibrated head, coverage is 0.5 in every width quartile and the median
|err| is about half the median width.
Usage: uv run --extra cpu python scripts/diagnostics/latent_width.py <checkpoint.pt> <label> <out.parquet>
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pfn_repro.checkpoints import load_pfn_file
from pfn_repro.priors.noisy_bnn import ASSETS

# the module, not the task function that pfn_repro.tasks re-exports under the same name
ev = importlib.import_module("pfn_repro.tasks.eval_noisy_pfn")
torch.set_num_threads(6)
ckpt_path, label, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
model, ckpt = load_pfn_file(ckpt_path, "cpu")
ecdf = torch.load(ASSETS / ckpt["ecdf_file"], map_location="cpu")
seed, chunk, n_test = 333_000, 64, 200  # eval_noisy_pfn: data_seed, chunk, n_test

rows = []
with torch.no_grad():
    for r_i, regime in enumerate(ev.REGIMES):
        if regime == "hetero":
            continue
        for c in range(2):
            prior = ev._prior(dict(ckpt["prior"]), chunk, seed + 1000 * r_i + c, "cpu", ecdf)  # as in calibration
            prior.reset(regime=regime)
            e = prior.sample_noisy_episode(100, n_test)
            for n in (20, 50, 100):
                lat, _ = model.forward_both(e.x_train[:, :n], e.y_train[:, :n], e.x_test, prior.active_dim)
                q25, q50, q75 = (model.bar_dist.icdf(lat.float(), q) for q in (0.25, 0.5, 0.75))
                rows.append(
                    pd.DataFrame(
                        {
                            "regime": regime,
                            "n": n,
                            "d_eff": prior.d_eff[:, None].expand(-1, n_test).flatten().numpy(),
                            "width": (q75 - q25).flatten().numpy(),
                            "err": (e.f_test - q50).abs().flatten().numpy(),
                            "inside": ((e.f_test >= q25) & (e.f_test <= q75)).flatten().numpy(),
                        }
                    )
                )
D = pd.concat(rows, ignore_index=True)
D["width_quartile"] = D.groupby(["regime", "n"]).width.transform(lambda v: pd.qcut(v, 4, labels=False))
agg = (
    D.groupby(["regime", "n", "d_eff", "width_quartile"])
    .agg(
        cov50=("inside", "mean"), width_median=("width", "median"), err_median=("err", "median"), count=("err", "size")
    )
    .reset_index()
)
agg["model"], agg["checkpoint"], agg["n_bins"] = label, ckpt_path, int(model.bar_dist.borders.numel() - 1)
out.parent.mkdir(parents=True, exist_ok=True)
agg.to_parquet(out)
g = D.groupby(["regime", "n"])
print(
    pd.DataFrame(
        {"cov50": g.inside.mean(), "width x2000": g.width.median() * 2000, "|err| x2000": g.err.median() * 2000}
    ).round(3)
)
print(np.round(D[D.n == 100].pivot_table(index="regime", columns="width_quartile", values="inside"), 3))

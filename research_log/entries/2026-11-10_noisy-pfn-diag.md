---
experiment: noisy_pfn_diag
sweeps: [pilot_20261110-155201]
---
# Noisy PFN diagnostics: latent bin resolution x heteroscedastic strength (d = 2)

## Question

See the description at the top of `notebooks/08_2026-11-10_noisy_pfn_diag.ipynb`; not retyped here.

## §1 Runs (2026-11-10)

- Sweep `pilot_20261110-155201` on ulysses (4 members, 40k steps each, ~82 min per member while sharing the
  GPU with the d = 8 pilot and the aux sweep). All DONE by about 22:00.
- Evals (`eval_noisy_pfn`, local CPU):
  - member 0: `pilot_20261110-171800`;
  - member 1: `pilot_20261110-203017`;
  - member 2: `pilot_20261110-210451`;
  - member 3: `pilot_20261110-220427`. A first launch at 22:03 was refused by the provenance guard (an
    editor temp file was uncommitted) and relaunched after the commit.
- Diagnostics (scripts in `scripts/diagnostics/`, outputs in `results/diagnostics/`):
  - `latent_width.py` on members 0 and 2;
  - `hetero_probe_plugin.py` (plug-in and leave-one-out ceilings) on members 0 and 1;
  - `hetero_tracking.py` on member 1.

## §2 Results (notebook 08, read 23:10)

- **Control: passes.** cov50 differs by ≤ 0.014. The single probe flag (hetero vs homo, 0.043) is split
  noise: over 12 random splits the means are 0.496 vs 0.491, with SD 0.013–0.017.
- **H1: NO-GO.** 2000 bins: cov50 at n = 100 is 0.70 / 0.61 / 0.61, same as 500 bins.
  - The absolute widths are identical quartile by quartile, so the bins never limited the posterior.
  - The point error is 3–4× smaller than the half-width in the narrowest quartile: underconfidence in the
    high-information corner (noise-free, large n, d_eff = 1).
  - The validation NLL there still falls 0.13–0.16 nats in the last 25% of training (noisy regimes:
    0.05–0.06).
  - Correction logged in notebook 07: its bin-resolution diagnosis was confounded.
- **H2: INCONCLUSIVE** (0.567 and 0.582 at n = 48; GO needs ≥ 0.6 and ≥ oracle_f − 0.05). The registered
  reference is unattainable without f:
  - context-only ceilings (latent-mean residuals): 0.584 in-sample and 0.588 leave-one-out;
  - model + leave-one-out plug-in: 0.618;
  - oracle_f: 0.742.

  The model is within 0.02 of the context-only detector. Per-x tracking under the strong amplitude: the robust
  scale gets Spearman 0.34 vs 0.51 for the plug-in smoother at n = 50. Some per-x information is lost in
  the readout, which is notebook 09's question.

## §3 Next

- `noisy_pfn_long` (notebook 10, pre-registered 22:00, launched 22:03 on ulysses):
  - the control at 120k steps (`pilot_20261110-220327`);
  - fp32 at 40k steps (`pilot_20261110-220334`).
- Decisions for Tim, listed in notebook 08's reading:
  - bins stay at 500;
  - the hetero gate is measured against the context-only ceiling;
  - the amplitude is a modelling choice.

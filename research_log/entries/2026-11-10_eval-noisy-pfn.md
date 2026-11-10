---
experiment: eval_noisy_pfn
sweeps: []
---
# Stage-0 checks of the noisy two-headed PFN: calibration, total variance, martingale, identifiability

## Question

See the description at the top of `notebooks/07_2026-11-10_eval_noisy_pfn.ipynb`; not retyped here.

## §1 Sanity (2026-11-10)

- `sanity_20261110-120518` (laptop CPU, commit 3206226; snapshot `results/eval_noisy_pfn/sanity_20261110-120518`)
  on the toy sanity checkpoint (`noisy_pfn` sanity_20261110-115538), reduced sizes (128 functions per regime,
  64 for the martingale test, 1024 for the probes). All tables written; notebook 07's cells execute against it.
- Found and fixed before any pilot evaluation: Var_noisy - Var_latent overestimates the noise variance by
  a factor ~e^5 at every n (median log ratio 4.3-5.5 over regimes and families, `total_variance` table):
  the variance is tail-dominated, and the noisy head must keep tail mass for outliers and heavy tails it
  cannot rule out. Added a robust estimate sqrt(IQR_noisy^2 - IQR_latent^2) / 1.349 against the true robust
  scale; on the same toy checkpoint its median log ratio is -0.17 to +0.10 for Gaussian noise (n = 5, 50).
  Two robust probe features were added. A superseded first sanity eval (120245, commit 8082d7b) was not kept.
- The martingale table's `z_mean` treats the 64 probe points as independent, which overstates z; read
  `bias_abs` against `mc_se` instead.

## §2 Pilot, d = 2 (2026-11-10)

- `pilot_20261110-142918` (laptop CPU, commit 2d4ebc3; snapshot `results/eval_noisy_pfn/pilot_20261110-142918`)
  on `noisy_pfn` pilot_20261110-115759 member 0 (d = 2, 40k steps, ulysses). Full registered sizes. 9 min.
- **Registered verdict: INCONCLUSIVE.**
  - Calibration passes: cov90 of both heads is in [0.85, 0.95] at n ∈ {5, 20, 50}, and the latent head beats
    the noisy-head control in the noisy regimes. The gain grows to 0.24 nats at n = 100.
  - All three identifiability gates fail at n = 12: regime balanced accuracy 0.37 (gate 0.70), noisy_vs_free
    0.53 (gate 0.85), log10_snr R² 0.37 (gate 0.5).
- **Measurement bug found:** the registered logistic probe is unweighted with an argmax decision. Under the
  4 : 1 noisy : free imbalance it predicts the majority class (n = 2: accuracy 0.79, balanced accuracy 0.50).
  Post-hoc and exploratory (notebook 07, last section), with class weights on the same features and split:
  - noisy_vs_free reaches 0.73 at n = 12 and 0.84 at n = 48;
  - AUC of the robust noise feature by SNR at n = 12 is 0.86 (SNR < 5), 0.71 (5–20), 0.57 (> 20);
  - hetero_vs_homo is at chance at every n (0.47–0.52); the regime gate fails on this;
  - the robust noise estimate is unbiased from n ≈ 50 on and about 1.6× too high at n = 5–10.
  The latent head is too wide at large n (cov50 0.70 free, 0.60 noisy at n = 100): a model error, probably
  undertraining at large n.
- **Amendment, registered before d = 4 and d = 8 are evaluated:** `fit_logistic` uses class weights
  n / (K n_c) by default (commit below, with a test). The gate thresholds are **unchanged**. Moving to
  SNR-stratified gates or an oracle-ceiling hetero gate is left to Tim (notebook 07, recommended steps).
- Next steps:
  - an information ceiling for hetero vs homo (the probe on oracle residuals y − f);
  - re-evaluate the d = 2 checkpoint with the fixed probe as a separate, labelled run;
  - check large-n calibration.

## §3 Pilot re-eval, d = 2, and two root causes (2026-11-10)

- `pilot_20261110-153500` (laptop CPU, commit 49c0ab7; snapshot `results/eval_noisy_pfn/pilot_20261110-153500`).
  It re-evaluates the same d = 2 checkpoint with the amended class-balanced probe, the oracle information
  ceilings (`oracle_f`: knows f; `oracle_fh`: also knows the hetero shape h) and slices along a relevant
  input. Data seeds are as in §2, so calibration, total variance and martingale are identical to §2.
  Verdict under the registered thresholds: still INCONCLUSIVE.
- **Ceilings at n = 12 / 48** (balanced accuracy; oracle_fh is an AUC):

  | target | model | oracle_f | oracle_fh |
  |---|---|---|---|
  | regime | 0.48 / 0.56 | 0.67 / 0.68 | — |
  | hetero vs homo | 0.47 / 0.50 | 0.53 / 0.61 | 0.72 / 0.84 |
  | noisy vs free | 0.73 / 0.84 | 1.0 (trivial: residuals are exactly 0) | — |

  - The registered regime gate (0.70 at n = 12) is above what even an oracle that knows f reaches. Under
    the current prior, hetero vs homo is not identifiable at n = 12, so the gate is mis-specified for this
    prior.
  - The model sits near oracle_f on hetero. Whether it could learn heteroscedasticity at all is open:
    tested in `noisy_pfn_diag` (notebook 08, H2).
- **Root cause of the large-n overcoverage: bin resolution.** Checked post-hoc on the d = 2 checkpoint
  (128 functions per regime, 64 test points). Central-50% coverage by interval width:
  - interval ≥ 5 bins wide: 0.47–0.55 (nominal);
  - interval < 5 bins wide: 0.66–0.78.

  The median width at n = 100 is 2.9 bins (noise-free) and 9.5 bins (homo). Within-bin uniform mass
  inflates intervals narrower than a few bins of 0.002. Tested with 2000 bins in `noisy_pfn_diag` (H1).
- **Slices fixed** (notebook 07 §6). Cuts along input 0 were flat whenever input 0 is irrelevant
  (relevance ≤ 0.05; 3 of 9 panels). Off-cut context points were drawn without explanation. Now:
  - cuts along the first relevant input;
  - a legend and a distance colour scale;
  - SNR omitted for noise-free functions;
  - a figure across n.

  Also visible: a spurious narrow lower mode of the latent interval near a context point (noise-free,
  d_eff = 1, x ≈ 0.95).
- **Speed:** the prior's per-function scipy quantile tables took about 0.15–0.2 s of the 0.23 s training
  step; the model step is about 0.04 s, and GPU utilization was 20%. Added `noise_tables="interp"`
  (precomputed grid, < 1e-3 error, tested); the default stays exact, so existing runs reproduce.

## 4. d = 4 (eval `pilot_20261110-171716`, 17:30)

Same eval code as §3 (commit d0dffc8; checkpoint `noisy_pfn` pilot_20261110-115759 member 1).
Registered verdict, evaluated in notebook 07: **INCONCLUSIVE**, as at d = 2. Calibration is in band, the
latent head beats the control, and the identifiability gates fail.

| | d = 2 | d = 4 |
|---|---|---|
| latent cov50 at n = 100 (free / hetero / homo) | 0.70 / 0.60 / 0.60 | 0.61 / 0.56 / 0.56 |
| latent gain over control, n = 100 (hetero / homo), nats | 0.24 / 0.24 | 0.16 / 0.17 |
| probe at n = 12: noisy vs free / regime / SNR R² | 0.73 / 0.48 / 0.37 | 0.70 / 0.47 / 0.26 |
| hetero vs homo at n = 48: model / oracle_f / oracle_fh | 0.50 / 0.61 / 0.84 | 0.49 / 0.58 / 0.82 |

- **The overcoverage drops with d.** That fits the resolution cause: in four dimensions the posterior
  at n = 100 is wider, so it spans more bins.
- **At n = 48 the model is about 0.1 below oracle_f on hetero vs homo in both dimensions.** So the
  model, not only the data, limits it at large n (H2 in `noisy_pfn_diag` tests this under a strong
  amplitude).
- **Bug found in the run summary.** `probe_<target>_n<n>` was overwritten by the oracle rows: the
  ceilings share target and n. This affects the summaries of 153500, 171716 and the diag control
  171800, which show noisy_vs_free = 1.0. The tables, the notebooks and the numbers above were never
  affected. Fixed in f0c0caf: ceilings are logged as `ceiling_<features>_*`, `cov50_latent` was added,
  and there is a test.

## 5. Investigation: the noisy head under-expresses heteroscedasticity (17:45, post-hoc)

Why is the model about 0.1 below oracle_f on hetero vs homo at n = 48? I measured the noise *profile*
directly, per heteroscedastic function, on the eval's calibration episodes (same seeds; contaminated
family excluded). The measure is the Spearman correlation over 200 test points between the true s(x) and
four estimates of it (`scripts/diagnostics/hetero_tracking.py`, bandwidth 0.3):

| n | oracle smoother (knows f) | plug-in smoother (model's latent mean) | model: robust scale | model: noisy IQR |
|---|---|---|---|---|
| d = 2, 20 | 0.45 | 0.22 | 0.10 | 0.07 |
| d = 2, 50 | 0.54 | 0.36 | 0.18 | 0.15 |
| d = 2, 100 | 0.62 | 0.45 | 0.23 | 0.21 |
| d = 4, 50 | 0.42 | 0.18 | 0.06 | 0.04 |
| d = 4, 100 | 0.48 | 0.23 | 0.08 | 0.07 |

The two smoothers:
- **oracle smoother:** kernel-weighted mean of log|y_i − f_i|;
- **plug-in smoother:** the same, with the model's own latent mean in place of f. It uses no privileged
  information.

**Reading.**
- **The information is in the context, and the model's own latent head extracts enough of it.** A
  kernel smoother on its residuals tracks s(x) about twice as well as the noisy head's implied scale.
  This holds in both amplitude halves; at d = 2, n = 50, strong half: 0.51 vs 0.27.
- **Hedging does not explain the gap.** Spearman ignores shrinkage of the profile toward flat, which is
  what a Bayes-optimal hedge over "homo or hetero?" would do.
- **The noisy head underuses the information.** A plausible cause: it gets this information only through
  the y-NLL. There, the profile is a second-order effect next to the location and the family, so the
  gradient signal is weak (and the 40k-step run is still improving).
- Restricting to test points near a context point (`rob_near`) barely helps. So this is not about
  extrapolation far from data.

**Candidate fix, tested in `noisy_pfn_aux` (notebook 09):** an optional third bar head over log10 s(x),
trained on the generator's privileged s (as Decoupled PFNs train their noise head). It is a direct
readout for the selector, and it is an auxiliary signal for the shared backbone. The head is off by
default (`surrogate.noise_n_bins=0`), so older checkpoints load unchanged. Model, trainer, eval readouts
(`head_spearman`, `head_median_log_ratio`, probe features `head_noise_log` / `head_noise_sd`) and a test
are in the next commit; smoke-trained and smoke-evaluated end to end.

## §6 d = 8 (2026-11-10 21:00–21:40)

- The first eval (`pilot_20261110-202805`, d = 8 checkpoint `noisy_pfn/pilot_20261110-115759/2`) FAILED in
  `oracle_features`: `torch.linalg.solve: the input matrix is singular`.
  - **Cause:** the residual regression log|r| ~ 1 + x + x² + f has 2d + 2 = 18 columns at d = 8. Contexts
    with replicates and n ≤ 18 made the float32 ridge-1e-6 normal equations numerically singular. Reproduced
    offline (seed 0, batch 128, n = 8 and 16).
  - **Fix (761a5de):** float64 minimum-norm least squares (pinv). It gives the same fit for full-rank designs;
    rank-deficient ones get R² ≈ 1, an uninformative feature, as before at d = 2 for n ≤ 6. The regression
    test fails on the old code and passes on the new.
  - **Check:** the d = 2 ceilings of evals run after the fix equal those before it (0.599 / 0.742 for both
    strong-amplitude diag members).
- The rerun `pilot_20261110-210323` is DONE:
  - latent cov50 at n = 100 is 0.57 / 0.54 / 0.53;
  - the latent head beats the control by 0.13 nats at n = 100;
  - probes at n = 12: noisy vs free 0.70, regime 0.47;
  - Spearman(robust scale, s(x)) at n = 100: 0.03 (d = 4: 0.04, d = 2: 0.25).
- Notebook 07 re-executed with d = 2, 4 and 8. Its bin-resolution diagnosis was later refuted by notebook 08
  and is corrected in its reading.

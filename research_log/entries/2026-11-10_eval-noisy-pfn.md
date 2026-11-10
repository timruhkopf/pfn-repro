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

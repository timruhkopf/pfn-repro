---
experiment: eval_coherence
sweeps: []
---
# Coherence (martingale property) and self-certification of PFN-style surrogates

## Question

See the description at the top of `notebooks/09_2026-12-08_eval_coherence.ipynb`; not retyped here.

## §1 Pilot (2026-12-08): coherent at the pre-registered scale; x* informative; the fixed-point certificate fails (A COHERENT, x* INFORMATIVE, B INCONCLUSIVE / NO-GO)

**Runs and data.**
- Sweep `eval_coherence/pilot_20261208-183215`: commit 4e80a57, 1/1 member DONE, 0 failed / started / missing.
- Snapshot `results/eval_coherence/pilot_20261208-183215`; analysis in `notebooks/09_*`. Every number below comes
  from this snapshot.
- Models:
  - the pilot references (pfn, pfn_s1, encdec_untied, fixedpoint; 167k steps, dfbc10c);
  - the four Phase-1 loop arms (155k steps, d3f1c6d).
- The null is the exact GP with each draw's true hyperparameters (`gp_oracle`).
- The first launch failed its sanity check (Hydra struct dict; fixed in 4e80a57) and did not produce a sweep.

**A, coherence gap (`gap`).** At n ∈ {1, 5}, pooled over d:
- **pfn: COHERENT.** The excess Cramer over the oracle is 2.4e-4 [1.5e-4, 3.3e-4]. That is above 0, but only 2.0%
  of the update size (cramer_shift); the bar is 10%.
- pfn_s1 and every other model are also COHERENT, at ratios of 1.8–2.4%. No architecture is more coherent than
  another.
- **The relative deficiency grows with n.** For pfn, the mean cramer per n is 2.3e-4, 3.0e-4, 8.3e-5 and 2.6e-5,
  against cramer_shift 2.1e-2, 3.2e-3, 3.8e-4 and 9.6e-5. That is about 1%, 9%, 21% and 26% of an update.
- **At large n the excess sits far from the data.** For pfn at n = 20, the excess Cramer rises from 2.7e-5 to
  1.6e-4 between the nearest and the farthest query-distance quartile.
- **The EPIG bias excess over the oracle is 0.02–0.05 nats at n ≥ 5, while the MI is 0.16–0.20 at n = 5 and
  0.03 at n = 20.** A fantasy-based information gain from these models is roughly half bias at n = 20.
- **Drift:** the chain-averaged predictive drifts 2–3× the oracle's floor.
  - n = 5, r = 64: pfn 2.1e-3 vs oracle 1.1e-3.
  - n = 20, r = 64: 8.7e-4 vs 2.9e-4.

**A, x\*.** Pooled over d ∈ {1, 2} and n ∈ {3, 10}:
- **INFORMATIVE.** logp_true(pfn) − logp_true(pfn/indep) = +0.310 [+0.180, +0.442]. Every model gains 0.22–0.35.
- **It stays far from the oracle:** logp_true −1.37 vs −0.86, TV to the oracle 0.35 vs 0.05.
  - Part of this is the oracle's knowledge of the true hyperparameters.

**B, certificate.** Spearman(diagnostic, nll − nll_oracle) per in_prior (d, n) cell. The best diagnostic is chosen on
d = 1, and its median is taken on d ∈ {2, 4}:

| model | best diagnostic (d = 1) | median Spearman, d ∈ {2, 4} | verdict |
|---|---|---|---|
| fixedpoint | loops | 0.154 | INCONCLUSIVE |
| loop2 | init_kl | 0.071 | NO-GO |
| pfn, seed-ensemble JS | — | 0.293 | baseline |

- fixedpoint is INCONCLUSIVE because 0.154 is between 0.1 and 0.3. It also trails the seed-ensemble JS by more than
  0.1, so it could not pass.
- The seed-ensemble JS also holds out of prior: 0.32 on short_ls.
- Several fixed-point correlations are negative (loop1 residual: −0.2 to −0.3).
- **Interpretation:** the residual measures optimisation, not epistemic error. The fixed point is reached equally
  well on functions the model gets wrong.

**Conclusions.**
- (A) The pretrained models are close enough to martingales for single updates. The deficiency matters for quantities
  built from many small updates at larger n: EPIG and long resampling chains.
- (B) The operator's self-certification claim does not hold in this form. The seed ensemble is the better and
  cheaper certificate. Decision: B is dropped unless a diagnostic that targets epistemic error, not convergence, is
  proposed. To be recorded with `decide`.

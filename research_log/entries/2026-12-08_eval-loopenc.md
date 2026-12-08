---
experiment: eval_loopenc
sweeps: []
---
# Loop encoder alone: training regime, loop depth, zero-shot fold-in

## Question

See the description at the top of `notebooks/08_2026-12-08_eval_loopenc.ipynb`; not retyped here.

## §1 Pilot (2026-12-08): the loop encoder is viable once trained to convergence (GO, loop2); it then contracts slowly

**Runs and data.**
- Training: sweeps `foldin/pilot_20261208-095449` (loop1), `-095452` (loop1_short), `-095454` (loop2) and
  `-095457` (loop3). Stage pilot, commit d3f1c6d, 155k steps each (driver calibration), seed 0, 4/4 DONE.
- Eval: sweep `eval_loopenc/pilot_20261208-180401` (commit fc1dd1a, 1/1 member DONE, 0 failed / started /
  missing).
- Snapshot `results/eval_loopenc/pilot_20261208-180401`; analysis in `notebooks/08_*`. Every number below comes
  from this snapshot.
- The tables `e0` and `e1_cold__*` (3–3.5 MB each) are over the 2 MB commit limit. They are not committed but are
  kept in `runs/` on ulysses and locally.
- Comparisons are paired over 1024 (d, function) units, averaged over n, with 95% bootstrap CIs. Fixed-point
  models are decoded after K = 32 cold loops from zero.

**Accuracy (gating).**

| comparison | Δ NLL (nats) [95% CI] |
|---|---|
| null: pfn_s1 − pfn | +0.049 [+0.042, +0.057] (within δ = 0.05, barely) |
| loop1@K32 − encdec_untied | +0.009 [+0.001, +0.018] |
| loop2@K32 − encdec_untied | −0.129 [−0.139, −0.119] |
| loop3@K32 − encdec_untied | −0.145 [−0.157, −0.133] |
| loop1_short@K32 − loop1@K32 (training regime) | +0.195 [+0.183, +0.207] |
| fixedpoint@K32 − loop1_short@K32 (fold-in terms) | −0.019 [−0.022, −0.015] |
| loop1@K128 − loop1@K32 | −0.015 [−0.019, −0.011] |

- **The pilot's 0.185-nat gap came from the training regime.** Training on transients (K_cold 2–16) costs 0.19
  nats. Training to convergence (K_cold 16–48) with one block per loop matches the 6-layer untied encoder.
- **Two or three blocks per loop beat the 6-layer PFN.** At n = 100 the NLL is −5.013 / −5.027 against
  −4.829 for pfn. They are about 0.13 nats better overall and at or below the GP oracle at d ≤ 2.
  - This is not compute-matched: 32 loops × 2–3 blocks against 6 layers.
  - Their KL(pfn ‖ ·) of 0.4–0.5 at n ≥ 20 reflects being better than the PFN, not worse.
- The fold-in terms of the pilot `fixedpoint` cost nothing; it is 0.019 nats better than loop1_short.

**Convergence (gating).** Median residual after 128 cold loops from zero, at n = 50:

| arm | residual |
|---|---|
| loop1 | 1.9e-3 (fails < 1e-3) |
| loop2 | 7.6e-4 |
| loop3 | 8.5e-4 |
| loop1_short | 7.4e-7 |
| fixedpoint | 7.9e-7 |

**Verdict: GO with loop2.** It is the smallest depth that passes both accuracy and convergence. loop1 misses
convergence only. To be recorded with `decide`.

**Zero-shot fold-in (reported, not gating). The arms trained to convergence contract slowly.**
- The median residual after 16 loops is about 0.1 for loop1 and 0.07 for loop2, against 6e-3 for the transient
  arms.
- So warm starts help less in absolute terms. At n_old = 49 the KL after 2 loops, warm vs cold, is:

  | arm | warm | cold |
  |---|---|---|
  | loop2 | 2.5 | 7.1 |
  | loop1_short | 0.011 | 0.19 |

- Sequential insertion (100 one-at-a-time insertions) drifts unless each step gets enough loops:

  | arm | K_warm | drift KL | order KL |
  |---|---|---|---|
  | loop2 | 8 | 0.13 | 0.23 |
  | loop2 | 16 | 0.033 | 0.060 |
  | loop1_short | 8 | 0.0011 | 0.0018 |
  | fixedpoint | 8 | 0.0003 | 0.0006 |

- Plain append therefore does not fold in cheaply on loop2 zero-shot. The trainer that makes it cheap already
  exists: warm fold-in terms, as in the pilot `fixedpoint`, kept contraction fast at no accuracy cost.

**Next.**
- Fine-tune loop2 (init_from the loop2 checkpoint) under `FoldinTrainer` with fold-in terms.
- In focus A, add `lam_mart` ∈ {0, best PFN λ}: does it buy fast warm contraction while keeping the 0.13 nats?
- In focus B, loop2 enters eval_coherence as the converged-trained arm.
- **Limits:** one seed, 155k vs 167k steps, compute not matched, RFF-GP prior only, d ≤ 4, n ≤ 100.

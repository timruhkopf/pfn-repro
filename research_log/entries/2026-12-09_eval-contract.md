---
experiment: eval_contract
sweeps: []
---
# Compute–accuracy and fold-in probes of LoopedPFN (C1/C2)

## Question

See the description at the top of `notebooks/15_2026-12-09_eval_contract.ipynb`; not retyped here.

## §1 Pilot (2026-12-10): pre-registered verdict INCONCLUSIVE (seed null 0.063 > 0.05); the readout is confounded by query-side solver overfitting

**Runs and data.**
- Sweep `eval_contract/pilot_20261210-042300`: commit 0fd0f12, 1/1 DONE, 0 failed / started / missing.
- Snapshot `results/eval_contract/pilot_20261210-042300`; analysis in `notebooks/15_*`.
- The three `warm__*` tables are not committed (over 2 MB).
- Arms at 100k steps; pfn at 167k (see the correction in `2026-12-09_contract`).

**Mechanical verdict** (the notebook's rules):
- null Δ(pfn_s1 − pfn) = +0.063 > 0.05 → **INCONCLUSIVE**.
- C1 → final kept; C2 → resbias does not help; contraction first → NO-GO (accuracy and contraction fail).

**Confound: the queries overfit to their truncated solve.** The arms were trained with K_q ~ U{8..16} query loops.
At the converged query solve (32 loops), every arm is much worse than at 8. NLL − pfn after 64 context loops:

| arm | 8 query loops | 32 query loops |
|---|---|---|
| final | +0.129 | +0.580 |
| multik | +0.242 | +0.413 |
| multik_resbias | +0.213 | +0.416 |

- nll_conv (32 query loops), the accuracy Δs, and the dn-based C_ctx all inherit this.
- The C_ctx rule picked tol 0.1 for final (dn +0.005, non-monotone in tol). C_ctx: final 28.6, multik 59.3,
  multik_resbias 21.5 block applications. The rule's choice of final is an artefact of that.

**Robust results** (warm and sequential readouts use 32 query loops on both sides, so they are internally consistent).

Warm loops to residual 1e-2 for an unsurprising point (q0.5, median):

| n_old | final | multik | multik_resbias |
|---|---|---|---|
| 9 | 23 | 16 | 16 |
| 49 | 18 | 11 (0.61×, the bar was 0.6×) | 11 |

KL after 1 warm loop:

| n_old | final | multik | multik_resbias |
|---|---|---|---|
| 49 | 1.86 | 0.039 | 0.011 |
| 9 | 2.08 | 0.16 | 0.064 |

- Spearman(surprise, warm loops): final 0.74–0.80, multik 0.89, multik_resbias 0.95.
- Drift after 100 insertions:

| warm loops per insertion | final | multik | multik_resbias |
|---|---|---|---|
| 1 | 2.00 | 0.09 | 0.08 |
| 4 | 0.47 | 0.021 | 0.021 |
| residual-stopped at 1e-2 | 0.034 (20 loops) | 0.0125 (12.6 loops) | 0.012 (12.8 loops) |

  Order KL ≈ drift.
- Cold readout at 4 context loops (8 block applications), 8 query loops, NLL − pfn: final +4.3, multik +0.62,
  multik_resbias +0.56.
- Locality: Spearman(disp, dist) −0.62 (final), −0.69 (multik), −0.70 (multik_resbias). The nearest 20% of tokens
  carry 38–43% of the displacement.

**Interpretation.**
- Early-K readout training does what it should for fold-ins: warm updates are 1.6× cheaper and an order of magnitude
  more consistent per loop. It costs about 0.11 nats at the best query depth (+0.242 vs +0.129).
- The residual bias speeds up the first warm loop (KL 3.6× lower at n_old 49) but not loops to the tolerance.
- The query loop's fixed point was never trained.

**Next.** Fix the query side (train queries at converged K_q too, or make the query read a fixed-depth pass) and
compare at matched training length. To be decided with the user. `decide` is the user's.

---
experiment: eval_foldmode
sweeps: []
---
# Evaluation of the loop2 fold-mode fine-tunes

## Question

See the description at the top of `notebooks/12_2026-12-09_eval_foldmode.ipynb`; not retyped here.

## §1 Pilot (2026-12-09): fold-in fine-tuning speeds up loop2's warm updates but misses consistency and costs accuracy (NO-GO)

**Runs and data.**
- Training sweeps `foldmode/pilot_20261209-101635` (append), `-101637` (belief), `-101640` (twoway) and `-101643`
  (cold control): commit b2a032f, 4/4 DONE.
- Eval: sweep `eval_foldmode/pilot_20261209-120916` (1/1 DONE).
- Snapshot `results/eval_foldmode/pilot_20261209-120916`; analysis in `notebooks/12_*`.
- The tables `e0` and `e1_cold__*` are over the 2 MB commit limit. They are kept in `runs/` on ulysses and locally.

**Accuracy.** Paired Δ NLL (nats, 95% CI) against loop2_cold@K32:

| arm | Δ NLL |
|---|---|
| append | +0.059 [+0.055, +0.064] |
| belief | +0.048 [+0.043, +0.052] |
| twoway | +0.022 [+0.019, +0.024] |

- The control is itself 0.017 better than loop2 (from 20k more steps), and append stays 0.091 better than pfn.
- Null: Δ(pfn_s1 − pfn) = +0.049.

**Warm updates.** Drift and order KL after 100 one-at-a-time insertions:

| arm | drift, K_warm = 8 | order, K_warm = 8 | drift, K_warm = 16 | warm loops to 1e-3 |
|---|---|---|---|---|
| control | 0.126 | 0.215 | — | — |
| append | 0.024 | 0.040 | 0.026 (plateau) | 31–41 (control 43–58) |
| belief | 0.022 | 0.034 | — | — |
| twoway | 4.86 | 0.085 | — | never (residual > 1e-3) |

- KL after 1 warm loop (n_old 9 / 19): append 0.12 / 0.05, control 2.6 / 4.0.
- Spearman(surprise, warm loops): append 0.15–0.56, control 0.06–0.29.
- Cold residual after 16 loops (n = 50): 2.2e-2 for append, 6.5e-2 for the control.

**Verdict: NO-GO.**
- No arm meets both conditions: accuracy hi < 0.05, and drift and order < 0.01 at K_warm = 8.
- belief does not help: KL after 1 loop is 0.81× append's, with the same loops.
- twoway is not viable sequentially. Its fold map has its own fixed point, and errors accumulate.
- To be recorded with `decide`.

**Interpretation.** The fold-in terms help a lot, but a 20k-step fine-tune of a slowly contracting map plateaus at a
drift of ~0.02. The pilot `fixedpoint`, trained with these terms from scratch on short loop counts, reaches 3e-4.
This supports the from-scratch contraction training (design "Contraction first", C1), with fold-in terms and
early-K readouts from the start. It also supports starting new evidence at zero (no belief start) and dropping
twoway.

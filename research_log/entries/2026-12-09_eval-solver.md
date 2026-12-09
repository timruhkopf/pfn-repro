---
experiment: eval_solver
sweeps: []
---
# Solver and locality probes: compute-accuracy curve, Anderson, residual stopping, update locality

## Question

See the description at the top of `notebooks/13_2026-12-09_eval_solver.ipynb`; not retyped here.

## §1 Pilot (2026-12-09): no model beats the PFN at low compute; residual stopping viable at 1e-2; surprise tracks above a floor; fast-contracting maps update locally; Anderson not useful

**Runs and data.**
- Sweep `eval_solver/pilot_20261209-115236`: commit 18e269d, 1/1 member DONE, 0 failed / started / missing.
- Snapshot `results/eval_solver/pilot_20261209-115236`; analysis in `notebooks/13_*`.
- The `warm__*` tables (4.2 MB each) are not committed. They are kept in `runs/` on ulysses and locally.
- Models: pfn (reference), fixedpoint, loop1_short, loop1, loop2, loop3.
- Data: 64 functions × d ∈ {1..4}, n ∈ {5, 20, 50, 100}, data seed 666 000.

**Compute to accuracy (cold, encoder block applications).** C is the mean block applications at the loosest
tolerance whose mean NLL − NLL_conv is ≤ 0.01 nats.

| model | C, Picard | C, Anderson | Anderson saving | converged NLL vs pfn |
|---|---|---|---|---|
| fixedpoint | 10.1 | 9.0 | 10% | +0.21 |
| loop2 | 71.7 | 72.7 | none | −0.16 |

- **No model beats the PFN (6 layers) at ≤ 12 block applications.**
- **Anderson is not useful (< 25%).** In the tail, at residual 1e-3, it saves 27% for fixedpoint (32 → 23 block
  applications).
- **Solver overfitting in loop1/2/3.** The Picard iterate at 48–96 loops is about 0.02 nats better than the
  Anderson-converged fixed point (residual ~1e-5). In fixedpoint and loop1_short the two agree.

**Residual stopping: VIABLE** for every model. At tolerance 1e-2 (3e-3 for loop1_short), every (d, n) cell stays
within 0.01 nats of the converged NLL.

**Warm loops against surprise** (picard, tolerance 1e-2). The surprise was controlled by setting y to the
0.5–0.999 quantile of the old predictive at the same x.

| model | within-context Spearman | loops, median → 0.999 quantile |
|---|---|---|
| fixedpoint | 0.95 | 11 → 14 (n_old 9), 8 → 13 (n_old 49) |
| loop2 | 0.77 | 23 → 31, 16 → 21 |

- Surprise **TRACKS** for every model, but on top of a floor that the contraction rate sets.
- For natural points the Spearman is 0.49–0.56 (fixedpoint) and 0.07–0.31 (loop2).

**Locality** (n_old = 49):

| model | Spearman(displacement, distance) | nearest 20% of tokens carry | verdict |
|---|---|---|---|
| fixedpoint | −0.88 | 48% | LOCAL |
| loop1_short | −0.89 | 51% | LOCAL |
| loop2 | −0.46 | 35% | not local |
| loop3 | −0.43 | 33% | not local |

- Total displacement grows monotonically with surprise (within-context Spearman 1.0).
- The mean relative displacement of a context token is about 1–2% for typical updates and 4–7% at the 0.999
  quantile (fixedpoint).

**Implications for the from-scratch contraction training (design, "Contraction first").**
- Keep residual stopping at about 1e-2. Anderson is only an option for the tail.
- Read out at converged states as well as at early K, to avoid solver overfitting.
- The warm cost floor, not surprise, dominates, so faster contraction is the lever.
- Locality makes neighbourhood-only fold-ins a later compute lever for contractive maps.

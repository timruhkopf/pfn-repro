---
experiment: eval_fastfold
sweeps: []
---
# Compute and fold-in probes of round 2 (fastfold)

## Question

See the description at the top of `notebooks/18_2026-12-10_eval_fastfold.ipynb`; not retyped here.

## §1 Sanity (2026-12-10)

**CPU smoke** on the three 3-step smoke checkpoints of `fastfold` (d in {1, 2}, 3 functions, n <= 12): every table
is written (`coldpc`, the `rule` columns of `stop` and `warm_stop`, the new `warm` columns, sequential modes
`tol0.01`, `rmax0.03`, `pc0.01`). The run is launched by `scripts/fastfold_driver.sh` after the training sweeps.

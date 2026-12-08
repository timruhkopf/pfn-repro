---
experiment: eval_foldin
sweeps: []
---
# Fold-in operators E0 (single memory) and E1 (fixed-point encoder): evaluation

## Question

See the description at the top of `notebooks/07_2026-12-07_eval_foldin.ipynb`; not retyped here.

## §1 Pilot (2026-12-08): the fold-in mechanics work; accuracy does not yet (E0 and E1 inconclusive)

- Sweep `pilot_20261208-022338` (stage pilot, commit dfbc10c, 1/1 member DONE, 0 failed / started / missing),
  snapshot `results/eval_foldin/pilot_20261208-022338`, analysis in `notebooks/07_*`. `tables/e1_warm.parquet` (6.4 MB) is over the
  2 MB commit limit and is not committed. It is in the sweep's `runs/` directory on ulysses and the laptop. To do:
  write a smaller warm table (k grid plus per-unit loops-to-tolerance) in eval_foldin. Checkpoints: the five
  `foldin` pilot sweeps of 2026-12-07 19:42 (log entry `2026-12-07_foldin.md`), all at step 166 999. Held-out sets:
  256 functions × d ∈ {1..4} (1024 units), n ∈ {1, 5, 10, 20, 50, 100}, 200 test points, data seed 666 000.
- **E0 (pre-registered δ = 0.05 nats): INCONCLUSIVE.** The paired difference Δ(encdec_tied − pfn), averaged over n,
  is +0.051 [+0.042, +0.061]. The CI straddles δ. The null control Δ(pfn_s1 − pfn) is +0.049 [+0.042, +0.057]:
  two seeds of the same PFN differ by as much as the tied single-memory read costs. Per n, both gaps grow
  together: tied +0.004 / +0.016 / +0.045 / +0.065 / +0.081 / +0.096 and pfn_s1 −0.002 / +0.030 / +0.050 / +0.070 /
  +0.074 / +0.073 (n = 1 … 100). Not pre-registered: encdec_untied (untied decoder, 2.51 M vs 1.32 M parameters)
  is −0.004 [−0.013, +0.005], so a single final memory with its own decoder matches the PFN.
- **E1: INCONCLUSIVE.** NO-GO required (a) to fail; it passes. (a)–(c) pass, (d) fails:
  - (a) Convergence. The median relative residual after 128 cold loops from zero is 7.9e-7 at n = 50; per n,
    the 90th percentile is ≤ 4.5e-4. A few functions do not converge (max 0.66 at n = 5). NLL saturates by
    K ≈ 12–16: mean NLL is −3.358 at K = 12, −3.359 at K = 16 and −3.358 at K = 128. Zero vs random start
    agree (median KL ~1e-9, max 0.08).
  - (b) Warm start. Median KL to the converged solve after 2 loops, warm vs cold: 0.031 vs 0.070 (n_old = 4) …
    0.0009 vs 0.203 (n_old = 99). The median number of loops to reach residual 1e-2 is 6–11 warm vs 12–14 cold. At
    1e-3, cold reaches it within 128 loops for only 83% of the units at n_old = 99 (warm: 98%). A more
    surprising point takes more loops (Spearman ρ 0.31–0.57 per n_old).
  - (c) Insertions. With 100 one-at-a-time fold-ins at K_warm = 8, the KL to the cold solve is 3.4e-4 (order A), and the
    KL between two insertion orders is 5.6e-4 (A vs B100) (both < 0.01). At K_warm = 1 these are 0.010 and 0.017.
  - (d) Accuracy fails. fixedpoint@K32 − encdec_untied = +0.185 [+0.176, +0.194]; versus pfn it is +0.181 at K = 32
    and +0.212 at K = 6. The gap grows with n: −0.007 at n = 1, +0.299 at n = 100 (vs pfn).
- Memory tokens do not collapse. The mean pairwise cosine is 0.61–0.63 (fixedpoint) and 0.66–0.70 (encdec).
- Interpretation.
  - The operator side of the design works on this prior. There is a fixed point, warm starts reach it in
    roughly half the loops, and fold-in sequences are consistent and order-invariant.
  - The open problem is the accuracy of the looped encoder at equal steps.
  - One candidate cause (not tested): training never saw the fixed point. Over the last 10k steps the training
    residual after K_cold ~ U{2..16} loops was 0.17, and KL(cold ‖ warm) was 0.19. Early in training these were
    0.005 and 0.001 (curves in `results/foldin/pilot_20261207-194234`). So the map got less contractive during
    training, and it was trained on transients.
  - For E0, one seed per arm cannot resolve a 0.05-nat margin, because seed noise is that large.
- Next (not run; to decide):
  - E0 at confirm stage with ≥ 3 seeds each of pfn and encdec_tied. Serially, one run takes about 1.1 h on the 3090.
  - For E1(d): a fixedpoint variant whose training actually reaches the fixed point. Options: larger K_cold, or a
    stronger contraction such as spectral norm on more than q/k or a smaller α. Also a 2-layer loop block, to
    separate capacity from convergence.

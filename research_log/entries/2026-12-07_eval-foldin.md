---
experiment: eval_foldin
sweeps: []
---
# Fold-in operators E0 (single memory) and E1 (fixed-point encoder): evaluation

## Question

See the description at the top of `notebooks/07_2026-12-07_eval_foldin.ipynb`; not retyped here.

## §1 Pilot (2026-12-08): the fold-in mechanics work; accuracy does not yet (E0 and E1 inconclusive)

Sweep `pilot_20261208-022338` (stage pilot, commit dfbc10c, 1/1 member DONE, 0 failed / started / missing).
Snapshot `results/eval_foldin/pilot_20261208-022338`, analysis in `notebooks/07_*`. Every number below comes from
this snapshot unless another source is named. `tables/e1_warm.parquet` (6.4 MB) is over the 2 MB commit limit and
is not committed. It is in the sweep's `runs/` directory on ulysses and the laptop. To do: write a smaller warm
table (k grid plus per-unit loops-to-tolerance) in eval_foldin.

### Setup common to all models

- Training: all five surrogates come from experiment `foldin` (log `2026-12-07_foldin.md` §1).
  - RFF GP prior, d ∈ {1..4} drawn per batch, n ∈ [1, 100], noise-free, y on the prior's marginal-CDF scale.
  - d_model 128, 4 heads, d_ff 512, 1000-bin bar distribution, bf16.
  - 167 000 steps each, identical schedule (AdamW 3e-4, warmup 2k, cosine).
- Evaluation: held-out draws, 256 functions per d (1024 units), n ∈ {1, 5, 10, 20, 50, 100} as nested prefixes,
  200 test points, data seed 666 000. Every comparison is a paired NLL difference per (d, function) unit,
  averaged over n, with a 95% bootstrap CI over units (2000 resamples). δ = 0.05 nats was pre-registered.
- Reference: the exact SE-ARD GP with each function's true hyperparameters, on the CDF scale (an oracle: it is
  told the lengthscales the PFN has to infer). Mean NLL at n = 1 / 20 / 100 is −1.353 / −4.282 / −4.872, against
  −1.048 / −4.198 / −4.829 for `pfn`.

### The architectures that were compared

- **`pfn`** (1.32 M parameters, 6 layers): the standard PFN (`surrogates/pfn.py`, unchanged).
  - In layer l, context tokens self-attend and pass through the FF, giving context states C_l.
  - Test queries cross-attend to that same layer's C_l and pass through the FF. Queries never attend to each other.
  - So no single object holds "the data": layer 1's queries read C_1, and layer 6's read C_6.
  - **`pfn_s1`** is the same model with seed 1. It is the null control for training-seed noise.
- **`encdec_tied`** (1.32 M, 6 layers; `experimental/foldin.py::EncDecPFN`, tie_decoder=True, read="final"):
  - The same blocks as `pfn`. The context runs through all six layers first, and its output M_D is *the memory*.
  - Then decoder layer l, which *is* encoder layer l (shared weights), cross-attends to M_D only.
  - Parameters and FLOPs equal the PFN's. A unit test shows that with read="per_layer" it reproduces the frozen
    PFN exactly, so the single change is what the queries read. This is the clean E0 test.
- **`encdec_untied`** (2.51 M, 6 + 6 layers; tie_decoder=False): the same, but the decoder is its own stack of six
  cross-attention blocks. FLOPs are equal; parameters are 1.9×.
- **`fixedpoint`** (1.65 M; `FixedPointPFN`):
  - Injection: e_i = t_i + MLP(t_i) with t_i = Linear(x_i, y_i), per token, so e_i depends only on point i.
  - One weight-tied block f is iterated: h ← (1 − α)·h + α·f(h, e) with α = 0.5, where
    f(h, e) = LN(u + FF(LN u)) and u = LN(h + e + Attn(LN(h + e))). Spectral norm is applied to W_Q and W_K.
  - The memory is LN(h*) at the fixed point. An untied 6-layer cross-attention decoder reads it.
  - Prediction: K loops from h = 0, then the decoder.
  - Training (`FoldinTrainer`), per step:
    - a *cold* solve of the whole context, K_cold ~ U{2..16} loops from zero or random states;
    - a *warm* solve: cold-solve all but the last 1–4 points without gradients, append those points' tokens with
      state 0, and loop K_warm ~ U{1..8} times;
    - loss = NLL(warm) + NLL(cold) + 1·KL(cold.detach() ‖ warm), a KL on the *predictive* (output) distribution;
    - gradients only through the last 5 loops of each solve.
  - The warm solve is the "reasoning step" of the design notes. It takes the belief state of D, adds z, and
    re-equilibrates. When the fixed point is unique, it lands where a cold solve of D ∪ {z} lands, only faster.

### E0: does reading one memory cost accuracy? INCONCLUSIVE

| comparison (Δ = model − ref, nats) | mean Δ [95% CI] | n = 1 | 5 | 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|---|---|
| encdec_tied − pfn (pre-registered) | +0.051 [+0.042, +0.061] | +0.004 | +0.016 | +0.045 | +0.065 | +0.081 | +0.096 |
| pfn_s1 − pfn (null: seed) | +0.049 [+0.042, +0.057] | −0.002 | +0.030 | +0.050 | +0.070 | +0.074 | +0.073 |
| encdec_untied − pfn | −0.004 [−0.013, +0.005] | −0.006 | −0.018 | +0.001 | +0.009 | −0.003 | −0.007 |

- The tied twin's CI straddles δ, and the seed null is as large and has the same shape in n. With one seed per
  arm, training noise is at the margin, so E0 can resolve neither GO nor NO-GO. `pfn` seed 0 may simply be a
  good seed: both other 1.32 M models are ~0.05 behind it.
- **Encouraging:** with its own decoder, a model whose queries see *only* the final memory M_D matches the PFN at
  every n, including n = 100 (−0.007). This is not the clean test, since it has 1.9× the parameters at equal FLOPs.
  But it shows that compressing the context into one set of n memory tokens is not lossy at this scale. A fold-in
  operator needs exactly that object. The tied twin's possible cost is about weight sharing between encoder and
  decoder, not about the memory itself.
- To resolve E0: ≥ 3 seeds each of `pfn` and `encdec_tied`, so that the tied gap is judged against a measured
  seed spread.

### E1: the fixed-point encoder. Operator mechanics pass, accuracy fails: INCONCLUSIVE

The framing is a **Bayesian filter**. The memory is the belief state. A cold solve computes the belief for a set
D. A fold-in is the update step, belief(D) + z → belief(D ∪ {z}). For an exact posterior that update is
order-free and composable. E1 asks whether the learned operator has those properties, and at what cost. All
comparisons are on the predictive (output) distribution: NLL, or KL between bar distributions. Hidden states
are only used for the residual.

- **(a) A fixed point exists and is unique: PASS.**
  - Convergence: the relative residual ‖f(h) − h‖ / ‖f(h)‖ after 128 cold loops from zero has median 7.9e-7 at
    n = 50. Its 90th percentile is ≤ 4.5e-4 at every n. A few functions do not converge (max 0.66 at n = 5).
  - Uniqueness: zero and random starts decode to the same prediction (KL median ~1e-9, max 0.08).
  - Elbow: NLL stops improving at K ≈ 12–16 (mean −3.358 at K = 12, −3.359 at 16, −3.358 at 128). A cold solve
    therefore costs ~16 block applications, against 6 layers for the PFN.
  - The contraction weakens with context. The median per-loop residual ratio (loops 10–40, zero start) is
    0.16 / 0.21 / 0.25 / 0.31 / 0.37 / 0.39 at n = 1 / 5 / 10 / 20 / 50 / 100 (computed from `e1_cold`). So the
    loops a cold solve needs grow with n.
  - The residual is the health statistic to track in every run, along with its elbow.
- **(b) The warm start pays off: PASS.**
  - Median KL to the converged solve after 2 loops, warm vs cold: 0.031 vs 0.070 (n_old = 4), 0.0009 vs 0.203
    (n_old = 99).
  - Median loops to residual 1e-2: 11 vs 12 (n_old = 4), 6 vs 14 (n_old = 99).
  - At 1e-3, the cold solve gets there within 128 loops for only 83% of units at n_old = 99; the warm start, 98%.
  - So the larger the context, the less one point moves the belief, and the more the warm start saves: the
    filter gets cheaper per update as data accumulates.
  - Caveat: a warm loop still runs self-attention over all n + 1 tokens. The saving is fewer iterations of the same
    O(n²) map, not a constant-cost update.
  - The decoded warm-start state itself is far off: KL at k = 0 is 0.46–2.6, median by surprise quartile, computed
    from `e1_warm`. A zero-state token appended to M_D disrupts the prediction until it has looped. This motivates
    a learned initial state ("novelty marker") for new tokens.
- **Surprise predicts the update's cost.**
  - Definition: s(z) = −log p(y_z | D), the NLL of the new observation under the *old*, converged memory. It is
    available before any loop: one decoder pass at x_z.
  - Spearman ρ between s and the warm loops needed to reach residual 1e-2 is 0.46 / 0.56 / 0.57 / 0.46 / 0.31 at
    n_old = 4 / 9 / 19 / 49 / 99.
  - Median loops in the lowest vs highest surprise quartile: 10 → 13 (n_old = 4), 9 → 12 (9), 9 → 12 (19),
    7 → 9 (49), 6 → 7 (99). (Computed from `e1_warm`.)
  - Why this is expected: in an exact Bayesian update, how far the belief moves grows with the standardized
    residual of y_z (for a GP, the posterior-mean shift is ∝ k(·, z)(y_z − μ_z)/σ_z²). For a contraction with
    per-loop rate ρ, the loops needed are ≈ log(‖Δh*‖ / tol) / log(1/ρ). So the loops should grow
    *logarithmically* in the belief shift. That fits the +1 to +3 loops from Q1 to Q4.
  - Two consequences:
    1. **Adaptive stopping:** loop until the residual is below tol, since the residual comes free with every loop.
       Unsurprising points cost about 6 loops at large n; surprising ones, such as model mismatch or a new basin
       in BO, get more compute. Surprise can also set the budget *before* looping.
    2. **Evidence for free:** along a chain of fold-ins, Σ_t s(z_t) = −log p(z_1..z_T), the prequential negative
       log marginal likelihood of the data under the model. The filter therefore yields a running evidence or
       misspecification monitor.
  - To measure next: the realised belief shift KL(p*_new ‖ p*_old) on the test points, as the direct cause.
    Surprise is its proxy.
- **(c) Chained fold-ins are consistent and order-free: PASS.**
  - Setup: insert points one at a time from 1 to 100, with K_warm loops each.
  - Drift: KL to the cold solve of the same 100 points is 3.4e-4 (K_warm = 8) and 0.010 (K_warm = 1).
  - Order: KL between two insertion orders of the same set (A vs a random permutation B100) is 5.6e-4 (K_warm = 8)
    and 0.017 (K_warm = 1).
  - The NLL along the chain at t = 100 is −4.528 (K_warm = 8) vs −4.515 (K_warm = 1).
  - So the memory is a state that can be carried through a BO run: the path does not matter, only the set does.
    This is the filter's defining property, and it holds with ~8 loops per insertion.
- **(d) The looped encoder costs accuracy: FAIL.**
  - NLL(fixedpoint@K32) − NLL(encdec_untied) = +0.185 [+0.176, +0.194]. Versus `pfn` it is +0.181 (K = 32) and
    +0.212 (K = 6).
  - The gap grows with n: −0.007 at n = 1, +0.299 at n = 100 (vs `pfn`).
  - The memory tokens do not collapse: mean pairwise cosine 0.61–0.63, vs 0.66–0.70 for the encoder–decoders.
  - Candidate causes:
    1. **Training on transients.** Over the last 10k training steps the residual after K_cold ~ U{2..16} was 0.17,
       and KL(cold ‖ warm) was 0.19. They were 0.005 and 0.001 at step 2500 (`results/foldin/pilot_20261207-194234`
       curves). So the map grew less contractive while it learned, and was optimised on half-converged states that
       evaluation never uses. The "old" memory in the warm path was unconverged too.
    2. **Capacity.** One shared block for the encoder, against six distinct layers.
    3. **Objective.** The fold-in terms compete with plain prediction, and two NLLs plus a KL per step at equal
       steps is not equal learning. All models were still improving at the end.

### Conclusions

- A single memory is viable (untied decoder ≈ PFN). Whether weight-tying the decoder to the encoder costs
  ~0.05 nats needs seeds.
- The fold-in *operator* behaves like a Bayesian filter update: a unique fixed point; warm updates that get cheaper
  as data accumulates; cost driven by surprise, which allows adaptive stopping; and path-independent chaining. Keep
  this design: cold and warm solves of one map, compared on outputs.
- The *encoder* that has these properties is 0.18 nats less accurate. That is what to fix next (§2 plan, issue #9).

---
experiment: foldin_mart
sweeps: []
---
# Martingale-loss fine-tunes of the PFN and the loop encoder

## Question

See the description at the top of `notebooks/10_2026-12-08_foldin_mart.ipynb`; not retyped here.

## §1 Pilot (2026-12-08): the martingale loss makes coherence worse (PFN family NO-GO)

**Runs and data.**
- Sweeps `foldin_mart/pilot_20261208-183218` (λ = 0), `-183220` (λ = 1e3) and `-183223` (λ = 1e4).
  - Commit 4e80a57, 20k steps from the pilot pfn, seed 0, 3/3 DONE.
- Eval: sweep `eval_coherence/pilot_20261208-194025` (1/1 DONE).
- Snapshots under `results/foldin_mart/` and `results/eval_coherence/pilot_20261208-194025`; analysis in
  `notebooks/10_*`.

**Result.** Paired against the λ = 0 control. Cramer is at n ∈ {1, 5}, pooled over d; NLL is the held-out in_prior
NLL over d and n:

| λ | Cramer change | NLL cost (nats) |
|---|---|---|
| 1e3 | +122% [+19%, +252%] | +0.086 [+0.069, +0.101] |
| 1e4 | +398% [+305%, +496%] | +1.148 [+1.097, +1.198] |

- **Verdict: NO-GO for the PFN family.**
- The control is healthy: Δ NLL vs pfn is −0.011 [−0.015, −0.007].
- Drift and x\* got worse with λ as well. x\* logp_true: −1.36 for the control, −1.64 at 1e3, −2.13 at 1e4.

**Training diagnostics.**
- The logged per-batch mart/cramer is stable: never negative, std about 30% of the mean. Yet it did not decrease.
  - λ = 1e3: 1.1e-4 at the start, 1–2e-4 through 16k steps, then it diverged to 3e-3.
  - λ = 1e4: it rose to 1e-3 by 8k steps.
- Grad norms reached ~360 (λ = 1e3) and ~640 (λ = 1e4), with clipping at 1.0.

**Interpretation (a hypothesis, not tested).** The loss as implemented is a semi-gradient. p(·|D) is detached, but
it is the same network's output one context point earlier, so each step moves the target about as much as the
updates. The term then mostly injects large gradients that drown the NLL. This tests this loss, not whether
coherence can be learned.

**Next, if pursued.** A CPU check on fixed batches comparing:
- the full gradient (p not detached);
- 4 vs 32 samples per half;
- per-term gradient clipping.

The measure is whether a large-M Cramer goes down. The loop-encoder arm was not launched, since there is no best λ.

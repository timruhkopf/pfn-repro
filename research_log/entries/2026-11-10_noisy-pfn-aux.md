---
experiment: noisy_pfn_aux
sweeps: [pilot_20261110-174704]
---
# Noise head over log10 s(x): does a privileged noise target make the model track heteroscedasticity?

## Question

See the description at the top of `notebooks/09_2026-11-10_noisy_pfn_aux.ipynb`; not retyped here.
Motivation: log `2026-11-10_eval-noisy-pfn` §5.

## §1 Pilot (2026-11-10)

Sweep `pilot_20261110-174704` on ulysses (code 2931826), `task.trainer.noise_weight=0.25,1.0`, scheduled
for 20:30, after the d = 8 pilot member, so it does not slow the registered runs. Then `eval_noisy_pfn` per
member.

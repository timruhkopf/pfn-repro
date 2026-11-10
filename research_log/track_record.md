# Track record

**Append-only.** New entries go at the bottom; old entries are never edited, a later entry corrects an
earlier one explicitly. Times are local. Each entry names the commit it refers to, what was done, what
was **verified and how**, and numbers with the snapshot or artifact they come from.

Autonomous agent sessions start with their mandate (goal, deadline, which launches are allowed) and end
with deliverables and open questions.

## Entries

### 2026-10-21 14:30 — port done, launching the reproduction checks (012178a)

- Mandate (Tim): a standalone, reusable PFN repo from research-template: pfn_large and both alpha-PFN
  checkpoints, the PFN / alpha-PFN analysis notebooks (with 1-d PPD heatmaps), the BNN and MF priors
  (with 1-d notebooks), architecture, bar distribution, training pipeline; a dependency guide.
- Verified locally: all four checkpoints load and match their sha256; 32 unit tests (golden outputs,
  surrogate invariances, exact resume, every prior x surrogate trains); ruff and pyright clean.
- ulysses: `just remote-setup` (git over ssh, cu126 venv); checkpoints copied from
  pfn-acqpolicy/models and verified there.
- Next: `eval_pfn_large` and `eval_alpha_large` as sanity sweeps on ulysses (detached, CPU), then compare
  with the original eval_pfn_large artifacts.

### 2026-10-21 15:15 — reproduction checks done (52bf85a)

- eval_pfn_large: the laptop run (the original's machine and torch) is **bit-identical** to pfn-acqpolicy's
  run c091bb58 (30,720 per-function rows). ulysses differs at the near-tie level (summary ≤ 5e-5). Log
  entry §1, notebook 03.
- eval_alpha_large: all 24 gate criteria pass with the original values; agreement and gains match notebook 09.
  Log entry §1, notebook 04.
- Notebooks 01 (BNN prior) and 02 (MF prior) are written and executed. I checked every observation
  against the figures and corrected two that the figures contradicted (01: "no constant functions";
  02: "monotone curves").
- Found and fixed along the way:
  - template v0.3.2/v0.3.3: pre-commit 4.6.1 needs git ≥ 2.31; just ran recipes with dash
    (''); remote-ps matched itself; notebook cell ids; default_stages;
  - here: the density tables were too large to commit (float16, coarser grid).

### 2026-10-21 14:25 — correction of the two entries above; TabPFN pilot scheduled

- **Correction:** the two entries above carry wrong times (14:30 and 15:15 were written without reading
  the clock). The reproduction checks were launched at 13:49 (sweep ids `*_134915`, `*_134916`) and
  finished around 14:10. Their content stands.
- Mandate (Tim, 14:15): train TabPFN on the BNN prior tonight on ulysses. Issue #1, branch
  `exp/1-tabpfn-bnn`.
- Timing probe on ulysses (bf16, batch 64, n_train ≤ 100, 256 test points): d_model 128/6 layers
  ≈ 0.20 s/step; 192/8 ≈ 0.39 s/step; 256/8 runs out of memory. Chosen: 192/8, 32 thinking rows. Cost:
  one night, ~11.5 GPU-h, with the cosine schedule fitted to the 07:30 deadline.
- Template v0.4.0 adds `--start-at` (plan and freeze now, start later), used for this launch.

### 2026-10-21 20:12 — TabPFN pilot start check: not verifiable (ulysses unreachable)

Scheduled check of `runs/tabpfn_bnn/pilot_20261021-142330` (planned start 20:00, detached `--start-at`).
`just remote-ps` and ssh both time out during the banner exchange. The jump host
`ssh2.ai.uni-hannover.de:22` has refused connections from the laptop since about 18:40, while other
internet works, so I couldn't see whether the run started. The run doesn't need a connection (it was
planned and frozen at 14:23). Not relaunched. Next: check queue.log and 0/stdout.log once the gateway answers.

### 2026-10-22 09:50 — TabPFN pilot: started and finished (69003e1)

ulysses reachable again at 09:48. `runs/tabpfn_bnn/pilot_20261021-142330/queue.log` (read over ssh):
"waiting until 2026-10-21 20:00:00", then "member 0: DONE (rc=0)" at 2026-10-22 06:36:34, before the
07:30 deadline. `0/stdout.log`: "372 ms/step: n_steps set to 100115"; last step 100114 (38191 s),
"saved checkpoint to .../0/checkpoint.pt". `just remote-ps`: nothing running; GPU idle. This corrects the
20:12 entry (not verifiable then). Not yet pulled or evaluated.

### 2026-10-22 11:05 — TabPFN pilot checked and registered as `tabpfn_bnn_pilot`

Checked the run in depth over ssh and after `just pull tabpfn_bnn`: run.json status DONE, restarts 0,
no NaN/inf in stdout.log, validation NLL flat over the last 10k steps (log §1). One allocator OOM warning
at 20:00:08, recovered. Copied `0/checkpoint.pt` to `checkpoints/tabpfn_bnn_pilot.pt` on ulysses and the
laptop; `sha256sum` identical on both (d4141d53…). Provenance read from the checkpoint itself (sweep_id,
git_commit 6567285) and MLflow (`just mlflow-sync`; run 315b763c…). Golden outputs computed once and
pinned; `tests/unit/test_checkpoints.py` 8 passed. Snapshot `results/tabpfn_bnn/pilot_20261021-142330`.
v0.2.0. Evaluation against pfn_large not run yet.

### 2026-11-10 12:30 — Issue #3 (noisy two-headed PFN): mandate

Mandate (Tim, 2026-11-10): build the noise PFN of the "learned acquisition policies on a PFN surrogate"
problem statement here in pfn-repro (issue #3; cite Decoupled PFNs, arXiv:2605.06413), the selector
work in anytime-acquisition. Report intermediate results with executed notebooks. Allowed launches: local
CPU scratch/sanity runs, then scratch timing probes and one detached pilot sweep per experiment on ulysses
(after `just remote-ps` shows it idle). Branch `exp/3-noisy-bnn-pfn` (worktree `../pfn-repro-noisy`, so the
`exp/4-pfn-mf` checkout stays untouched).

### 2026-11-10 13:00 — noisy_pfn: code (fbf6bdb), timing probe, pilot launched (118adaa)

- Code committed at fbf6bdb: `NoisyBNNPrior`, `TwoHeadPFN`, `NoisyPFNTrainer`, `train_noisy_pfn`,
  `eval_noisy_pfn`; 18 new unit tests pass, lint/pyright clean; notebook descriptions 06 / 07 (GO/NO-GO)
  written before any run. Latent ECDF assets for d = 2, 4, 8 fitted on CPU (seed 12345) and committed.
- Timing probe on ulysses (scratch, d = 8, batch 64, bf16): 0.23 s/step (400 steps in 91 s); GPU was idle.
- Launched `just remote sweep detached pilot experiment=noisy_pfn task.x_dim=2,4,8` →
  `runs/noisy_pfn/pilot_20261110-115759` (40k steps per member, members in sequence, ~2.6 h each).
  Verified with `just remote-ps`: launcher pid 1728560 and member 0 (d = 2) running, step 0 logged.
- In parallel: a local `sanity` run (CPU, small model) to test the eval chain and notebook 07 end to end.

### 2026-11-10 12:20 — Sanity runs done (95ca98e); push blocked by the pre-push hook in a worktree

- Sanity: `noisy_pfn` sanity_20261110-115538 and `eval_noisy_pfn` sanity_20261110-120518 (snapshots committed);
  the eval found the variance-based noise estimate tail-dominated (fixed at 3206226, see the log entry).
- `git push` from the worktree ran the pre-push hook (full pytest). Inside a worktree the hook's git
  environment leaks into the template tests' temporary repos: 14 errors in `tests/template/test_codesync.py`
  / `test_provenance.py`, and those tests wrote into the *shared* `.git`: `core.bare = true` and a
  `[user] test <test@example.com>` section in `.git/config`, plus an emptied worktree index. Repaired at
  12:18: `core.bare = false`, the injected `[user]` section removed (damaged copy kept in the session
  scratchpad), worktree index rebuilt from HEAD (`git reset`, no files touched). Verified: the main checkout
  is back on `exp/4-pfn-mf` with only its two earlier local edits; refs, tags and commit authors intact.
  The same suite passes outside the hook (105 passed, 4 skipped). Branch not pushed yet (needs Tim's call
  on bypassing the hook); template fix: run the template tests' git calls with GIT_DIR / GIT_INDEX_FILE /
  GIT_WORK_TREE removed from the environment.

### 2026-11-10 14:55 — d = 2 pilot eval: INCONCLUSIVE; probe bug found and fixed for d = 4 / 8

- `eval_noisy_pfn` pilot_20261110-142918 on the d = 2 checkpoint. Registered verdict INCONCLUSIVE:
  calibration passes, all identifiability gates fail.
- The registered probe collapses to the majority class (unweighted logistic). With class weights,
  noise detection is clear at low SNR. Hetero vs homo stays at chance.
- Fix committed before the d = 4 / 8 evals; gate thresholds unchanged.
- Notebook 07 executed with a post-hoc section, a verdict and next steps. Stage 1 stays gated.

### 2026-11-10 17:50 — d = 4 pilot eval: INCONCLUSIVE, same picture as d = 2; run-summary bug fixed

- `eval_noisy_pfn` pilot_20261110-171716 on the d = 4 checkpoint. Calibration in band; overcoverage
  smaller than at d = 2 (consistent with bin resolution); identifiability gates fail.
- Run summaries logged the oracle ceilings over the model's probe values (tables unaffected). Fixed and
  tested (f0c0caf).
- `noisy_pfn_diag` control member evaluated: matches the pilot within 0.014 on coverage. One flag, on
  hetero vs homo (0.043 on one split), is split noise: 0.491 vs 0.496 over 12 random splits.

### 2026-11-10 23:15 — d = 8 eval, noisy_pfn_diag read (H1 NO-GO, H2 INCONCLUSIVE), noisy_pfn_long launched

- **d = 8 eval.** The first run (pilot_20261110-202805) FAILED: the oracle residual regression hit a singular
  float32 solve. Fixed in 761a5de (float64 minimum-norm least squares), with a regression test that fails
  before the fix. The rerun pilot_20261110-210323 is DONE: calibration in band, the same picture as d = 4,
  and noise-profile tracking gone above d = 2. Notebook 07 updated.
- **noisy_pfn_diag**, all 4 members evaluated, notebook 08:
  - control passes;
  - **H1 NO-GO.** 2000 bins change nothing. The widths are identical, so the overcoverage is
    underconfidence in the high-information corner, not resolution. Notebook 07's diagnosis is corrected.
  - **H2 INCONCLUSIVE.** The model is within 0.02 of a context-only ceiling (plug-in and leave-one-out
    residual probes). The registered oracle_f reference needs the true f.
- **noisy_pfn_long** pre-registered (notebook 10) and launched on ulysses, testing the two candidates the diag
  description named: 120k steps and fp32.
- Decisions for Tim are listed in notebook 08's reading. Stage 1 stays gated.

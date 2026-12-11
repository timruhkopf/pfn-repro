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

### 2026-12-07 14:15 — Mandate (autonomous): fold-in operator pilot (issue #9)

Mandate (Tim, 2026-12-07 ~14:15): from the design notes "Fold-in operators for PFNs" (now
`docs/design/foldin_operator.md`), create a branch and run the experiments on ulysses; results by the morning of
2026-12-08. Scope I chose: E0 (single memory, the design's go/no-go) and E1 (fixed-point encoder diagnostics), as
pilot-stage runs on the RFF GP prior (#7). E2 (joints vs the causal buffer) and E3 (batch BO, KG, lookahead) need
more machinery than fits one night and are out of scope. Allowed launches: scratch calibration on ulysses, the five
`foldin` training pilots and the `eval_foldin` pilot, only on an idle GPU.

### 2026-12-07 14:57 — Code, descriptions, driver launched (a624142, c495082)

- Branch `exp/9-foldin-operator` off `exp/7-rff-gp-prior`; worktree `../pfn-repro-foldin`.
- Code (a624142): `experimental/foldin.py` (EncDecPFN, FixedPointPFN, FoldinTrainer), `tasks/eval_foldin.py`, and
  `loss`/`log_extra` hooks in the trainer plus `task.trainer_cls` in train_pfn. Verified: the unit test shows
  `EncDecPFN(read="per_layer")` with the PFN's weights reproduces the frozen PFN exactly; lint and pyright are
  clean; `just test` 101 passed, 4 skipped; CPU smoke runs of all four variants and of `eval_foldin` produce every
  table.
- Notebooks 06 (training) and 07 (evaluation: question, GO/NO-GO for E0 and E1) were written before any run.
- ulysses was busy with the xstar lanes (`~/xstar_lanes.sh`, PID 2530368, their ETA 19:00-20:00; 3 parallel runs OOMed on
  12-06), so nothing shares the GPU. Driver `scripts/foldin_overnight.sh` (c495082), started 14:56 as PID 2535479,
  log `~/foldin_overnight.log`. Steps: wait for that PID and an empty GPU; calibrate; one n_steps for all five runs
  to finish before the 05:45 deadline; five detached pilot sweeps in parallel; then the eval pilot. Verified:
  the driver is alive and waiting (log line 14:56:49).

### 2026-12-07 19:55 — First launch failed on a config key; fixed and relaunched (dfbc10c)

- 19:36: the GPU became idle and calibration ran. Then all five training sweeps (`runs/foldin/pilot_20261207-1936{09,11,14,16,19}`)
  ended MISSING (rc=1): `task.trainer.deadline` was not declared in the struct config. The driver waits for
  DONE/FAILED, so it would have hung. Nothing trained, and these sweeps are not used.
- Fix (dfbc10c): `deadline: null` in `experiment/foldin.yaml`. The driver now runs the calibration with the same
  deadline override as the launches, and treats an exited queue process as finished. The Direction D session was told
  before the relaunch and holds the GPU until the new log ends with "eval DONE/FAILED; all done".
- Killed driver PID 2535479 (exact PID). The old log is `~/foldin_overnight.log.1`. The new driver is PID 2542520.
  Calibration (alone): pfn 0.023 s/step, fixedpoint 0.077 s/step. n_steps = 167000 for all five. Sweeps:
  `pilot_20261207-194224` (pfn), `-194227` (pfn_s1), `-194229` (encdec_tied), `-194232` (encdec_untied),
  `-194234` (fixedpoint).
- Verified at 19:53: all five are training with finite NLL (pfn step 6000, nll -3.02; fixedpoint step 2500,
  foldin/nll_cold -2.03, nll_warm -2.03, kl 0.001, res_cold 0.005, res_warm 0.04, from `tracking/metrics.jsonl`).
  GPU at 100%, 10.8 GB.
- ETA, from the concurrent rates (about 0.1 s/step for the 6-layer runs, 0.24 for fixedpoint): the 6-layer runs finish
  around 00:30. Fixedpoint then runs alone and finishes around 02:45. Eval finishes around 03:00-03:30. The 05:45
  deadline stop is a backstop.

### 2026-12-08 02:40 — Results, E0 and E1 inconclusive (deliverables and open questions)

- Driver: the five training sweeps finished DONE at 02:23 (all at step 166 999). The eval sweep
  `eval_foldin/pilot_20261208-022338` finished DONE at 02:26 (1/1; 0 failed / started / missing). The GPU was free
  at 02:26 and the Direction D session's handoff condition was met.
- Snapshots: `results/eval_foldin/pilot_20261208-022338` and `results/foldin/pilot_20261207-1942{24,27,29}`,
  `-19423{2,4}`. Notebooks 06 and 07 were executed against them. Log entries §1 are written. The snapshot table
  `e1_warm.parquet` (6.4 MB) is not committed because it is over the 2 MB hook limit (see the eval entry §1).
- Results (snapshot `results/eval_foldin/pilot_20261208-022338`):
  - **E0 INCONCLUSIVE.** Δ(encdec_tied − pfn) = +0.051 [+0.042, +0.061] vs δ = 0.05, and the seed null
    Δ(pfn_s1 − pfn) = +0.049 [+0.042, +0.057].
  - **E1 INCONCLUSIVE.** (a) median residual 7.9e-7, (b) warm < cold at every n_old, and (c) drift 3.4e-4 /
    order 5.6e-4 all pass. (d) fixedpoint@K32 − encdec_untied = +0.185 [+0.176, +0.194] fails.
- Not done: `just decide runs/eval_foldin/pilot_20261208-022338 INCONCLUSIVE "<reason>"` was blocked by the
  session's permission check, so it is left to the user. The proposed reason is in the morning report.
- Open questions:
  - Are 3 seeds per arm enough to resolve E0?
  - Is the E1(d) gap due to training on transients (the training residual rose to 0.17), or due to the capacity of
    one shared block?
  - E2 and E3 were not started (out of scope for the night).

### 2026-12-08 09:50 — Mandate 2: loop encoder alone, capacity, zero-shot fold-in (notebook 08)

- From the user (2026-12-08):
  - evaluate the loop encoder + cross-attention decoder alone, in NLL and KL to the PFN, before any fold-in
    training;
  - attack E1(d), including a capacity ablation with 1, 2 and 3 blocks per loop;
  - run it on ulysses;
  - keep the cold/warm design and the chaining experiment;
  - plan the fold-in ablation (plain append vs a learned novelty marker vs two-way cross-attention) on top;
  - always track the residual;
  - compare on outputs, not hidden states.
- Log `2026-12-07_eval-foldin` §1 was rewritten with the architectures, the comparisons and the conclusions.
  Surprise / contraction numbers were added from `e1_warm` / `e1_cold` of snapshot
  `results/eval_foldin/pilot_20261208-022338`.
- Code:
  - `FixedPointPFN(n_loop_layers)`;
  - `FoldinTrainer(fold_in=False)`, cold solves only;
  - eval_foldin gains KL(ref ‖ model) on outputs (`kl_ref`), belief shift, loops-to-tol per unit, per-model E1
    tables, and e0/warm k grids;
  - surrogate `loopenc`, experiment `eval_loopenc`, notebook 08 description (pre-registered), driver
    `scripts/loopenc_driver.sh`.
- Allowed launches: four `foldin` pilot sweeps (loop1, loop1_short, loop2, loop3) plus one `eval_loopenc` pilot,
  on ulysses when it is idle.

### 2026-12-08 10:00 — Loop-encoder arms launched (d3f1c6d on ulysses)

- Driver `~/loopenc_driver.sh` (PID 2560803), log `~/loopenc_driver.log`. The Direction D session holds off the GPU
  until "all done".
- Calibration, each arm alone (s/step): loop1 0.067, loop1_short 0.037, loop2 0.110, loop3 0.157. The eval sanity
  check passed. n_steps = 155 000 for every arm (the references have 167k; noted in notebook 08's limits).
- Sweeps:
  - `foldin/pilot_20261208-095449` (loop1)
  - `-095452` (loop1_short)
  - `-095454` (loop2)
  - `-095457` (loop3)
- Verified at 09:59: all four are training with finite NLL. Training residual after K_cold loops: loop1 0.002,
  loop1_short 0.18, loop2 0.07, loop3 0.05 (step ≤ 2500, `tracking/metrics.jsonl`).
- ETA, from the concurrent rates (0.09–0.25 s/step): training finishes ~18:00–19:00 and the eval ~19:00–20:00.
  The deadline stop is 2026-12-09T06:30.

## 2026-12-08 11:20 — Focus A + B (coherence, certificate) implemented and chained

Commits: 04d77d4, the design notes ("Assessment after the pilot": A–D, merging, forgetting, where filters pay off,
focus A + B, the paper check) and fc1dd1a, the code and the pre-registrations.

New:
- `MartingaleTrainer` / `MartingaleMixin`: an output-space loss, the unbiased split-half Cramer distance between the
  predictive and the mean of its one-step updates. It applies to PFN re-runs and to fold-ins.
- `tasks/eval_coherence.py`: four tests (gap, drift, x* by predictive resampling, certificate). The null for all of
  them is the exact GP with each draw's true hyperparameters.
- Experiment `foldin_mart`.
- Notebooks 09 and 10: descriptions and GO/NO-GO written before any run.

Verified locally:
- 108 tests passed, 4 skipped; ruff and pyright are clean.
- CPU smoke runs of eval_coherence (`runs/_scratch/eval_coherence/20261208-111213` and later) and of a 20-step
  foldin_mart fine-tune from the pilot pfn.
- CPU probe of the pilot models (scratch only, not reportable): the Cramer gap is ~1e-4 at n = 5 and ~1e-5 at n ≥ 20
  for pfn, pfn_s1 and fixedpoint alike.

Launched: `scripts/coherence_driver.sh`, PID 2563951 on ulysses, log `~/coherence_driver.log`. It waits for the
loop-encoder driver's "all done", then runs:
1. an eval_coherence pilot on the references plus the DONE Phase-1 arms;
2. foldin_mart for lam_mart ∈ {0, 1e3, 1e4} from the pilot pfn;
3. an eval_coherence pilot on the fine-tunes.

The Direction D session agreed to this chain.

Code on ulysses was synced to fc1dd1a while Phase 1 was training (its members run from frozen worktrees). The Phase-1
eval sweep will therefore record fc1dd1a. ETA: "all done" ~23:00–24:00. The loop-encoder fine-tunes wait for
notebook 08's choice of arm.

## 2026-12-08 18:45 — Phase 1 evaluated (GO, loop2); coherence chain relaunched after a config fix

- **Phase 1.** Eval sweep `eval_loopenc/pilot_20261208-180401`, snapshot committed, notebook 08 executed. The
  verdict is GO with loop2: Δ vs encdec_untied −0.129 [−0.139, −0.119], residual(K=128, n=50) 7.6e-4.
  - loop1 matches encdec_untied (+0.009) but its residual of 1.9e-3 misses convergence.
  - The pilot gap was the transient training regime (+0.195).
  - The arms trained to convergence contract slowly: drift KL at K_warm = 8 is 0.13 for loop2.
  - Log entries: eval-loopenc §1 and foldin §2. `decide` is left to the user.
- **Coherence driver.** The first launch (PID 2563951) failed its sanity check at 18:18. Hydra cannot add keys to a
  populated struct dict, so `task.checkpoints={..., loop1: ...}` was rejected.
  - Fix in 4e80a57: checkpoints and seed_partner default to null and are set at launch.
  - Relaunched at 18:31 (PID 2573418, `~/coherence_driver2.log`). Sanity ok. Running: EVAL1
    `eval_coherence/pilot_20261208-183215` and the foldin_mart sweeps `-183218` (λ=0), `-183220` (λ=1e3) and
    `-183223` (λ=1e4).

## 2026-12-08 20:10 — Focus A + B results: coherent already, the martingale loss backfires, certificate fails

- **Evals.**
  - EVAL1 `eval_coherence/pilot_20261208-183215` and EVAL2 `-194025`.
  - Fine-tunes `foldin_mart/pilot_20261208-1832{18,20,23}`.
  - All DONE, snapshotted, notebooks 09/10 executed. Logs: eval-coherence §1, foldin-mart §1.
- **A.** All models are COHERENT at n ∈ {1, 5}: the excess Cramer is ~2% of an update; the bar is 10%.
  - The relative deficiency grows to ~20–26% at n ≥ 20.
  - The EPIG bias excess (0.02–0.05 nats) is comparable to the MI at n ≥ 20.
  - Drift is 2–3× the oracle's.
  - x* is INFORMATIVE (+0.31 [+0.18, +0.44] over independent marginals) but far from the oracle (TV 0.35 vs 0.05).
- **Martingale fine-tune (PFN): NO-GO.** Cramer +122% / +398% and NLL +0.09 / +1.15 nats at λ = 1e3 / 1e4.
  - Likely cause: a semi-gradient with a moving target (not tested).
  - The loop2 martingale arm was not launched.
- **B. Certificate:** fixedpoint INCONCLUSIVE (loops, median Spearman 0.15), loop2 NO-GO (0.07), seed-ensemble JS
  0.29. B is dropped in its current form.
- GPU is idle since 19:42. `decide` for eval_loopenc, eval_coherence and foldin_mart is left to the user.

## 2026-12-09 10:25 — Fold-mode ablation on loop2 launched (user request; martingale loss dropped)

- Launched at b2a032f: `scripts/foldmode_driver.sh` (PID 2610704, `~/foldmode_driver.log`).
- Arms: `foldmode/pilot_20261209-101635` (append), `-101637` (belief), `-101640` (twoway), `-101643` (cold control).
  Each is 20k steps from loop2 with fold-in terms; the control is cold-only.
- eval_foldmode follows automatically. Notebooks 11 and 12 were pre-registered before launch.
- Verified locally: 30-step CPU smoke runs of all four arms; a tiny CPU eval_foldmode on the smoke checkpoints.
- Rates: about 0.36 s/step for the fold-in arms and 0.18 for the control, all running concurrently. ETA all done
  ~12:30–13:00. The deadline stop is set for 18:00.
- The Direction D session was informed.

## 2026-12-09 12:45 — Solver/locality probes and fold-mode ablation evaluated; design changed to contraction first

- **Design** (a6aead8, user decision): a simplified looped architecture trained from scratch.
  - One stack with evidence, pending and query tokens and a linear readout.
  - Readout at early loop counts; residual stopping.
  - No distillation and no damping changes. The martingale loss is dropped.
- **eval_solver** (`pilot_20261209-115236`, notebook 13, log §1):
  - No model beats the PFN at ≤ 12 block applications.
  - Anderson is not useful (10% saving).
  - Residual stopping is viable at 1e-2.
  - Surprise tracks the warm loop count (0.77–0.95) above a floor set by the contraction rate.
  - Fast-contracting maps update locally.
  - The converged-trained arms show solver overfitting (about 0.02 nats).
- **eval_foldmode** (`pilot_20261209-120916`, notebook 12, log §1): NO-GO. The fold-in terms cut drift from 0.13 to
  0.02 and the KL after 1 warm loop from 2.6 to 0.1, but plateau at a drift of 0.02 and cost 0.05 nats. belief does
  not help; twoway diverges sequentially.
- GPU idle since 12:23. `decide` for eval_solver, foldmode and eval_foldmode is left to the user.

## 2026-12-09 13:40 — Contraction first: C1/C2 implemented and launched

- **User decisions:**
  - L = 2 blocks per loop, d_model 128.
  - An implicit marker, `resbias`: each key's attention is biased by that token's last relative change; it is
    self-erasing at the fixed point. The `flag` arm is dropped.
- **Code** (56bfad4, 2d84f00, 0fd0f12):
  - `experimental/contract.py`: LoopedPFN (no decoder, read-only queries, linear head) and ContractTrainer
    (multi-K readout);
  - `tasks/eval_contract.py`;
  - tests: the fixed point is invariant under the bias, warm = cold.
- **Pre-registered:** notebooks 14 (training) and 15 (C1/C2 decision rules, contraction-first GO).
- **Launched** 13:36 on ulysses (three concurrent pilot sweeps `contract/pilot_20261209-1336{12,14,17}`: final,
  multik, multik_resbias). ETA about 04:00 on 2026-12-10; deadline 08:00. Direction D informed.

## 2026-12-09 17:40 — Provisional look at the 20k-step checkpoints (not pre-registered; scratch)

- **What ran:** a reduced eval_contract on CPU locally (16 functions, coarser grids). Output in
  `runs/_scratch/evc_ck20k` (scratch, untracked; checkpoints in `runs/contract_ck20k/`).
- **Provisional result:** multi-K roughly halves warm fold-in cost and drift; residual bias shows no speed benefit
  yet.
- **Found:** the reference pfn trained for 167k steps, not 100k. Correction in the contract log; at matched steps the
  arms' validation NLL equals the pfn's.
- The training sweeps continue; ETA about 04:30–05:00.

## 2026-12-10 08:50 — C1/C2 evaluated (notebook 15): INCONCLUSIVE, query-side solver overfitting found

- `eval_contract/pilot_20261210-042300` (snapshot, notebook 15, log §1). The mechanical verdict is INCONCLUSIVE:
  the seed null of 0.063 is above 0.05.
- All arms are 0.3–0.45 nats worse with converged (32) query loops than with 8. Their query solve overfits the
  trained K_q of 8–16, which confounds nll_conv, C_ctx and the accuracy Δs.
- **Robust:**
  - multi-K cuts the warm floor from 18 to 11 loops and the KL after 1 warm loop from 1.9 to 0.04;
  - drift is 10–20× lower at a fixed number of warm loops;
  - resbias improves only the first warm loop.
- GPU free since 04:36; Direction D informed.

## 2026-12-10 09:40 — Scratch probe: what do context tokens hold? (`scripts/probe_tokens.py`, run on ulysses at 2d84f00..0fd0f12 code)

- **Setup.**
  - 2-hidden-layer MLP probes on context-token states.
  - Probe sets: 4 d × 12 batches × 64 functions, n ∈ {10, 50}, prior seed 777 000. Test: seed 888 000.
  - Models: pfn and multik (`contract/pilot_20261209-133614`).
- **Own location x_i:** R² ≥ 0.98 at every stage of multik, and in the pfn up to layer 3.
  - The pfn's output after its last layer (read by no query) drops to 0.88 at d = 4.
- **Own posterior predictive at x_i** (the model's own query readout), KL(own ‖ probe). KL(own ‖ uniform) is 4.1–4.4.

| state | pfn | multik |
|---|---|---|
| input embedding | 0.77 | 0.81 |
| pfn layer 3 | 0.54 | — |
| multik after 4 loops | — | 0.58 |
| final | 1.25 (pfn, unread output) | 0.54 |

## 2026-12-10 10:45 — Scratch: loop diagnostics and probe v2 (`scripts/loop_diagnostics.py`, `scripts/probe_tokens_y.py`)

- **Query rollout** (converged context, n = 50, NLL by query loops 4 / 8 / 12 / 16 / 32; pfn −4.69):

| model | 4 | 8 | 12 | 16 | 32 |
|---|---|---|---|---|---|
| final | −1.91 | −4.56 | −4.76 | −4.77 | −3.98 |
| multik | −4.30 | −4.42 | −4.44 | −4.41 | −4.19 |

- **Warm n_old 49, natural points:**
  - 68% of the queries barely need to change (shift < 1e-3). For multik they are within 0.04 nats of the target
    after 1 loop and 0.01 after 2.
  - The 2% of queries with shift > 0.1 need about 8–16 loops.
  - The per-token maximum residual is the new token's own residual for all 32 loops.
- **Probe v2:**
  - y_i decodes from converged tokens with RMSE 0.008–0.01 (0.002–0.003 from the input).
  - The model's own predictive at its data points: NLL −4.88 (pfn), −4.48 (multik). The bar resolution floor is
    −6.91 (noise-free prior).

## 2026-12-10 11:20 — Exploratory notebook 16 (loop dynamics of the C1/C2 arms)

- `notebooks/16_2026-12-10_loop_dynamics.ipynb`: computed on CPU from the contract checkpoints (16 functions per d);
  not pre-registered.
- Findings (its "Reading" cell):
  - **Predictive-based stopping tracks surprise.** multik, n_old 49: 7.5 → 32 loops from natural to q0.999 points,
    while the residual needs 10–15 at any surprise.
  - **Damping cannot be raised at inference.** At α ≥ 0.7 the solve diverges: the trained f is not a contraction
    on its own.
  - **The warm start matters a great deal.** KL after 1 loop: 0.07 warm vs 2.7 cold.
  - **Belief and injection starts are worse zero-shot.**
  - **Calibration defect:** a surprising neighbour broadens the predictive at a noise-free data point.

## 2026-12-10 14:00 — Round 2 prepared (`fastfold`, `eval_fastfold`, notebooks 17 and 18)

- Asked by the user: prepare the next round from notebook 16 and run it once the GPU is free.
- Defaults I chose (the user had not decided): queries at a fixed depth of 3 loops (the pfn's 6 layers per query);
  a nested ladder F0 (fixed depth) → F1 (+ learned α) → F2 (+ learned start g(e, belief)); 100k steps, seed 0.
- Model: `LoopedPFN(query_depth, alpha_learn, start)`; defaults reproduce the C1/C2 models, so their checkpoints
  load unchanged.
- Eval: `coldpc` table, per-token-max residual and predictive-change stopping rules in `eval_contract`.
- Pre-registered in notebooks 17 and 18; CPU checks in `2026-12-10_fastfold` §1. Launch is left to
  `scripts/fastfold_driver.sh`, which waits for an idle GPU on ulysses (another session's job is on it).
- Driver started on ulysses 14:01 (PID 2647248, `~/fastfold_driver.log`), code c2ddd43; waiting for the other
  session's GPU jobs. The other session was told.

## 2026-12-11 11:00 — Fold-in avenue closed (user decision); round 2 stopped

- **Stopped:** the user asked to close the avenue. The driver (PID 2647248) and the three round-2 arms with their
  sweep executors were killed by PID, at steps 87 000 / 84 500 / 86 000. The GPU on ulysses is free.
- **Kept:** the step-80 000 checkpoints and tracking logs, copied to the foldin worktree's `runs/fastfold/...`.
  eval_fastfold was not run.
- **New baseline:** recomputed from `results/eval_contract/pilot_20261210-042300` (`warm__multik`), the
  no-update baseline shows the first warm loop is worse than not updating in 95% of natural fold-ins at
  n_old 49.
- **Recorded:** conclusions in `docs/design/foldin_operator.md` "Outcome"; `2026-12-10_fastfold` §2 and
  `2026-12-10_eval-fastfold` §2.
- **Open:** the `just decide` verdicts for the open sweeps are the user's.

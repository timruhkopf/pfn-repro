# Fold-in operators for PFNs: design notes

> **Status (2026-12-11): closed.** The avenue is not continued. What we learned: "Outcome" at the end of this
> document.

Dec 7, 2026 · @Tim

## Problem: a standard PFN has no single decodable context state

A fold-in operator U: (H\_D, z) → H\_{D∪{z}} needs a target state that holds everything a query needs. A standard PFN does not have one.

- In each layer l, context tokens attend to each other, and query tokens attend to the context tokens of that same layer. Queries therefore read the context layer by layer, not at the end.
- The loss sits only on the query outputs of the last layer. The context tokens' last-layer outputs H^L\_D are read by nothing and receive no gradient. Nothing forces them to be informative.
- The real representation of D is the whole stack of per-layer keys and values, (K^l, V^l) for l = 1…L. It is a per-layer cache, not one state.

Two consequences follow. Targeting H^L of F(D∪{z}) means targeting an untrained quantity. Targeting the whole stack means L states per point, and representations are not unique: any invertible re-mixing that later layers undo gives the same predictions.

The fix is to change how the PFN is built and trained, so that one memory is sufficient for every query by construction, and to define the fold-in target in output space (next sections).

## Architecture: encoder–decoder with one memory

Split the PFN into an encoder that only sees the context and a decoder that only reads the encoder's final output. The encoder's final output M\_D then is, by construction, everything any query can use.

1. **Encoder.** Context tokens e\_i = embed(x\_i, y\_i) pass through context-only self-attention. Its final output is the memory M\_D, one vector per context point.
2. **Decoder.** A query token q = embed(x\_q) runs its own stack (or loop) of layers. Each layer cross-attends to the same M\_D and has its own MLP. There is no query–query attention, so queries stay independent.
3. **Head.** A bar-distribution readout on the decoder output, as in a standard PFN.

Why this answers the decodability question: the loss on query predictions flows back only through M\_D. Any information about D that queries need has to be in M\_D, so M\_D is trained to be a sufficient memory for the prior's predictive. This is the natural fold-in target, defined up to what the decoder can tell apart.

What it costs: queries lose the per-layer view of the context. The first experiment is whether an encoder–decoder PFN matches a standard PFN at equal compute. The causal autoregressive buffer paper ([Hassan et al. 2025](https://doi.org/10.48550/arXiv.2510.09477)) also encodes the context once and caches it, but on the standard architecture. Whether one final memory loses accuracy against per-layer reading is untested.

&#91;embedded content: encoder–decoder PFN with a fixed-point memory and fold-in\]

The encoder loop solves for the memory once; a new observation re-enters the same loop from the old solution; queries only ever read the cached memory.

## Fixed-point encoder: fold-in as warm-started root finding

If the encoder is a contracting loop, the memory is the unique solution of an equation that depends only on the set D. Folding in a point then means re-solving that equation from a good first guess, and consistency and order-independence come for free.

### Step 1: the encoder as an equation, not a stack

Take one weight-tied block Φ (context self-attention plus MLP). It sees the current states h (one per context point) and the raw embeddings e, re-injected every loop. One loop is:

```latex
h^{k+1} = T_e(h^k) = h^k + \alpha\,\Phi(h^k, e)
```

The memory is the state where further loops change nothing, the fixed point h\* with Φ(h\*, e) = 0. Write M\_D = h\*(D).

### Step 2: contraction makes the fixed point unique

Suppose T\_e shrinks distances: ‖T\_e(a) − T\_e(b)‖ ≤ ρ‖a − b‖ with ρ < 1. Then there is exactly one fixed point, and iterating from any start reaches it geometrically:

```latex
\lVert h^{k} - h^{*} \rVert \le \rho^{k}\, \lVert h^{0} - h^{*} \rVert
```

The start only changes how many loops you need, never where you end up.

### Step 3: the fixed point depends only on the set

Φ is permutation-equivariant and e is the set of embeddings. So h\*(D) is a function of the set D alone, not of the order points arrived in or of the starting state.

### Step 4: fold-in is the same equation, started close to its solution

Adding z = (x, y) gives a new equation with n + 1 tokens. Its unique solution h\*(D ∪ {z}) is the target. Start from the old solution with the new token appended and iterate:

```latex
h^{0} = [\,h^{*}(D)\,;\; e_z\,] \;\longrightarrow\; h^{*}(D \cup \{z\})
```

The old points' states need only small corrections, so the initial error is small and few loops suffice. There is no separate operator U to learn: U is Φ iterated from a good guess.

### What you get for free at convergence

- **Consistency.** Fold-in and cold start reach the same h\*(D ∪ {z}).
- **Exchangeability.** Insertion order cannot matter, because the solution depends only on the set.
- **No drift.** Each fold-in re-solves the full equation, anchored to the raw embeddings, so earlier truncation errors are corrected rather than accumulated.
- **Adaptive compute.** Loops needed ≈ log(initial error) / log(1/ρ). A surprising observation moves the solution further and takes more loops, which gives a free surprise signal.

All remaining error comes from stopping early, bounded by ρ^K times the initial distance.

### Analogy: warm-started conjugate gradients

A GP posterior mean solves (K + σ²I)α = y. After a new point, you can run conjugate gradients from zero or from the old α padded with one zero. Both reach the same α; the warm start takes fewer iterations. The fixed-point encoder is the learned version of that.

### The decoder in this design

Because M\_D is frozen once solved, the decoder reads the same memory in every one of its own K\_q loops. Queries are always fresh tokens, so new locations cost one decoder pass against a cached memory. The per-iteration bar-distribution readout with geometric weights belongs here, on the decoder loops.

### What can break it

- **Contraction limits expressiveness.** ρ < 1 restricts the map; ρ near 1 converges slowly. LoopICL needed residual scaling α = 1/L to extrapolate in depth ([Balef & Eggensperger 2026](https://doi.org/10.48550/arXiv.2609.36108)).
- **Without contraction, all guarantees go.** Several fixed points, or none, bring back order dependence and hysteresis. Tying plus input injection alone do not guarantee a unique fixed point; it has to be trained for (see the failure-modes section).
- **Remedies to test:** small α, spectral normalisation of Φ, a Jacobian penalty, and monitoring the residual ‖Φ(h, e)‖ as a convergence check.
- **Per-loop cost is unchanged.** Each loop is still O(n²) over all context tokens; only the number of loops shrinks.

## Training

Train on insertion sequences from the prior, with every loss in output space, and get gradients either by truncated backpropagation or by implicit differentiation.

### Losses

1. **Predictive NLL.** Bar-distribution NLL of held-out query points, decoded from the memory after each insertion. With the per-iteration readout, apply it at every decoder loop with geometric weights.
2. **Output-space consistency.** On the same query points, the KL between predictions decoded from a warm, K\_warm-loop fold-in and from a cold, fully converged solve of the same set. It penalises stopping early, not representations that differ.
3. **Order check (optional).** Insert the same set in two orders and penalise the KL between their predictions. At an exact fixed point it is zero; in training it measures how far from convergence K\_warm leaves you.
4. **Residual monitor.** Log ‖Φ(h, e)‖ at the end of each solve. It is the direct check of convergence and of contraction.

```latex
\mathcal{L} = \sum_t \Big[ -\log q\big(y_q \mid x_q, M^{\text{warm}}_{D_t}\big) + \lambda\, \mathrm{KL}\big(q(\cdot \mid x_q, M^{\text{cold}}_{D_t}) \,\Vert\, q(\cdot \mid x_q, M^{\text{warm}}_{D_t})\big) \Big]
```

### Data

Sample f from the prior, then a sequence of points D\_1 ⊂ D\_2 ⊂ … ⊂ D\_T. Cold-solve D\_1, then insert one point (or a batch) at a time with K\_warm loops, applying the losses at every step. The sequence can be uniform or the on-policy BO-like contexts from the earlier notes.

### Gradients through many loops

- **Full backpropagation through time** keeps every loop's activations. Memory grows with the total number of loops across all insertions, which is too much for long sequences.
- **Truncated BPTT** runs the forward pass through all loops but backpropagates only through the last k. Earlier states are treated as constants (detached). Memory scales with k, not with the total; the price is that gradients ignore how early loops shaped later ones. LoopICL used a window of k = 5 in its long-context stage ([Balef & Eggensperger 2026](https://doi.org/10.48550/arXiv.2609.36108)).
- **Implicit differentiation**, as in deep equilibrium models ([Bai et al. 2019](https://doi.org/10.48550/arXiv.1909.01377), not read in full): at an exact fixed point the gradient follows from a linear system in the Jacobian of Φ, so memory is constant in the number of loops. It fits this design best, because the memory is defined as a fixed point.

For insertion sequences, a practical mix is: implicit gradients within each solve, and detaching the memory between insertions after every few steps.

## Joint predictions: fold-in versus the causal buffer

A PFN outputs marginals; the chain rule turns them into joints, and each factor needs the previous outcomes in the conditioning set. The causal autoregressive buffer already makes that cheap. Fold-in's case rests on what the buffer gives up: updating the old context, and order-invariance.

```latex
p(y_1, \dots, y_K \mid x_{1:K}, D) = \prod_{k=1}^{K} p\big(y_k \mid x_k,\, D \cup \{(x_j, y_j)\}_{j<k}\big)
```

Re-encoding D plus the earlier outcomes for every factor is the slow baseline. The buffer ([Hassan et al. 2025](https://doi.org/10.48550/arXiv.2510.09477)) encodes D once and caches it. Generated targets enter a buffer, attend to the cached context and to earlier buffered targets under a causal mask, and the cost of K steps falls from O(K(N+K)²) to O(N² + NK + K²). They report up to 20× faster joint sampling and one-pass joint density evaluation, with training that mixes set-based and buffered modes through masked attention.

| Property | Causal buffer | Fold-in (fixed point) |
| --- | --- | --- |
| Old context updated by new points | No: by design, information flows out of the cached context but never back | Yes: every context state is re-solved |
| Order-invariance of the joint | No: likelihoods depend on buffer order; the authors average over orderings | Yes, at convergence |
| Cost per added point | One new token attends to N + K | K\_warm loops over all N + K tokens |
| Joint density of K given outcomes | One pass (teacher-forced) | K sequential solves |
| State after a real observation | Merge the buffer back into the context by re-encoding | The new memory is the next BO step's context |
| Status | Published, ICLR 2026 | Proposal |

The buffer is the zero-loop limit of fold-in: freeze the old states and let only the new token attend. Fold-in adds loops that propagate the new point back into the context. That matters when one observation should change how all others are read, for example by shifting the inferred lengthscale or noise level.

This gives a clean head-to-head experiment. On a GP prior, where exact joints exist, compare buffer and fold-in on joint sample quality (energy score, or the KL to the exact Gaussian joint) against wall-clock time, and test both for order-invariance. A hybrid is the likely practical answer: buffer for many cheap within-step fantasies, fold-in to commit real observations.

## Lookahead acquisitions: what to expect

Expect modest gains. One-step lookahead such as KG and entropy search is established and worth computing exactly under the PFN. Multi-step lookahead plateaus after a few steps and suffers from model error, so it should be an experiment, not the paper's premise.

### How knowledge gradient works

KG values an observation by how much it would raise the best posterior mean, which is what you would recommend if you stopped:

```latex
\alpha_{\mathrm{KG}}(x; D) = \mathbb{E}_{y \sim p(y \mid x, D)}\big[\tau(D \cup \{(x, y)\}) - \tau(D)\big], \qquad \tau(D) = \max_{x'} \mathbb{E}[y \mid x', D]
```

It looks one step ahead, but it rewards information that changes the recommendation, not only high outcomes. The Monte Carlo estimate is nested: sample N outcomes y at x, re-condition on each, and maximise the posterior mean over M points x'. That is N·M work per candidate, inside an outer optimisation over x.

### What PFNs4BO did

PFNs4BO trains the PFN to output KG directly, with no fantasies at prediction time ([Müller et al. 2023](https://doi.org/10.48550/arXiv.2305.17535)).

1. A mode of the PFN learns the distribution of posterior means across x, and τ(D) is approximated by its upper 0.1% quantile.
2. A second mode, selected by a style embedding, is trained to predict that quantity after adding (x, y), giving KG in one forward pass.
3. KG trained better in few dimensions. On the four HPO-B search spaces with three or fewer dimensions, a coin flip between KG and EI at each step beat plain EI.
4. The authors name larger search spaces and multi-step lookahead as future work.

So PFNs4BO amortised one-step KG, in low dimensions only. It is the same strategy as α-PFN for entropy search: one network per acquisition.

### Is multi-step lookahead worth it

The literature supports caution. Lookahead depends more and more on a possibly misspecified model, and errors accumulate with depth; Yue & Kontar derive the rollout horizon from that effect ([Yue & Kontar 2019](https://doi.org/10.48550/arXiv.1911.01004), not read in full). One-shot multi-step trees made lookahead practical for GPs and report gains from a few steps that plateau beyond that ([Jiang et al. 2020](https://doi.org/10.48550/arXiv.2006.15779), not read in full).

One point favours PFNs, as a hypothesis to test. GP lookahead usually fixes hyperparameters inside fantasies, so the simulated learner never adapts. A PFN's posterior already averages over its hyperprior, so a fantasised fold-in includes hyperparameter learning. That removes one source of lookahead error. Prior misspecification remains and still compounds with depth.

### How fold-in computes it

For each candidate x: draw N fantasies y\_j, fold each into the memory with K\_warm loops, decode posterior means at M points x' against each new memory, take the max, and average. The cost is N fold-ins plus N·M cheap decoder queries per candidate, and every candidate and fantasy runs in one batch. Entropy search follows the same pattern, with an x\* head (FIBO-style) or a grid estimate of p(x\*) decoded from each fantasised memory.

The contrast with amortisation: PFNs4BO and α-PFN learn one acquisition each and add a second approximation. Fold-in computes any lookahead acquisition against the PFN's own posterior, slower per candidate, with an error you can measure as consistency against a cold solve.

## Batch BO: what caching buys and what fold-in adds

A cached memory alone speeds up every acquisition optimisation. Fold-in adds cheap, context-updating fantasies for sequential batch construction, and joint samples for Monte Carlo batch acquisitions.

### Where the time goes today

In FIBO's benchmark, PFNs4BO built batches by sequential simulation and took about 129 s per run at q = 50 on prior functions and 348 s on chemistry tasks. FIBO took about 0.13–0.17 s and GP-EI about 8–11 s ([Carvalho et al. 2025](https://doi.org/10.48550/arXiv.2505.23913)). The PFNs4BO number grows with q because it runs a full acquisition optimisation and a re-conditioning for every point in the batch. How much of that is context encoding is not reported.

### What caching alone buys

Acquisition optimisation scores many candidates against the same context. With a cached memory, each score is a decoder pass only. This needs no fold-in and helps sequential BO too, so it is the baseline any fold-in result must beat.

### What fold-in adds

1. **Cheap sequential simulation.** Pick x\_1, fantasise y\_1 (posterior mean or a sample), fold it in, pick x\_2, and so on. Each of the q steps costs K\_warm loops instead of a full re-encode, and the whole context is updated, so later picks account for earlier fantasies properly.
2. **Monte Carlo batch acquisitions.** q-EI and q-KG need joint samples at the q points. The chain rule with fold-in supplies them from a marginal-output PFN (see the joint-predictions section).
3. **Diverse Thompson batches, as a hypothesis.** FIBO draws q independent samples from p(x\* | D), which can cluster because nothing repels them. Interleaving with fantasies, sampling x\_k from p(x\* | D plus the k − 1 fantasised outcomes), would spread the batch at the cost of q fold-ins.

For plain Thompson batches FIBO is already almost free, so fold-in matters most for EI- and KG-style batches and for batch diversity.

## Implications and experiment plan

The operator's value lies in hypothetical updates, not in shaving milliseconds off sequential BO. For plain sequential BO with a cached memory it buys almost nothing at deployment.

### Implications

1. **Joint predictions from a marginal model.** The chain rule with fold-in gives sample paths and joint densities, with the context updated and order-invariance at convergence. The causal buffer is the direct competitor.
2. **Lookahead computed under the PFN's own posterior.** Any acquisition defined through hypothetical updates (KG, entropy search, q-EI, sequential batch construction, k-step trees) becomes computable without training a network per acquisition.
3. **A measurable error budget.** Consistency with a cold solve, order-invariance and the fixed-point residual are all measurable, which makes the claims falsifiable.
4. **Bayesian updating as an operator.** A fold-in is a learned, order-invariant update on representations. The loops needed to reconverge give a free surprise signal per observation.
5. **Cheap rollouts for training.** Generating BO-like contexts on thousands of prior functions becomes one fold-in per step per function, batched.

### Staged plan on a GP prior

A GP prior gives exact posteriors, exact joints and exact rank-one updates, so every stage has ground truth.

1. **E0, single memory (go/no-go).** Encoder–decoder PFN against a standard PFN at matched compute, on predictive NLL. A clear loss here ends the fixed-point route; fall back to per-layer caches.
2. **E1, fixed-point encoder.** Residual ‖Φ(h, e)‖ at the end of each solve; loops needed cold versus warm against n and against how surprising the new point is; consistency KL and order-invariance against K\_warm; drift over 100 insertions.
3. **E2, joints against the buffer.** Energy score or KL to the exact Gaussian joint, against wall-clock time, for fold-in, the causal buffer and full re-encoding. Include order-invariance of joint likelihoods.
4. **E3, payoffs.** Batch BO (sequential simulation and q-EI) against PFNs4BO and FIBO; KG and entropy search via fold-in against PFNs4BO's amortised KG and α-PFN at matched wall-clock; a small multi-step lookahead study with depth 1–4.

## Known failure modes of looped models and their fixes

Nearly every failure this design could hit has already been reported, and each has a known, cheap fix. The most important one for fold-in: weight tying plus input injection do not by themselves make the fixed point independent of the starting state, so warm-start consistency has to be trained for, not assumed.

| Failure mode | What goes wrong | Reported fixes | What it means here |
| --- | --- | --- | --- |
| Forgetting the input | Without the input at every step, predictions drift into noise as loops increase | Re-inject the input every loop ([Yang et al. 2023](https://doi.org/10.48550/arXiv.2311.12424); [Bansal et al. 2022](https://doi.org/10.48550/arXiv.2202.05826); [Fan et al. 2024](https://doi.org/10.48550/arXiv.2409.15647)) | Already in the design: raw e re-injected each loop |
| Overthinking and step counting | The block learns what to do at step k; accuracy collapses beyond the trained count | Progressive loss: start from a random iteration and train a few incremental steps (Bansal et al. 2022); random loop counts ([Geiping et al. 2025](https://doi.org/10.48550/arXiv.2502.05171); [Balef & Eggensperger 2026](https://doi.org/10.48550/arXiv.2609.36108)); residual scale 1/L (Balef & Eggensperger 2026) | Sample K\_cold and K\_warm at random, so the block cannot count loops |
| Path dependence | Different starting states reach different solutions; tying and injection are necessary but not sufficient | Mix zero and random initial states, random compute budgets, a penalty on disagreement between initialisations ([Anil et al. 2022](https://doi.org/10.48550/arXiv.2211.09961)) | This is the warm-start question itself. Train from random, zero and warm starts; report their alignment score; use disagreement as a per-query uncertainty flag |
| Orbits instead of fixed points | States settle into cycles or bounded non-stationary motion; which regime you get depends on initialisation | Consistent limit cycles still generalised (Anil et al. 2022); orbits seen at scale (Geiping et al. 2025); phase set by initialisation ([Kim 2026](https://doi.org/10.48550/arXiv.2608.26556), not read in full) | A cycling memory breaks the fold-in target. Monitor the residual; spectral normalisation rules cycles out |
| Representation collapse | Every pass raises token correlation until all states are identical | Sandwich normalisation, lower learning rate (4e-4 to 4e-5), random initial state (Geiping et al. 2025) | All context memories could collapse to one vector. Track their pairwise correlation from the first steps |
| Ignored recurrence | The block learns to discard the incoming state, so more loops change nothing | Same fixes as collapse; detected because loss was identical at 1 and 32 loops (Geiping et al. 2025) | Compare NLL at K = 1 against large K early in training |
| Unstable equilibria | Solves need more iterations as training proceeds; small architecture changes make training diverge | Jacobian norm penalty via a Hutchinson estimate; weight decay does not help; too strong a penalty costs accuracy ([Bai et al. 2021](https://doi.org/10.48550/arXiv.2106.14342)). Spectral norm on W\_Q and W\_K plus damping 0.8; without it GLUE fell from 88.4 to 37.8 ([Mathur et al. 2026](https://openreview.net/forum?id=IH0NcTKzaZ)) | Spectral norm on W\_Q, W\_K and damping in Φ; Jacobian penalty if solves slow down |
| Solver overfitting | Over-parametrised implicit models learn to compensate for the training solver's error, so extra iterations at test time stop helping; implicit gradients do not prevent it ([Ramzi et al. 2023](https://doi.org/10.48550/arXiv.2305.15042)) | Vary the solver budget in training (their stated direction) | Training only with K\_warm-truncated solves could bake in the truncation error. Mix in converged solves and check that extra loops still help |
| Halting collapse | ACT gates are unstable and sensitive to the ponder cost; learned gates can collapse to always exiting early or late | KL to a geometric prior ([Banino et al. 2021](https://doi.org/10.48550/arXiv.2107.05407)); entropy-regularised gates, then gate-only refinement ([Zhu et al. 2025](https://doi.org/10.48550/arXiv.2510.25741)); a gate trained on a frozen backbone (Balef & Eggensperger 2026); stop at maximum confidence (Fan et al. 2024) | Stop on the residual, which is natural for a fixed point. The geometric per-loop readout is the PonderNet loss without a learned gate |
| Capacity lost to tying | Looped models reason as well as deeper ones but memorise worse | Keep the first and last layers untied and loop the middle; a regulariser that pulls untied layers together ([Saunshi et al. 2025](https://doi.org/10.48550/arXiv.2502.17416)) | Keep the embedding, a small untied prelude and the decoder untied; loop only the context-inference core |
| Gains that vanish against fair baselines | Retrofitted loops paid off only at 0.8B parameters; at 4B and 9B they did not beat an identically trained untied twin ([Sukthanker & Cameron 2026](https://doi.org/10.48550/arXiv.2610.42030)) | Report an equal-parameter twin and an equal-FLOP baseline | E0 and E3 must include both |

### Default recipe these imply

1. Inject the raw context embeddings at every encoder loop.
2. Use sandwich normalisation, spectral normalisation on W\_Q and W\_K, a damping factor, and a modest learning rate.
3. Sample cold and warm loop counts at random, and start solves from zero, random and warm states.
4. Add a small penalty on disagreement between initialisations; report the alignment score per experiment.
5. Mix converged and truncated solves in training, and check that extra test-time loops still help.
6. Train with truncated backpropagation (LoopICL used a window of 5) or implicit gradients, with a Jacobian penalty if solve counts climb.
7. Stop on the residual, not a learned gate.
8. Keep the embedding, prelude and decoder untied, and compare against an untied twin and an equal-FLOP baseline.

None of these fixes has been tested on a PFN or a neural process; the closest evidence is LoopICL and Tab-Loop on tabular classification.

## Open questions and risks

The biggest risks are that one final memory costs accuracy, and that the causal buffer is already good enough for every use that matters.

- **Single memory may lose accuracy.** If E0 fails, the fixed-point story needs per-layer caches, and the clean target disappears.
- **The buffer may be enough.** For joint sampling and fantasies, the buffer is cheaper per step and published. Fold-in has to win on quality where updating the old context matters, such as hyperparameter-sensitive priors.
- **Contraction against expressiveness.** Forcing ρ < 1 may cost accuracy. Equilibrium models are known to need stabilisation, for example Jacobian regularisation ([Bai et al. 2021](https://doi.org/10.48550/arXiv.2106.14342), not read in full).
- **Implicit gradients can be unstable** when the fixed point is poorly conditioned. Truncated BPTT is the fallback.
- **BO-like contexts may matter less than assumed.** PFNs4BO reports that problems another paper saw with uniformly sampled inputs (worse accuracy on non-uniform data, slow adaptation) vanished with more training epochs ([Müller et al. 2023](https://doi.org/10.48550/arXiv.2305.17535)). That weakens the training-rollout motivation; test it on clustered contexts before relying on it.
- **Deployment value for plain sequential BO is near zero.** The paper should be framed around joints and lookahead, not speed.
- **Novelty check pending.** One search for equilibrium or fixed-point neural processes and PFNs found only generic deep-equilibrium work. A wider search, including incremental updates for neural processes, is needed before committing.

## Sources

Read in full: [Hassan et al. 2025, causal autoregressive buffer](https://doi.org/10.48550/arXiv.2510.09477) (first \~30k characters, through the method); [Müller et al. 2023, PFNs4BO](https://doi.org/10.48550/arXiv.2305.17535); [Carvalho et al. 2025, FIBO](https://doi.org/10.48550/arXiv.2505.23913); [Balef & Eggensperger 2026, LoopICL](https://doi.org/10.48550/arXiv.2609.36108) (via a summary of its full text).

Not read in full: [Bai et al. 2019](https://doi.org/10.48550/arXiv.1909.01377); [Bai et al. 2021](https://doi.org/10.48550/arXiv.2106.14342); [Yue & Kontar 2019](https://doi.org/10.48550/arXiv.1911.01004); [Jiang et al. 2020](https://doi.org/10.48550/arXiv.2006.15779).

Known-issues survey, read through automatic summaries of the full text: [Yang et al. 2023](https://doi.org/10.48550/arXiv.2311.12424), [Bansal et al. 2022](https://doi.org/10.48550/arXiv.2202.05826), [Anil et al. 2022](https://doi.org/10.48550/arXiv.2211.09961), [Geiping et al. 2025](https://doi.org/10.48550/arXiv.2502.05171) (training-failure passages read directly), [Banino et al. 2021](https://doi.org/10.48550/arXiv.2107.05407), [Saunshi et al. 2025](https://doi.org/10.48550/arXiv.2502.17416), [Zhu et al. 2025](https://doi.org/10.48550/arXiv.2510.25741), [Fan et al. 2024](https://doi.org/10.48550/arXiv.2409.15647), [Bai et al. 2021](https://doi.org/10.48550/arXiv.2106.14342), [Ramzi et al. 2023](https://doi.org/10.48550/arXiv.2305.15042), [Mathur et al. 2026](https://openreview.net/forum?id=IH0NcTKzaZ), [Sukthanker & Cameron 2026](https://doi.org/10.48550/arXiv.2610.42030).

Added 2026-12-08, for the assessment section:
- [Fong, Holmes & Walker 2021, martingale posteriors](https://doi.org/10.48550/arXiv.2103.15671): read through an automatic summary of the full text.
- [Falck, Wang & Holmes 2024, ICL martingale diagnostics](https://doi.org/10.48550/arXiv.2406.00793): read through an automatic summary of the full text.
- [arXiv 2505.11325, martingale posteriors for PFNs](https://doi.org/10.48550/arXiv.2505.11325): read in full through the method, the TabPFN martingale check and the simulation study.
- [arXiv 2610.13764, PFN amortization error](https://doi.org/10.48550/arXiv.2610.13764): read through an automatic summary of the full text.
- [Foster et al. 2021, DAD](https://doi.org/10.48550/arXiv.2103.02438): read through an automatic summary of the full text.
- [Bickford Smith et al. 2023, EPIG](https://doi.org/10.48550/arXiv.2304.08151): read through an automatic summary of the full text.

Abstract only: [Kim 2026](https://doi.org/10.48550/arXiv.2608.26556); [Zhang et al. 2026](https://doi.org/10.48550/arXiv.2607.20594).

## Follow-up plan after the pilot (2026-12-08)

Pilot results are in log `2026-12-07_eval-foldin` §1. E0 was inconclusive: seed noise is about the margin, and an
untied single-memory decoder matches the PFN. The E1 operator mechanics passed. The looped encoder's accuracy
failed: +0.185 nats vs the untied 6-layer encoder. Two design rules from the discussion: compare and train on
outputs (NLL, KL between predictive distributions), not on hidden states; and log the fixed-point residual
against loops in every run, as a health statistic and to find the elbow.

**Phase 1 (running; notebook 08, log `2026-12-08_eval-loopenc`): the loop encoder alone.** All arms are trained on
cold solves only, with no fold-in terms:

| arm | blocks per loop | training loops |
|---|---|---|
| loop1 | 1 | 16–48, converged |
| loop1_short | 1 | 2–16, the pilot's transients |
| loop2 | 2 | 16–48 |
| loop3 | 3 | 16–48 |

They are compared with the pilot's pfn, encdec_untied and fixedpoint, in NLL and KL(pfn ‖ ·). This separates
three causes of the gap: the training regime, the fold-in objective and capacity. It also tests **zero-shot
fold-in**. If the fixed point is unique, appending z to a converged memory and looping must reach the cold solution
of D ∪ {z}, so plain append may need no fold-in training at all; fold-in training then only buys speed (fewer
loops).

**Phase 2 (after Phase 1, on the chosen depth): how z enters the memory.** Three arms are fine-tuned from the same
Phase-1 checkpoint for equal steps, with the cold/warm objective (NLL(warm) + NLL(cold) + KL(cold ‖ warm) on
outputs):

1. **Append (plain).** z's token is e_z = MLP-embedding(x_z, y_z), with state 0, appended to M_D. Then full
   self-attention loops over all n + 1 tokens. This is the pilot's mechanism.
2. **Append + novelty marker.** As in 1, but the new token's *initial state* is a learned vector m instead of 0.
   - Why: in the pilot, decoding right after appending a zero-state token was far off (KL 0.46–2.6 to the converged
     prediction). A learned start state can begin nearer the answer.
   - Because the marker is in the start state and not in the injection e, the fixed point is unchanged. Consistency
     with the cold solve and order invariance hold by construction.
   - Variant: a marker added to e_z for the first k loops and then removed. That is more expressive, and it also
     returns to the same fixed point.
3. **Two-way cross-attention.** No full self-attention during the fold-in. z gathers from the context
   (z ← CrossAttn(z, M_D)), then the context is updated from z (M_D ← CrossAttn(M_D, z)), looped.
   - This is the only O(n) update per loop; 1 and 2 cost O(n²) per loop. But it is the fixed point of a different
     map, so consistency with the cold solve is no longer automatic and must be learned.
   - The chaining experiment (drift and order KL after 100 insertions) is the test.

All arms are compared on the same diagnostics:
- warm vs cold KL after k loops;
- loops to residual 1e-2 / 1e-3 / 1e-4;
- chaining drift and order KL at K_warm = 1…16;
- NLL along the chain;
- cost per fold-in in block-applications × tokens touched.

**Surprise and adaptive stopping** are reported per arm:
- loops needed against the surprise s(z) = −log p(y_z | D) and against the realised belief shift KL(p*_new ‖ p*_old);
- the stopping rule "loop until the residual < tol" against a fixed K_warm, at equal mean loops;
- Σ_t s(z_t) along chains, as the model's prequential evidence. It should be compared with the GP oracle's log
  marginal likelihood on the same data.

## Assessment after the pilot: what is the fold-in operator for? (2026-12-08)

This section supersedes the Phase 2 and Phase 3 plan above. Phase 2 (fold modes) is parked: its code is written and
tested (commit fc39c58) but not run. The focus is now on A and B below.

### Cost is not the argument

A PFN produces the PPD for thousands of queries in milliseconds. At n ≤ 100, re-running it on D ∪ {z} is as cheap as
a fold-in, and usually cheaper, since a fold-in costs K loops. Fantasies, chain-rule joints and one-step-ahead
predictives can all be had by appending to the context. A causal PFN gives every one-step-ahead predictive in one
pass. The fold-in memory is also not compressive: it holds one token per observation, like the PFN's context. So
speed is not a reason to build this. What would be a reason is a property a one-shot predictive does not have by
construction.

### What "state 0" means

Each token has two parts:
- an injection e_i = MLP-embedding(x_i, y_i), fixed, which carries the data;
- a loop state h_i, which the iteration updates.

One loop computes h ← (1 − α)h + α·f(h, e), where f reads h + e. "State 0" means a new token's h starts at the zero
vector: the token is not yet processed. Its data is present only through e_z.

The memory the decoder reads is LN(h). LN(0) is the LayerNorm bias β, a constant token, identical for every new
point and containing nothing about z. This is why the decoded warm-start state is far off before any loop: in the
pilot, KL at k = 0 was 0.46–2.6. The decoder attends to an uninformative constant token it never saw in training.
After one loop, h_z = α·f(0, e_z) already depends on z and the context.

A cold solve starts *all* tokens at 0 (or noise). The learned "novelty marker" of the fold-mode ablation replaces
that 0 with a learned vector. Because e is unchanged, so is the fixed point.

### Four candidate benefits

**A. Coherent updates, which take us beyond the PPD.** The central property is the *martingale property* of the
one-step predictives:

    E_{y ~ p(·|D, x)} [ p(· | D ∪ {(x, y)}) ] = p(· | D)      for every x.

Averaged over the model's own fantasy outcome, an update must leave the current predictive unchanged. Exact Bayesian
predictives satisfy this. When it holds, a sequence of predictives defines a Bayesian model (Doob, de Finetti).
*Predictive resampling* then turns the predictive into a posterior over any functional of the unknown function:
repeatedly sample y at new x, fold it in, continue until the function is pinned down, and read off x*, f*, an
integral, or a level set. This is the martingale posterior of Fong, Holmes and Walker (arXiv 2103.15671).

It matters for us for three reasons:
1. Every fantasy-based acquisition uses p(· | D ∪ fantasy): knowledge gradient, batch fantasies, entropy search via
   fantasies, and information-gain acquisitions.
2. EPIG-style predictive information gain (arXiv 2304.08151) is the mutual information
   E_y KL(p(·|D ∪ (x, y)) ‖ E_y p(·|D ∪ (x, y))). It equals the "expected belief shift" E_y KL(p(·|D ∪ (x, y)) ‖ p(·|D))
   only if the martingale property holds. **A martingale-deficient surrogate biases fantasy-based information
   acquisitions.**
3. p(x* | D) by predictive resampling would give entropy-search acquisitions natively from one PFN, without a
   separate alpha-PFN trained per acquisition.

What is known:
- LLM in-context learning violates the property (Falck, Wang & Holmes, arXiv 2406.00793, ICML 2024). They give
  diagnostics: marginal invariance with and without imputed data, conditional moment consistency, and uncertainty
  scaling.
- TabPFN violates it as well. When samples are fed back and the model refit, its predictive CDF first widens and
  then skews (arXiv 2505.11325, LMU Munich, 2025). They repair it *outside* the network: the PFN's PPD is only the
  starting point, and a nonparametric Gaussian-copula update (Fong et al.) is iterated on top. They resample y at one
  fixed x, which gives posteriors for conditional means and quantiles at that x. A PFN-only forward process was
  infeasible for them because of TabPFN's cost.

Our angle: make coherence a property of the learned update itself. The tool is an output-space martingale loss on the
update step. Then use native predictive resampling over many x, which gives posteriors over functionals of the whole
function (x*, f*) that a fixed-x copula update cannot give.

**B. The update certifies its own inference error.**
- A PFN's forward pass gives no signal of how far it is from the posterior it is meant to compute.
- arXiv 2610.13764 (2026) decomposes PFN deployment error into prior, context and amortization error. It finds that
  part of the amortization error is "removable": independent training runs disagree on hard inputs. That
  disagreement, measured across an ensemble, is a label-free certificate. Our seed null of 0.05 nats is the same
  phenomenon.
- A fixed-point solve offers single-model diagnostics: the residual, zero vs random-start disagreement, and the loops
  needed. If these correlate with actual error, one model certifies itself, at no ensemble cost.
- It also makes predictions *anytime*: stop early, with a measured distance to convergence.

**C. A belief state you can carry and modify.**
- Merging and forgetting act on the state, not on raw data (see below).
- The real version needs a fixed-size memory (M latent tokens). Then it is a filter in the strict sense: constant
  state, unbounded streams, past the n ≤ 100 validity limit of our frozen PFNs.
- That needs the recurrence to generalise beyond the training lengths, a known hard problem. DAD (arXiv 2103.02438)
  is an existence proof that amortized sequential policies can generalise across sequence lengths.
- It is a larger architecture change.

**D. A canonical belief state for decision policies.** A converged, order-free memory is a clean input for a policy
or value head, such as the anytime-acquisition controller. DAD shows the alternative: a policy on a pooled history
embedding, trained with contrastive EIG bounds, with no explicit posterior. On its own D is weak, since a PFN's
context also works as a policy input.

**What a one-shot PFN can match.** A standard PFN could be trained for coherence too, by applying the same martingale
loss to "append (x, y) to the context and re-run". The operator's distinct offers are:
- an explicit update step the loss acts on;
- uniqueness and order-freeness at the fixed point;
- the residual certificate;
- a modifiable state.

**Hence the PFN + martingale-loss baseline is mandatory.** If it matches the fixed-point model on A, the operator is
not needed for coherence. That is a useful result too.

### Merging beliefs

- **Two beliefs about the same function from disjoint data** (D₁, D₂). The exact rule is
  p(f | D₁ ∪ D₂) ∝ p(f | D₁) p(f | D₂) / p(f). With per-point memory tokens, merging is concatenation [M_D₁; M_D₂]
  plus loops to the fixed point of D₁ ∪ D₂. Both halves are a warm start, and the result is exact at convergence.
- Uses:
  - asynchronous or distributed BO: workers evaluating in parallel, each holding its own memory;
  - merging fantasised branches in lookahead trees;
  - a belief computed elsewhere, if the raw data cannot be moved. Per-point tokens nearly encode the data, so the
    privacy gain is weak.
- **With a fixed-size memory (C)**, merging needs a learned merge operator. If it is associative and commutative (a
  monoid), streams can be processed by a parallel prefix scan in log depth, the trick behind parallel state-space
  models. That is a principled reason for a fixed-size belief state.
- **Beliefs about related functions** (other tasks, other fidelities) are a different case: not Bayes merging but
  transfer, which needs a model of how the functions relate.

### Forgetting

- **Exact removal (downdate).** Drop a point's token and re-loop from the remaining memory as a warm start. At the
  fixed point this is the posterior without that point. Uses: sliding windows, or retracting an observation found to
  be corrupt.
- **Discounting.** Give point i a weight w_i, for example λ^(t−i), so the update becomes a tempered (power)
  likelihood. For a GP this equals a per-point noise variance σ²/w_i. So a model trained on a prior with
  heteroscedastic per-point noise, and given w_i (or the noise level) in its injection, can discount on demand.
- **Process noise (the Kalman view).** Forgetting proper is a *predict step*. Between observations the latent function
  drifts (f_t = f_{t−1} + noise), so old data loses relevance at a rate the prior specifies. Training on a prior with
  drift and time stamps gives that predict step.
  - A one-shot PFN can do the same with time as an extra input.
  - The filter version only pays off with a fixed-size state.
- **Monitor-driven.** When surprise exceeds its expectation (s_t − H_t drifting up), increase the discount: tempering
  set from prequential performance. This idea is close to SafeBayes; no source has been checked yet.

### Where Bayesian filters are worthwhile

Classical uses are tracking and navigation (Kalman filters), robotics (SLAM), econometric and financial state-space
models, data assimilation in weather and ocean models, adaptive control, and non-stationary bandits.

They share five traits:
1. unbounded streams with bounded memory or latency;
2. a latent state that evolves, so old data loses relevance;
3. a decision at every step;
4. calibrated uncertainty needed online;
5. data that cannot be stored or revisited.

Static-function BO at n ≤ 100 has only trait 3, so it does not need a filter for compute. Filters would be worthwhile
for:
- long or streaming BO (online tuning of a running system, thousands of evaluations, a drifting objective);
- contextual or non-stationary BO;
- training policies by RL over simulated BO trajectories, where each rollout step is a belief update;
- sequential experimental design with a real-time budget.

For the static case, the value of the filter view is not compute but *correctness*: coherent updates (A) and certified
inference (B).

### Focus: A and B

**Why these two.** Both are claims about correctness, not speed, so they survive the cost argument. Both test
something the pilot already hinted at: order-free chaining, and residuals that track surprise. Both are mostly
evaluations of models we already have, plus one round of fine-tuning. Both feed this project: fantasy-based and
entropy-search acquisitions (A), and knowing when the surrogate is unreliable, an input for switching between
acquisitions (B).

**What we learn from A.**
1. **How martingale-deficient our PFNs are,** and where: by n, by d, near data vs extrapolation, and under
   resampling drift. If the deficiency is large, every fantasy-based acquisition built on them is biased. The size of
   the EPIG bias is measured directly.
2. **Whether an output-space martingale loss removes the deficiency without costing NLL,** for the PFN (re-run with
   appended data) and for the fixed-point model (fold-in). The comparison tells whether the operator adds anything
   for coherence.
3. **Whether predictive resampling gives calibrated posteriors over x* and f*,** measured against the exact GP
   oracle's posterior samples, for the PFN and the fixed point, with and without the loss. If yes, entropy-search
   acquisitions come from the surrogate itself.

**What we learn from B.**
1. **Whether convergence diagnostics predict per-instance error:** residual at the operating K, loops to 1e-3, and
   zero-vs-random-start disagreement, against the per-function NLL gap to the GP oracle. This is done in the prior
   and under misspecified data.
2. **How they compare with the seed-ensemble certificate** of arXiv 2610.13764: pfn vs pfn_s1 disagreement as the
   baseline.
3. **Whether early stopping on the residual is safe:** at equal mean loops, residual-stopped predictions should be no
   worse than fixed-K ones.

### Plan

- **Phase 3′, evaluation `eval_coherence`, no training.** On pfn, pfn_s1, encdec_untied, the pilot fixedpoint and the
  chosen Phase-1 loop arm:
  1. **Martingale gap.** For query x and test points X*, compare p(·|D, X*) with the average over M sampled y of
     p(·|D ∪ (x, y), X*). Report KL to the M-sample mixture and the split-half unbiased Cramér estimate (below). Use
     n ∈ {1, 5, 20, 50}, x near or far from the data, d ∈ {1..4}. The fixed-point model's update is the fold-in; the
     PFN's update is re-running with the point appended.
  2. **Resampling drift.** Run R = 100-step predictive-resampling chains at uniform x, with B chains per function.
     Record the mean and quantiles of the chain-averaged predictive at fixed test points against the start (Falck's
     marginal invariance), plus the 2505.11325-style CDF QQ.
  3. **p(x* | D) by predictive resampling.** Use a grid of G points in d ∈ {1, 2}, with C chains per function: sample
     y on the grid in random order and fold each in, then x* = argmin on the grid. Compare with exact GP posterior
     samples on the same grid (true hyperparameters), by log-probability of the true argmin cell, entropy, and total
     variation.
  4. **EPIG bias.** Expected shift vs mutual information for candidate x, from the same samples.
  5. **Certificate.** Per function, residual / loops / start disagreement vs the NLL gap to the GP oracle (Spearman,
     AUROC for the worst decile), in-prior and on the monitor's misspecified sources; pfn vs pfn_s1 disagreement as
     the baseline.
- **Phase 4, martingale-loss fine-tunes,** with controls. From pfn (167k) and the Phase-1 loop arm: fine-tune with
  NLL + λ·L_mart, and with NLL only (λ = 0, same steps). That is four runs: `pfn_ft`, `pfn_mart`, `loop_ft`,
  `loop_mart`. All are re-evaluated with `eval_coherence` and `eval_foldin`.
  - L_mart in output space: for a context D, a query x (a random point) and test points X*, draw 2M samples
    y_m ~ p(·|D, x) without gradient through the sampling. Form the update predictives q_m = p(·|D ∪ (x, y_m), X*) and
    the halves' mean CDFs F̄_A and F̄_B.
  - Then L_mart = ⟨F_p − F̄_A, F_p − F̄_B⟩, summed over bins and averaged over X*, with F_p the CDF of p(·|D, X*)
    held fixed (stop-gradient).
  - This is an *unbiased* estimate of the squared Cramér distance between the predictive and the averaged update. A
    plug-in KL to an M-sample mixture is biased upward by the samples' spread, so it would push the model to ignore
    new data.
- **Parked:** Phase 2 fold modes, and `eval_filter`'s batch / budget / monitor parts. The code is written and tested
  (fc39c58). The monitor's misspecified sources are reused by the certificate test.

## The update process, and starting new tokens from the current belief (2026-12-08, afternoon)

### The update, step by step

The context D is held as states h_1..h_n, one per observation, at the fixed point of h = (1 − α)h + α·f(h, e).
1. **Inject.** A new observation (x_z, y_z) becomes e_z = MLP(x_z, y_z). This part is fixed and carries the data.
2. **Start.** The new token gets a start state h_z. The default is h_z = 0: not yet processed. The old tokens keep
   their converged states.
3. **Loop.** Each loop applies the same map f to all n + 1 tokens. The new token reads the context and learns where
   it sits relative to the data. The old tokens read the new token and revise themselves.
4. **Stop.** Loop until the residual is below tolerance. The result is the fixed point of D ∪ {z}, the same as a cold
   solve, whatever the start and the order.
5. **Decode.** Queries cross-attend to LN(h) to give the predictive.

The start state changes only the path, never the fixed point. Zero stays the default and the safe route. The learned
marker is dropped: it carries nothing about z or D.

### The belief start (user's proposal)

**Idea.** In a sequential process we asked about x_z before evaluating it. The decoder's final hidden state at x_z
under the old memory, b_z = decode_hidden(M_D, x_z), is the belief we held there: the state the bar head reads. Start
the new token from it, h_z = W·b_z, and let the loops correct it with the evidence in e_z. This is the Kalman
predict/update split: the prediction is the start, the observation enters through e_z, and the loops compute the
correction from the innovation.

**Implemented** as `fold_mode="belief"`. W is linear and zero-initialised, so the mode starts out identical to append
and can be fine-tuned from it. b_z is treated as a cached input, without gradient.

**When the cache is missing.** In every case below, b_z costs one decoder pass under the current memory, so the cache
is an optimisation, not a requirement.
- Points we did not choose: the initial design, warm-start data, data from another worker, merged memories.
- Stale caches: in async or batch BO, other points were folded in between the query and the observation. The cache
  is then the belief under an older memory: still a start, but not the current belief.
- The acquisition optimiser's final x was never decoded exactly. This is rare.
- A different fidelity or noise level at evaluation than at query.

**Upper bound, measured before any training.** CPU probe on the pilot `fixedpoint` model (scratch, 2026-12-08, 128
functions, KL to the converged posterior averaged over 40 test points):
- `zero`: the new token starts at 0.
- `oracle_new`: the new token starts at *its own converged state*. No belief start can beat this, since the belief
  does not know y_z.
- `oracle_old`: the old tokens start converged and the new one at 0.

| d, n | shift | start | k=0 | k=1 | k=2 | k=4 | k=8 |
|---|---|---|---|---|---|---|---|
| 1, 5 | 0.094 | zero | 2.20 | 0.129 | 0.089 | 0.019 | 0.0026 |
| 1, 5 | | oracle_new | 0.10 | 0.082 | 0.034 | 0.007 | 0.0007 |
| 3, 5 | 0.186 | zero | 1.34 | 0.070 | 0.036 | 0.014 | 0.0025 |
| 3, 5 | | oracle_new | 0.06 | 0.045 | 0.023 | 0.007 | 0.0018 |
| 3, 50 | 0.006 | zero | 1.40 | 0.014 | 0.007 | 0.002 | 0.0005 |
| 3, 50 | | oracle_new | 0.03 | 0.018 | 0.010 | 0.002 | 0.0003 |

`oracle_old` ≈ `zero` throughout.

Reading:
- The large error at k = 0 is entirely the uninformative new token: LN(0) is a constant token.
- One loop removes it. The "identify what we believed" cost the user asked about is real, but it is about one loop,
  essentially the cross-attention the decoder already did at query time.
- After that, even a perfect start saves about one loop at small n (KL roughly halved at k = 2–4) and nothing at
  n = 50.
- The remaining loops propagate the new evidence through the context. No per-token start can skip that work. It
  scales with the shift, as the surprise analysis found.

**Verdict.** The idea is sound and costs nothing (code ready, zero-initialised), but the compute gain is bounded at
about one loop. It has two other uses: the k = 0 state is a sensible prediction (the old belief), not garbage, which
helps anytime use; and it enables the innovation framing. It enters the Phase-2 ablation as `append` (zero) vs
`belief` vs `twoway`, as a low-priority arm. The bound was measured on a model trained with zero starts; a model
trained with belief starts has the same map class, so the bound should transfer, but this is not verified.

### Merging, and where a stateful Bayesian update beats re-running a PFN

With the raw data at hand and n ≤ 100, one PFN forward on D₁ ∪ D₂ answers any single merged query, so merging needs
no state. A stateful, coherent update offers what a single forward pass cannot:
1. **Consistency across conditioning sets (A).** Separate PFN calls on D, D ∪ {z₁} and D ∪ {z₁, z₂} are separate
   approximations with no guarantee they belong to one joint model. Anything that chains them depends on it:
   fantasies, lookahead trees, predictive resampling, posteriors over x*.
2. **A statement about its own error (B).** A forward pass has none.
3. **Beyond the context window:** streams past n = 100, which only a fixed-size state solves (C). The per-point memory
   does not.
4. **Sharing a belief without the data:** weak with per-point tokens, which nearly encode the data.

At n ≤ 100, items 1 and 2 are the reasons to pursue this.

### Corrections and limits of predictive resampling (2026-12-08, evening)

- **No inherent advantage of the fixed-point model for resampling.**
  - A standard PFN does predictive resampling by re-running with the imputed points appended. Our model does it by
    folding them in.
  - Both are permutation-invariant over the context. Both answers are only as good as their coherence, and the
    martingale loss applies to both.
  - What the operator could add is a certificate (B) and possibly cheaper steps. It does not add better samples.
  - An earlier sentence above ("the operator's distinct offers: an explicit update step the loss acts on") is weak:
    the PFN's re-run is an equally explicit update.
- **Difference from arXiv 2505.11325.**
  - They call TabPFN once at a fixed x₀. They then iterate a 1-D copula update on y at that x₀ only, which gives the
    uncertainty of E[y | x₀] or of a quantile at x₀.
  - Nothing couples different x, so it cannot give the argmin or any other functional of the whole function.
  - In our noise-free setting, the predictive at x₀ already *is* the posterior of f(x₀), so their quantity gives
    nothing new here.
  - We need joint samples across x. Only an update that conditions on imputed points at other locations, the
    network's own, can give them.
- **Cost and dimension.**
  - Grid resampling needs G sequential updates per chain. Chains run in parallel as a batch. A re-run step costs
    O(L·(n + t)²), so a chain costs roughly O(L·G³) for G ≫ n.
  - At our model size (d_model 128, 6 layers, contexts ≤ 100) this is well under a second per BO step. Compute is not
    the constraint.
  - The constraint is the validity range: context n + G ≤ 100. That limits the grid to 50–90 points: fine in d = 1–2,
    coarse in d = 3, useless in d ≥ 4 (7 points per axis in d = 4 is 2401).
  - Workarounds:
    - **Truncate:** impute T < G points, then take the argmin of the final predictive mean on a dense grid. This is
      the standard stop-at-N martingale-posterior approximation, and it underestimates the spread.
    - **Candidates:** impute only at a small candidate set chosen by the acquisition.
- **Usefulness, honestly.**
  - Each chain is one joint function sample, so its argmin is a Thompson-sampling draw. That gives a PFN-native
    Thompson sampler and the posterior over x* and f* used by entropy-search acquisitions, all from one model,
    consistent with its predictive, and with no extra training per functional.
  - Amortized x* models, such as this project's x* heads, are cheaper and have no context limit. They are the
    baseline to beat in d ≥ 3.
  - The robustly useful part of A is the *measurement*: the one-step martingale gap and the EPIG bias. They decide
    whether fantasy-based acquisitions on PFNs (knowledge gradient, batch fantasies, EPIG) can be trusted, at any d.
  - x* by resampling is secondary: a d ≤ 2 demonstration and a consistency check against direct x* models.

### x* and f* from chains, and what they cost (2026-12-08, evening)

The context limit is set aside here: n ≤ 100 is our quick-test checkpoint, not a property of PFNs.

**Reading x* and f* off chains.**
- One chain imputes ŷ at locations x₁, x₂, … sequentially, each from the predictive given D plus the previous
  imputations. The result is one joint sample of f at those locations. Its argmin and min are one draw of (x*, f*).
- C chains give C draws: the empirical distribution of x*, the histogram of f*, and the joint of the two. This is
  Monte Carlo, not a closed-form density, so errors scale as 1/√C.
- The locations may be chosen *adaptively*, as any function of the earlier imputations in the same chain. The chain
  rule still gives the joint. So a chain can go coarse-to-fine around its own running argmin, and needs no dense
  grid.
- A single chain is a Thompson-sampling draw.

**Cost compared with a one-shot x* model.**
- A chain of T steps costs T forwards with growing context. A bidirectional context costs about L·(n + t)² per step,
  so the total is about C·T·(n + T)² against about n² for a one-shot model.
- Example: C = 256, T = 50, n = 20 is roughly 10⁵ times the FLOPs of one forward. On a GPU with a small model that is
  about 0.1–1 s wall-clock against milliseconds.
- Cheaper variants:
  - a causal, KV-cached context, where appending costs O(n + t) per step; it must still be trained to be coherent;
  - fold-in with the two-way mode, at O(n·k) per loop;
  - fewer chains: Thompson sampling needs one per draw.

**When chains are worth it despite the cost.**
1. **The prior is not simulable** but the PFN is available, for example a foundation PFN applied to real data. Then
   no direct x* head can be trained, and resampling is the only route from a PPD-only model to x*.
2. **Functionals nobody trained a head for:** the joint of x* and f*, P(f* > best observed − ε) for stopping, or
   quantities under hypothetical data.
3. **Consistency:** x* and the predictive come from one model.

For our simulable GP prior, a direct x* model (alpha-PFN style) wins on cost. Chains are its reference and
consistency check, not its replacement.

## Contraction first: a simplified looped architecture (2026-12-09)

**Where we stand.** The results so far (notebooks 08–10, log entries of 2026-12-08) show:
- The fold-in operator is valid: a warm fold-in reaches the same fixed point as a cold solve.
- It is not more coherent than a PFN, and its convergence diagnostics do not certify error.
- What it can offer is compute: an update whose cost scales with how surprising the new evidence is, and
  starting from the previous fixed point (warm start).
- loop2 shows the problem. It is accurate (0.13 nats better than the PFN) but expensive:
  - about 64 block applications to encode the context, against 6 PFN layers;
  - about 50 warm loops per fold-in;
  - a weak link between surprise and loop count (Spearman 0.02–0.26).
- The pilot `fixedpoint`, trained on short loop counts, contracts fast (warm loops 17–20, Spearman 0.3–0.57) but
  is 0.19 nats less accurate.

**Decision.** The next stage drives down compute by making the map contract fast. It starts from scratch on a
simplified architecture, so the result is clean. It does not fine-tune the existing models.

### Architecture

**One looped stack of L blocks.** There is no separate encoder and decoder. Three token types share the loop:

| token | input injected every loop | attends to | is attended by |
|---|---|---|---|
| context evidence | embed(x, y) | evidence + pending | everything |
| pending evidence (new, not yet folded in) | embed(x, y) + marker | evidence + pending | everything |
| query | embed(x) | evidence + pending | nothing (read-only) |

- **Readout:** a linear bar head on the query states. The 6-layer cross-attention decoder is removed.
- **Start states:** every token starts at zero, including new evidence. The previous-round predictive embedding as
  a start state (the `belief` mode) is dropped: queries are not kept between rounds, so there is nothing to start
  from.
- **Queries are always solved cold.** The next round may query elsewhere, and acquisition maximisation queries many
  points under one fixed history H_Dt. Their keys are the converged context, which queries do not change, so a
  query solve costs O(n) per loop per query and runs against a fixed memory.
- **Kept from before:** damping α = 0.5, spectral normalisation of W_Q and W_K, raw input re-injected every loop.
  No distillation from a PFN: the architecture must reach PFN accuracy from the prior alone.

### The marker

**Purpose:** let attention actively seek out evidence that is not yet fully folded in, so that it propagates into
the context faster. It is a flag on *pending* evidence. It does not mark old versus new as such.

**Constraint:** the fixed point must stay the cold solve's, otherwise path independence is lost.

**Decision (2026-12-09, user):** an implicit marker, `resbias`. The explicit `flag` arm is dropped.
- Each token j carries r_j, its relative change in the last loop, ||h_j^k − h_j^{k−1}|| / ||h_j^k||.
- Each head adds beta_h · r_j to the attention logits of key j: tokens that are still changing get attended to
  more. r_j is detached.
- **No bias on the result.** At a fixed point every r_j = 0. Every key then gets the same bias, and softmax
  removes it. So the fixed points are exactly those of the unmarked map, and only the path changes. This is tested
  in `tests/test_contract.py`. Formally the iteration is second-order (it depends on h^k and h^{k−1}); its fixed
  points (h, h) are those of h = f(h).
- **No hand-made calibration.** beta_h is learned, starting at 0 (the unmarked map). Only the early-K readouts
  depend on it: at convergence it has no effect. So beta is trained purely to converge faster.
- **On the path:**
  - in a fold-in, a new token starts at 0 (r = 1) and is read first; tokens that change by reading it are read
    next, so the news spreads as a wavefront;
  - in a cold solve all tokens change and the biases roughly cancel.
- Related: residual belief propagation (Elidan, McGraw & Koller, UAI 2006, `status: to-verify`) schedules
  messages by how much they still change.
- **Risks:**
  - feedback ringing (bound beta if it shows);
  - no effect on the asymptotic rate. It shortens the transient, which is where the warm-loop floor is.

### Training: lever 2, readout at early loop counts

- **Loss:** NLL of the query readout averaged over several loop counts:
  - cold solve from zero, read out at K ∈ {2, 4, 8} and at K_conv ~ U{16..32};
  - warm fold-in of 1–4 new points into a converged old state (solved without gradient), read out at K_warm ∈ {1,
    2, 4, 8};
  - KL(cold ‖ warm) at the converged warm state.
  - This rewards being nearly done early while still converging. The current models were trained only at 16–48
    loops, which lets them use slow dynamics for free.
- **Gradients:** full backpropagation for the small K; the last 5 loops (truncated BPTT) for K_conv.
- **Postponed** until levers 1 and 2 are measured: a residual penalty after k loops. The Jacobian penalty and
  changes to damping are not planned.

### Inference

- **Stopping rule:** stop on the residual, with the tolerance taken from notebook 13. This applies to the context
  solve and to the query solves.
- **Solver:** Anderson acceleration (lever 1) if notebook 13 finds it useful. The probe on the existing models shows
  it mainly speeds up the tail (residual < 1e-3), not the early transient.
- **Deferred:** stopping on the change of the predictive between loops. It needs cheap query readouts, which this
  architecture provides (a linear head), but the residual comes first.

### Experiments

**C1, early-convergence readout.**
- Arms: final-only readout (K_conv only) vs multi-K readout. Same architecture (L = 2, d_model 128), marker `none`,
  same steps, from scratch.
- Reference: pfn (6 layers).
- Readouts:
  - the compute–accuracy curve: NLL against block applications, context and query solves counted separately;
  - warm KL against loops;
  - warm loops against surprise (natural and controlled-quantile points);
  - drift and order KL after 100 insertions.

**C2, marker.** `none` vs `resbias` on the winner of C1. The `multik_resbias` arm runs concurrently with C1; if C1
picks the final-only readout, C2 is re-run on it.

**Implementation (2026-12-09).**
- `experimental/contract.py`: `LoopedPFN` and `ContractTrainer`.
- `tasks/eval_contract.py`.
- Experiments `contract` and `eval_contract` (notebooks 14 and 15).
- Queries read the context's keys of the last context loop. At a fixed point these equal the keys of the final
  state, and this needs no extra pass.

**C3 (conditional).** A residual penalty after k loops, if C1 and C2 leave contraction slow.

**Inputs from probes now running:**
- **notebook 13** (eval_solver): the compute–accuracy curve of the existing models, Anderson, residual stopping, warm
  loops against controlled surprise, and the locality of updates. If updates are local, a later step can loop only
  the neighbourhood of the new evidence.
- **notebook 12** (fold-mode ablation, running): whether fold-in training speeds up warm updates, and whether the
  `belief` start helps. It does not affect the decision to drop the decoder.

## Outcome (2026-12-11): what we learned, and why the avenue is closed

**Decision (the user, 2026-12-11).** Not continued. Round 2 (`fastfold`) was stopped at about 85k of 100k
steps. Its 80k checkpoints are kept, but it was not evaluated.

**What held up (the mechanics).**
- A looped, weight-tied stack has a unique fixed point per context. A warm fold-in reaches the cold solve's
  answer, and chained fold-ins are path-independent (pilot E1; `tests/test_contract.py`).
- The compute a fold-in needs tracks the new point's surprise, on top of a floor set by the contraction rate
  (notebooks 13 and 16).
- Updates are local-ish: the nearest 20% of tokens carry about 40% of the displacement (notebook 15).
- Training on early readouts makes the map contract much faster: a warm floor of 11 instead of 18 loops, and
  KL after one warm loop of 0.039 instead of 1.86 (notebook 15).
- The context tokens already encode their location (R² >= 0.98) and their observed y; no explicit local-belief
  training is needed (`scripts/probe_tokens*.py`).

**What did not.**
- **Cost.** At n <= 100 a fold-in costs about as many block applications as a pfn forward pass, often more. No
  looped model beat the 6-layer pfn at <= 12 block applications (notebook 13). Anderson acceleration was not
  useful.
- **Coherence.** The fixed point's path independence is not the martingale property. The pfn is already coherent
  for single updates at small n. A martingale fine-tune made it worse (notebooks 09 and 10).
- **Certificate.** The fixed-point residual measures how far the solver still has to go, not epistemic error
  (notebook 10).
- **Fold-in fine-tuning of a slow map.** Fine-tuning loop2 with fold-in terms gave faster warm updates, but it
  plateaued in drift and lost accuracy (notebook 12).
- **The residual-bias marker.** It does not help. Its learned weights were all negative: the model discounts
  tokens that are still changing (notebook 15).

**The baseline we were missing: no update at all** (snapshot `results/eval_contract/pilot_20261210-042300`,
table `warm__multik`, recomputed 2026-12-11). Fold-ins should be compared with keeping the old predictive. Its
error is the shift the new point causes, and for an unsurprising point that shift is small.

Median KL(converged target ‖ readout after k warm loops); k = 0 is the old predictive:

| n_old | point | k = 0 | k = 1 | k = 2 | k = 4 | k = 8 |
|---|---|---|---|---|---|---|
| 9 | natural | 0.050 | 0.172 | 0.072 | 0.037 | 0.013 |
| 9 | q0.999 | 1.144 | 0.365 | 0.195 | 0.126 | 0.048 |
| 49 | natural | 0.0023 | 0.039 | 0.016 | 0.0077 | 0.0023 |
| 49 | q0.999 | 0.092 | 0.100 | 0.063 | 0.044 | 0.028 |

- One warm loop is worse than no update in 95% of natural fold-ins at n_old 49 and in 74% at n_old 9.
- For q0.999 points the share is 38% and 17%.
- For unsurprising points, most of the warm floor is spent undoing the disturbance of the half-formed new token,
  which every other token reads at once.
- The earlier "warm 0.07 vs cold 2.7 after one loop" comparison was misleading: the cold number measures
  rebuilding the whole context.

**Round 2, interim** (training logs only, mean of logged values over steps 65k–70k; not the pre-registered
evaluation):
- Training moves the damping from 0.5 to about 0.71 (0.725 in F1 and 0.706 in F2 at 80k).
- The learned belief start has the best early readouts (NLL after 2 cold loops −3.59, against −3.48 for F0 and F1)
  and the lowest warm–cold KL (0.010, against 0.026 for F0 and 0.017 for F1).

**Why it is closed.**
- The operator is a way of reusing computation between neighbouring contexts, not a different kind of
  inference. The fixed point is a function of the data set, as `pfn(D)` is. "Last round's posterior is this
  round's prior" and consistent chaining hold for the pfn too.
- Reuse only pays where a forward pass is expensive. At these sizes it costs milliseconds.
- The remaining angles were not worth pursuing:
  - Long contexts: the n <= 100, d <= 6 limit was a choice for quick tests, and newer TabPFNs handle large
    contexts.
  - Accuracy per parameter: loop2's 0.13 nats may just come from the small, briefly trained reference pfn.
- The open problems for PFNs as Bayesian models are joint predictives, coherence (the martingale property) and
  calibration conditional on D. The fixed-point operator does not address them.

**Artifacts.**
- Code: `experimental/foldin.py`, `experimental/contract.py`, `tasks/eval_*.py`.
- Notebooks 06–18.
- Log entries from 2026-12-07 to 2026-12-10.
- Round-2 checkpoints: `runs/fastfold/pilot_20261210-1742{01,23,45}/0/checkpoint.pt` (step 80 000, code c2ddd43).
  Local copies are in the foldin worktree; the originals are on ulysses.

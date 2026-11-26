# Mathematics-to-code contract

**Anchor:** numerical specification in Section 5 and Appendix F of the supplied 32-page `manuscript_sources-1.pdf`; its hash is in [provenance/manuscript.json](../provenance/manuscript.json). The public paper is [arXiv:2605.04995](https://arxiv.org/abs/2605.04995). This contract concerns the numerical experiments, not a referee verdict on the paper's theoretical proofs.

The original scientific Python files are unchanged. New code supplies routing, independent aggregation checks, plotting, and error reporting. No additional training algorithm or theorem is introduced.

## Interfaces and assumptions

The validated scientific execution uses CPU tensors, float32 model weights/tasks, and one PyTorch thread per process. For batch size (B), latent parameters have shape `(B, 3)` and lie in `[0,1]`; evaluation inputs have shape `(B, G)` in `[0,1]`; predictions have shape `(B, G)`. Gaussian draws have shape `(R, B, S)` for repetitions (R) and history capacity (S). The query API receives a callable and batch size; it receives no latent parameters or future decoder location.

Original low-level modules are controlled research interfaces: several validations use `assert`, and some constructors assume recognized family/method strings. They are not advertised as general GPU, arbitrary-dtype, or adversarial-input APIs. The maintained CLI validates enumerated options, output locations, archive paths, numerical tolerances, and worker counts. Tests use float64 for independent smooth-point gradient checks; that does not establish full float64/GPU training support.

| Specification | Meaning and preconditions | Code | Shape / precision | Status |
| --- | --- | --- | --- | --- |
| Eq. (14), p. 11 | (h_b(x)=\max(1-|x-b|/\delta,0)), (\delta=.04); (\tau(u)=2\min(u,1-u)), (u\in[0,1]) | `experiments/core/agentic.py`: `hat`, `tent` | Broadcast tensors; float32 in recorded runs | Algebraically the stated piecewise-linear maps; floating-point evaluation |
| Eq. (15), p. 11 | Value tasks: (a h_0+s h_{1/4}+v(s)h_a), (a=2/3+z_0/3); (v=s) or (\tau^{\circ4}(s)) | `Tasks.__init__`, `Tasks.values`; `value_linear`, `value` | Latent `(B,3)`, location `(B,G)`, output `(B,G)` | Same real-arithmetic definition; uniform samples are pseudorandom floating-point draws |
| Eq. (16), p. 11 | Address tasks: (s_1h_0+s_2h_{1/4}+\beta h_a); (a=2/3+s_1/3) or (2/3+\tau^{\circ5}(s_1)/3) | `Tasks`; `address_linear`, `address` | `beta = (z[:,2] > .5)` | Convention at the floating-point endpoint `.5` is explicit; it is not differentiated |
| Call/noise protocol, p. 12 | (x_1=0); (y_i=f(x_i)+\sigma Z_i); exactly (N) physical calls; responses not clipped | `query_budget.py`: `NoisyAccess`, `BudgetLearner.collect`, `RepeatLearner.collect` | Locations `(B,)`; context `(B,N,2)` for shared policies | Calls counted exactly; responses numerical; query locations clipped as specified in Appendix F |
| Eq. (17), p. 12 | (E=\max_{x\in X_f}|\hat f(x)-f(x)|); (H=1\{\min_i|x_i-a|<\delta\}) | `agentic.evaluate`, `query_budget.evaluate` | Arrays `(512,)` or `(8,512)`, float32 | Exact reduction over computed finite values; not continuous-domain supremum certification |
| Eq. (18), p. 16 | First threshold crossing of the piecewise-linear mean-error curve, after averaging seeds | `studies/query_noise_frontier.py:crossing`; independent `src/adaptivity/metrics.py:first_crossing` | 63 ordered noise levels; float64 aggregation/interpolation | Exact formula in real arithmetic; numerical crossing, no extrapolation |
| Eq. (34), p. 30 | Fixed queries (0,1/4,2/3+(j-1/2)/(3(N-2))), (N\ge3) | `query_budget.reference_grid` | `(N,)`, float32 | Algebraically equal-cell centers |
| Eq. (35), p. 31 | 257 uniform points, three cue/center landmarks, four clipped moving-hat landmarks | `agentic.evaluation_points` | `(B,264)` including possible duplicates | Duplicates do not change a maximum; finite spatial sampling is part of the reported metric |
| Appendix F.1, pp. 30–31 | Equal weighting of sampled MSE and top-four squared errors; Adam; guidance; warmup; cosine decay; validation selection | Original `train_one` functions in `agentic`, `query_budget`, `query_scaling`, `training_noise`, `task_family_scaling` | 41 target positions/task; original task/update counts | Optimization is numerical and nonconvex; no global convergence or exact minimization guarantee |

## Non-obvious steps and conventions

**Composition order.** In `Tasks`, oscillatory addresses use `tent(tent(s1, 1), depth)` with `depth=4`: five compositions in total. Oscillatory values use four. Treating both as depth four would change the task family. Independent dyadic-rational tests cover both cases.

**History encoding.** With (u\le S) used queries, the feature vector concatenates normalized observed pairs (2(x_i,y_i)-1), zero padding for (S-u) absent pairs, and (u) ones followed by (S-u) zeros as validity masks. Its length is (3S). The decoder appends the normalized target coordinate, yielding length (3S+1). Padding happens after normalization; normalizing zeros for absent pairs would incorrectly insert (-1) instead of (0). Unbounded noisy responses remain unbounded after normalization.

**Parameter counts.** A two-hidden-layer width-32 query map on (3S) inputs has (96S+1121) parameters. A three-hidden-layer width-64 decoder on (3S+1) inputs has (192S+8513). Therefore a shared adaptive/guided agent has

```math
P(S)=288S+9634,\qquad P(14)=13666,\qquad P(26)=17122.
```

Each network's first layer contributes `(inputs + 1) × width`, each subsequent hidden layer contributes `(width + 1) × width`, and the scalar output layer contributes `width + 1`. The 14-slot width-72 fixed-grid decoder has 13,753 parameters. The original three-query adaptive learner has separate query maps (1,185 and 1,249 parameters) plus an 8,897-parameter decoder, totaling 11,331. Its learned-fixed baseline has 11,464. Tests count actual parameters independently of these formulas.

**Fixed-grid coverage.** The moving interval has length (1/3), partitioned into (N-2) equal cells. The farthest point from a cell center is half its width, (1/[6(N-2)]). The strict hit criterion requires this to be below (0.04), which first holds at seven calls. The measured sweep jumps from six to eight. Coverage alone does not imply accurate reconstruction by a trained decoder.

**Repeated observations.** The four-call control has three logical stages with counts `(2,1,1)`. Its first logical response is the arithmetic mean of two independent noisy measurements at (x_1=0). It consumes four physical calls. For independent noise of variance (\sigma^2), that first average has variance (\sigma^2/2). It is not equivalent to spending the extra call at a new location.

**Order of reductions.** The spatial maximum is taken per task and noise rollout. Its mean is then taken over tasks/repetitions to obtain each seed's mean; the three seed means are averaged, and their sample standard deviation uses denominator (3-1). The displayed SD is neither a standard error nor a confidence interval. In the noiseless sweeps, the eight stored repetitions are identical and add no independent observations.

**Threshold crossing.** If (e_0>\varepsilon), the point is absent. Otherwise let (j) be the first index with (e_j>\varepsilon). All earlier sampled values meet the threshold, and linear interpolation gives

```math
\eta_\varepsilon=\eta_{j-1}
  +\frac{\varepsilon-e_{j-1}}{e_j-e_{j-1}}(\eta_j-\eta_{j-1}).
```

The denominator is positive because (e_{j-1}\le\varepsilon<e_j). Equality at a knot is allowed. A later decrease does not move the first crossing. If no point is above threshold, report the last noise level as right-censored, not an inferred tolerance beyond the tested interval. Averaging individual seed crossing locations would compute a different object. Tests include an explicit example where those two orders disagree.

**Differentiation.** Simulator responses remain on the autograd graph along learned query paths. Clean target labels are detached, as in the supplied training code. Hat/tent/ReLU/clipping maps are not differentiable at their breakpoints; smooth-point checks avoid those locations. Initial zero query output layers can initially block gradients into preceding query layers; after output weights move, those paths can train. Tests verify updates to both query-map layers and decoder weights. No differentiability assertion is made at clipping/tent kinks or the Bernoulli threshold.

**Constructed controls.** `compiled_queries.py` inserts prescribed query rules into the tested query architecture and transfers decoder weights from separately trained prescribed-policy models. These controls address representability; they are not evidence that training discovered those query weights.

## Exact versus numerical guarantees

| Property | Meaning of the check | Limit |
| --- | --- | --- |
| Source/configuration preservation | Original file SHA-256 values and all manifest bytes match | Hash identity is provenance, not proof of mathematical correctness |
| Query budget and mask layout | Integer call counts, tensor shapes, and masks tested directly | Tests cover the selected interfaces and budgets |
| Recorded array summaries | All 6,348 available means recompute exactly in the checked NumPy environment | Original frontier arrays remain unavailable |
| Replayed predictions/metrics | Explicit absolute-error comparison or stricter bitwise comparison | Bitwise replay failed on this host; numerical residuals are reported |
| Seeded randomness | Same original seeds and stream separation; deterministic repeated local calls tested | Does not guarantee cross-platform bitwise training |
| Mathematical equations | Direct source mapping plus independent special-case/gradient tests | Finite tests do not prove every real input or theoretical theorem |
| Empirical frontier | Piecewise-linear first crossing of recorded mean errors | Not a confidence bound, worst-case theorem, or fitted asymptotic scaling law |

## Time and memory

For fixed history capacity (S), query count (N\le S), batch size (B), and (G) reconstruction locations, inference costs approximately

```math
O\!\left(BN(3S\cdot32+32^2)+BG((3S+1)\cdot64+2\cdot64^2)\right)
```

multiply-add operations, in addition to task evaluations. History storage is (O(BS)); the unrolled differentiable rollout retains intermediate states during training. Evaluation processes 32 task/rollout pairs at a time. The original auxiliary close-pair diagnostic explicitly forms an (O(BN^2)) distance tensor. It is modest at (N\le26), but matters before extending this code to much larger budgets. There is no exponential enumeration of task families. Array auditing streams one NPZ file at a time; manifest verification is linear in total supplied bytes. Measured command timings are in [the validation report](validation.md).

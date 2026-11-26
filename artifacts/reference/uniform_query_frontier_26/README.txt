TWENTY-SIX-SLOT QUERY FRONTIER

Purpose and phases
  First compare query budgets 20 and 26 using the same 26-slot networks.
  The protocol is frozen before examining either pilot result. If the
  recorded pilot criterion passes, complete budgets 3, 4, 5, 6, 8, 10, 12,
  14, and 16 under the identical protocol. The six pilot models then form
  part of the 33-model study, without retraining or changing checkpoints.
  The earlier uniform_query_frontier directory remains unchanged.

Criterion fixed before training
  At each error threshold 0.10, 0.15, 0.20, and 0.25, the first-crossing
  tolerance of the mean error must increase from 20 to 26 queries. At
  least two of the three individual seeds must also improve at each
  threshold, and all corresponding crossings must be bracketed.
  All seeds are retained. No retries, smoothing, or extrapolation are used.
  The criterion decides whether to extend this exploratory study. It is
  distinct from checkpoint selection, which uses validation data only.

Common protocol
  Task: value hats with radius 0.04 and the fixed fourth iterate of the
  tent map. The latent address is uniform on [2/3,1], and the independent
  scalar controlling the moving-hat height is uniform on [0,1].
  Seeds: 0, 1, 2. All agents train from fresh initialization.
  Architecture: 26 history slots; 17,122 trainable parameters at every
  query budget. Two hidden ReLU query layers of width 32, three hidden
  ReLU decoder layers of width 64. History padding has a validity mask.
  Only observed locations and responses enter the inference query map.
  Guidance: 1,500 updates of 128 fresh functions, totaling 192,000.
  Joint learning: 10,000 updates of 128 fresh functions, totaling 1,280,000.
  Training and validation observation noise SD: 0.08.
  Guidance targets query two at 1/4 and subsequent queries at the address;
  targets enter the training loss only. Guidance trains only the query map.
  Guidance Adam learning rate: 0.001.
  Joint Adam initial decoder/query rates: 0.001/0.0003, with cosine decay
  across all 10,000 updates to 0.00003. Query gradients are frozen for the
  first 250 updates. Joint gradient norm clipping is 10.
  Loss: half mean squared error plus half the mean of the four largest
  sampled squared errors for each function.
  Model selection: smallest validation mean grid-maximum absolute error
  among steps 0, 1000, ..., 10000. Every run finishes all 10,000 updates.
  Validation: 128 tasks, four noise repetitions, 129 grid points plus
  exact hat landmarks, always with observation noise SD 0.08.

Randomness and comparisons
  Within a seed, every budget shares the initial trainable weights and
  the random streams for tasks, prediction coordinates, and observation
  noise. Fresh tasks and noise are generated at every training update.
  All new budgets share prefixes of the same 26-slot noise array.
  The first 14 noise draws retain the older study's random streams;
  later draws differ from the earlier 20-slot study because the size of
  the extra-noise array changes. Comparisons within this study are paired.
  The old 20-slot frontier is never mixed into the new 26-slot frontier.

Evaluation and frontier
  Evaluate each frozen, validation-selected model at 63 noise levels:
  0, 0.005, ..., 0.30, with 0.001 and 0.0025 also included.
  Each level uses 512 held-out tasks and eight noise repetitions. Tasks
  and standard Gaussian noise arrays are shared across conditions.
  In every rollout, take the maximum absolute reconstruction error over
  257 equally spaced coordinates plus the three hat centers, a +/- 0.02,
  and a +/- 0.04, clipped to [0,1]. Then average over tasks, repetitions,
  and training seeds. Standard deviations are across the three seed means.
  Tolerance is the first crossing of the mean error at each threshold,
  linearly interpolating only between adjacent measured noise levels.
  All lower tested noise levels must meet the threshold. A clean-error
  failure is recorded as unattained; a tolerance beyond the evaluated
  noise range is recorded as right-censored.
  The established evaluator retains its auxiliary fields for reproduction;
  this study adds no query-location or sampling-strategy analysis.

Checks and output files
  Implementation checks verify physical query counts, causal query maps,
  finite gradients, parameter counts, masks, identical initial weights,
  and paired pilot training data/noise in both training stages.
  Summarization checks all stored per-task metric arrays, configurations,
  checkpoint hashes, and completed 10,000-update training histories.
  Audit replays every selected checkpoint on validation and at test noise
  0.08. It also compares spatial grids of 257 and 1,025 points on 128 tasks
  and four repetitions per model at noise 0, 0.08, and 0.16.
  config.json freezes the protocol and training source hashes.
  pilot/decision.json records the outcome of the stated pilot criterion.
  pilot/ contains an immutable snapshot of the pilot summaries.
  models/ contains selected checkpoints; resume/ contains final training
  states, including optimizer and RNG states. rows/ and per_task/ contain
  the measured conditions and individual task results.
  The top-level summary.json and frontiers.json describe the completed
  phase. Budgets and training counts are also recorded in audit.json.

Commands (from Experiments/agentic_pilot)
  python uniform_query_frontier_26.py --mode check
  python uniform_query_frontier_26.py --mode run --scope pilot --workers 6
  python uniform_query_frontier_26.py --mode audit --scope pilot --workers 6
  If pilot/decision.json has passed=true:
    python uniform_query_frontier_26.py --mode run --scope full --workers 6
    python uniform_query_frontier_26.py --mode audit --scope full --workers 6
    python uniform_query_frontier_26_finalize.py
  python uniform_query_frontier_26_report.py
  cd uniform_query_frontier_26
  pdflatex -interaction=nonstopmode -halt-on-error report.tex
  pdflatex -interaction=nonstopmode -halt-on-error report.tex

  The pilot commands are for the initial six-model phase. Once the full
  phase is complete, use --scope full to resume or reproduce summaries;
  the saved pilot snapshot remains available in pilot/. Completed runs
  are checked and reused without changing their checkpoints. To rerun
  training from scratch, copy the sources and required earlier inputs
  into a fresh workspace without this study's output directory.

Dependencies
  Python with PyTorch, NumPy, and Matplotlib; LaTeX for the report PDF.
  Training versions are recorded in config.json.
  Python helpers: agentic.py, noise_study.py, query_budget.py,
  training_noise.py, query_noise_frontier.py, query_scaling.py,
  uniform_query_frontier.py, and uniform_query_frontier_report.py.
  The earlier uniform_query_frontier/config.json supplies the base protocol.
  The implementation check also reads the earlier n8/n14 seed-0 models in
  query_budget_extended/models. Earlier data are otherwise read only.

Completed results
  The pilot passed the criterion above. All 33 models have now finished
  the same training schedule, including the original six pilot models.
  All 2,079 model/noise conditions are evaluated. All 8,316 saved metric
  arrays agree with the reported means. Every selected checkpoint replays
  its validation and noise-0.08 test results exactly. The 99 spatial-grid
  checks raise mean error by at most 0.0048 when moving to 1,025 points.
  All 4,144 recorded earlier-study artifacts remain unchanged.

  Mean tolerated noise:
  Queries       error 0.10     error 0.15     error 0.20     error 0.25
      3              --             --             --             --
      4              --             --         0.0311         0.0576
      5              --         0.0298         0.0602         0.0871
      6              --         0.0531         0.0816         0.1082
      8         0.0433         0.0782         0.1059         0.1332
     10         0.0573         0.0926         0.1219         0.1497
     12         0.0655         0.1025         0.1335         0.1628
     14         0.0668         0.1079         0.1403         0.1707
     16         0.0743         0.1150         0.1467         0.1769
     20         0.0716         0.1159         0.1496         0.1815
     26         0.0764         0.1275         0.1650         0.1992

  The mean frontiers at error 0.15, 0.20, and 0.25 increase at every
  successive feasible budget. The error-0.10 frontier dips from 16 to 20
  queries, then reaches its largest tolerance at 26. All three seeds
  improve from 20 to 26 at the three higher thresholds. At error 0.10,
  two improve and one decreases by 0.000112 in noise SD.
  The relative gains from 20 to 26 in mean tolerance are 6.7%, 10.0%,
  10.3%, and 9.7% at the four respective thresholds.
  Mean clean error from budgets 10 to 26 remains between 0.058 and 0.066;
  mean error at noise 0.16 falls from 0.268 to 0.193 across that range.
  findings.json and protocol_comparison.json record the numerical details.

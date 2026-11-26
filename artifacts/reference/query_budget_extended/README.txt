EXTENDED QUERY-BUDGET STUDY

Budgets: 3, 4, 5, 6, 8, 10, 12, 14 actual observations.
Noise standard deviations: 0, .02, .08; targets remain clean.
Task families, K=4, delta=.04, supervision, and training-update budgets match
the previous query-budget study. Training and testing use matched noise.

The self-contained query_budget_report.tex/.pdf describes the mathematical
setup, architectures, evaluation and interpretation. All reported errors
take the spatial maximum before averaging noise repetitions, tasks and seeds.

WHAT CHANGED

All fresh models now use 14 padded observation pairs plus 14 validity bits.
The shared query map receives 42 coordinates; the decoder also receives the
prediction location, for 43 coordinates. Query-map hidden widths remain 32,
32; the learned-query decoder has three hidden layers of width 64. There are
13,666 trainable parameters at every budget. The grid decoder uses width 72
and 13,753 parameters, a difference of less than 1%.

We train all eight budgets afresh, including 3, 6 and 12. Previous trained
network results are not mixed into the new curves. The original script is
preserved as query_budget_original.py and its outputs in query_budget_study/.

Frozen original three-query policies retain their old architecture and
weights. Their previous 3/6/12 measurements can be reused because all test
tasks and noise draws for calls 1-12 are preserved exactly. Calls 13-14 use
a new independent Gaussian stream. These frozen comparisons are mechanistic
controls, separate from comparisons between freshly trained architectures.

Balanced repetition counts sum to the physical query budget. With N=3q+r,
0 <= r < 3, the first r logical stages get q+1 measurements and the remaining
stages get q. Thus budgets 3/4/5/6/8/10/12/14 use:
  (1,1,1), (2,1,1), (2,2,1), (2,2,2), (3,3,2), (4,3,3), (4,4,4), (5,5,4).
The first-cue allocation is (N-2,1,1); the final-query allocation is (1,1,N-2).
At N=4, first-cue and balanced allocations are identical. Responses are
averaged before the next logical query is selected. Every measurement counts.

EXPERIMENT SIZE AND TRAINING

Main: 432 models = 8 budgets x 3 noise levels x 2 families x 3 methods x 3 seeds.
Methods: fixed spatial grid, learned queries using reconstruction alone,
and guided queries with address pretraining followed by joint reconstruction.
All start at the same fixed grid for the given budget: 0, 1/4, then the centers
of N-2 equal cells in the address interval [2/3,1]. Learned later queries may
move anywhere in [0,1]. No latent coefficients, target location, or tent-map
feature enters the query map at inference.

Matched training controls: 84 guided value models = 7 budgets above three x
2 nonzero noise levels x 2 allocations (first, balanced) x 3 seeds. The same
14-slot shared-map architecture selects three logical locations from averaged
responses; the decoder receives these three pairs with padding. Its parameter
count equals that of free-query agents. Averaging has no trainable parameters.

Training uses 5000 reconstruction updates, batch size 32, decoder learning
rate .001, query learning rate .0003, cosine decay to .00003, gradient clipping
at 10, and a 250-update initial query freeze. Guided pretraining adds 1500
updates, batch size 128 and learning rate .001. Its targets are location 1/4
for the second query and the true moving center for later queries. Targets
enter only a loss; no query is replaced by a teacher-provided location.

Each task's reconstruction loss gives equal weight to mean squared error
and the mean of the four largest squared errors. Prediction locations are
24 uniform samples, eight static locations [0,.01,.03,.21,.23,.25,.27,.29],
and nine equally spaced offsets from a-1.5*delta to a+1.5*delta, clipped to
[0,1]. Gradients pass through the differentiable simulator during training.

Validation uses 128 separate tasks and four noise repetitions every 1000
updates. The checkpoint with smallest mean grid-maximum error is evaluated
on 512 held-out tasks and eight noise repetitions. There are three training
seeds. Error uses 257 uniform grid points plus 0, 1/4, the moving center a,
and a +/- delta, a +/- delta/2, clipped to [0,1]. Reported deviations are
standard deviations of the three seed means.

SEEDS

Test task seed: 20261006; validation task seed: 911.
Test noise seeds: calls 1-3, 284001; 4-12, 485001; 13-14, 485002.
Validation noise seeds: calls 1-3, 184001; 4-12, 385001; 13-14, 385002.
Training seeds: weights 4200+s, tasks 60000+s, observation noise 98000+s.
Pretraining seeds: tasks 33000+s, observation noise 43000+s.
Here s is the model seed (0, 1 or 2). Training draws all 14 noise columns
before taking a budget prefix; evaluation prefixes are likewise paired.

REPRODUCTION (from the extracted project root)

  python -m pip install -r Experiments/agentic_pilot/requirements.txt
  python Experiments/agentic_pilot/query_budget.py --mode check
  python Experiments/agentic_pilot/query_budget.py --mode train --workers 6
  python Experiments/agentic_pilot/query_budget.py --mode repeat
  python Experiments/agentic_pilot/query_budget.py --mode train-repeat --workers 2 --families value --methods guided --budgets 4 5 6 8 10 12 14 --levels .02 .08 --allocations first balanced
  python Experiments/agentic_pilot/query_budget.py --mode inspect
  python Experiments/agentic_pilot/query_budget.py --mode summarize

Completed jobs are resumed. To retrain everything, work in a second extracted
copy and rename query_budget_extended before starting; the script recreates
the output directory. A different training-step count cannot be mixed into
completed runs. --no-summary skips shared report outputs when running the
disjoint train, train-repeat and repeat jobs concurrently; run summarize
after all jobs finish. --workers controls CPU parallelism. No GPU is needed.

The Python dependencies are agentic.py, noise_study.py and query_budget.py,
located together. Fresh training needs results/config.json. Frozen comparisons
and checks additionally need results/models/, noise_study/models/, and
noise_study/results.json. The handoff archive includes these files. Install
requirements.txt on another machine; local .deps directories are excluded.

OUTPUTS

config.json, checks.json, audit.json: settings and completed validation.
rows/, results.json/.csv, summary.json: per-model and seed-averaged metrics.
per_task/: arrays of rollout metrics, shape (8,512).
models/, histories/, training/: 516 newly trained models and their records.
examples/: actual observed histories for the first 12 test tasks, first noise
repetition, selected by test order rather than performance.
query_budget.png/.pdf: reconstruction error across all eight budgets.
matched_repetitions.png/.pdf: freshly trained free versus repeated queries.
repetition_fixed/guided/oracle.png/.pdf: frozen original policies.
budget_gains.json: paired per-seed improvements over three calls.
matched_comparisons.json: paired per-seed comparisons of free and repeated
queries, with positive reductions favoring free queries.
policy_diagnostics.json: query locations, hit rates and initial-miss recovery.
trajectories/: all histories for guided four- and six-query value agents at
noise .02. query_examples.png/.pdf shows the first four test tasks for seed 0
of the four-query condition, to examine what a single extra query can do.
budget_tables.tex: generated numerical tables used by the LaTeX report.
query_budget_report.tex/.pdf: the self-contained report following math_style.md.

Compile the report twice with pdflatex from this directory.

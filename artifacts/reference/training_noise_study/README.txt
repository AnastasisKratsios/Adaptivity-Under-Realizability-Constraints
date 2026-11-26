TRAINING NOISE, QUERY PRETRAINING, AND QUERY BUDGET

The self-contained LaTeX/PDF report explains the tasks, comparison, results,
and interpretation. This study separates three different noise choices:
  p: response noise during supervised query-map pretraining;
  t: response noise during joint reconstruction training;
  eta: response noise during evaluation with frozen weights.
Noise is independent Gaussian noise added to observed function responses.
Target functions and reconstruction labels remain clean. Noise is not
added to query locations, address supervision targets, or model weights.

DESIGN

Query budgets: 3, 4, 5, 6, 8, 10, 12, 14 physical function calls.
Task families: value and address; fixed tent-map depth K=4, hat radius .04.
Three model seeds: 0, 1, 2.
Guided agents use seven (p,t) combinations:
  (0,0), (0,.02), (.02,0), (.02,.02), (0,.08), (.08,0), (.08,.08).
For each nonzero noise level, these provide a 2-by-2 stage comparison.
Mixed nonzero pairs (.02,.08) and (.08,.02) are not trained.
Unguided agents and fixed-grid controls use t = 0, .02, .08 and have no
query pretraining. All 624 models are evaluated at each of nine levels:
  eta = 0, .001, .0025, .005, .01, .02, .04, .08, .16.
This gives 5616 per-seed measurements, or 1872 three-seed conditions.
There are 432 reused checkpoints and 192 newly trained stage controls.

The complete study uses a common 14-slot history representation. At each
budget the guided and unguided networks have 13666 trainable parameters;
the grid decoder has 13753. Budgets are trained separately. Inference
weights stay fixed; only the observed history changes across queries.
The agent is not told the noise level, latent task coefficients, target
address, or a tent-map feature. Query pretraining uses address labels only
in the loss, and actual queries always follow the observed history.

TRAINING AND SELECTION

All new models use the earlier study's training loop, initial weights,
task draws, noise draws, and update budgets, with p and t separated.
Pretraining: 1500 updates; batch 128; Adam learning rate .001; decoder
unchanged. Location targets: .25 for query 2 and true center a thereafter.
The per-task pretraining loss is (x_2-.25)^2 plus the mean of (x_j-a)^2
over j=3,...,N, averaged over the batch.
Joint training: 5000 updates; batch 32; Adam learning rate .001 for the
decoder and .0003 for the query map; cosine decay to .00003; gradient
clipping at 10; query map frozen for the first 250 joint updates.

The reconstruction loss is half mean squared error and half the mean of
the four largest squared errors per task. Prediction points are 24 uniform
samples, eight static points [0,.01,.03,.21,.23,.25,.27,.29], and nine evenly
spaced offsets from a-1.5*delta to a+1.5*delta clipped to [0,1]. The simulator
is differentiated during training. Address labels and prediction grids
are supervision, not additional information supplied at inference.

Validation: 128 tasks, four noise repetitions, noise SD t; every 1000
updates including steps 0 and 5000. The smallest mean grid-maximum error
selects a single checkpoint, held fixed across all nine test noise levels.
Changing t also changes the matching validation noise. Comparisons of p
at fixed t keep validation conditions fixed. There is no selection using
test noise or test errors, and no failed seeds are discarded.

EVALUATION AND RANDOMNESS

512 tasks and eight independent observation-noise repetitions per task.
Prediction error uses 257 uniform points, 0, .25, a, and clipped
a +/- delta and a +/- delta/2. The spatial maximum is taken before averaging
noise repetitions and tasks, then model seeds. Standard deviations are of
the three model-seed means, not standard errors over all rollouts.
All twelve metrics and the underlying arrays are retained. Query diagnostics
record per-stage hit rates and recovery after missing in the first three
queries at test SD 0, .02, .08. Geometric hits count beta=0 address tasks.

Test task seed 20261006; validation task seed 911.
Test noise seeds: calls 1-3, 284001; calls 4-12, 485001; 13-14, 485002.
Validation noise seeds: 184001, 385001, 385002 for those same groups.
Initial weights 4200+s; joint task stream 60000+s; joint noise 98000+s;
pretraining task stream 33000+s; pretraining noise 43000+s.
All training draws include 14 noise columns before taking the budget prefix.
The same standard Gaussian draws are scaled to each test noise level.
The task suite is held out from training but was used in earlier analyses;
the report does not present it as a new confirmation sample.

FILES AND REPRODUCTION

Five Python files must remain together in Experiments/agentic_pilot:
  agentic.py, noise_study.py, query_budget.py,
  training_noise.py, training_noise_report.py.
No GPU is required. Install packages with:
  python -m pip install -r Experiments/agentic_pilot/requirements.txt

From the project root, using the included checkpoints:
  python Experiments/agentic_pilot/training_noise.py --mode check
  python Experiments/agentic_pilot/training_noise.py --mode evaluate --workers 6
  python Experiments/agentic_pilot/training_noise.py --mode inspect --workers 6
  python Experiments/agentic_pilot/training_noise_report.py

Completed jobs resume after checking their configuration and checkpoint
hashes. --source reused or --source new selects one group of checkpoints.
--families and --budgets allow smaller runs. Do not run overlapping jobs
against the same output files. --mode summarize safely summarizes completed
rows, while training_noise_report.py requires the full completed study.

To reproduce all training in a fresh extracted copy, first rename
query_budget_extended and training_noise_study if present, preserving supplied
results, then run:
  python Experiments/agentic_pilot/query_budget.py --mode train --workers 6 --no-summary
  python Experiments/agentic_pilot/training_noise.py --mode check
  python Experiments/agentic_pilot/training_noise.py --mode train --workers 6
  python Experiments/agentic_pilot/training_noise.py --mode evaluate --workers 6
  python Experiments/agentic_pilot/training_noise.py --mode inspect --workers 6
  python Experiments/agentic_pilot/training_noise_report.py
Restore the supplied report's .tex source before compiling it. Its numeric
tables and figures are regenerated by training_noise_report.py; narrative
text should be checked if a different software version changes the results.

To compile the report, run pdflatex twice from training_noise_study:
  pdflatex -interaction=nonstopmode -halt-on-error training_noise_report.tex

The handoff contains only the main checkpoints needed from the preceding
study, not its separate repetition experiments. New training outputs are
isolated in training_noise_study. Earlier reports and archives are preserved.
Config files record dependency versions. PyTorch/NumPy versions, hardware,
and thread settings can affect exact reproducibility across machines.

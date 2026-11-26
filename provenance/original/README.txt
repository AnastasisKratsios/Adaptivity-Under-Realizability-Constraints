REPRODUCIBILITY PACKAGE FOR THE TMLR NUMERICAL SECTION

Extract all three archives into the same parent directory:
  reproducibility.zip
  reproducibility_frontiers_value.zip
  reproducibility_frontiers_address.zip
Each archive contains paths beginning with reproducibility/. Merge that common
folder when extracting. Each archive is below 100 MB. All three are required
for the full audit, checkpoint replay, figures, and from-scratch reproduction.
The local reproducibility/ folder already contains the complete combined set.

Run commands from this directory. Scientific code and data paths are relative
to the package location. No original D: drive, private dataset, or external
experiment directory is needed. Install the Python dependencies below.

CONTENTS AND SCOPE

Experiment 1 compares fixed, adaptive, guided, and prescribed policies for
simple and oscillatory value and address tasks. All 48 trained checkpoints,
measurements and histories, plus six constructed-query controls, are included.
The noiseless query-budget extension adds 288 agents: four families, three
methods (fixed grid, adaptive, guided), eight budgets from 3 to 14, and three
seeds. The 144 simple-task agents are new; the 144 oscillatory-task agents
are reused from the earlier clean budget study. All checkpoints, histories
and 3,456 metric arrays are included. The architecture and training schedule
are fixed across budgets within each method, and each budget is trained
separately. At zero noise the eight stored repetitions are identical.
noiseless_task_sweeps/results.json resolves every file within this package.

Experiment 2 compares clean and noisy query pretraining and joint training.
The figure uses noise SD 0.02 and 0.08, eight budgets from 3 through 14, and
three seeds. All 168 guided checkpoints needed for these curves are included.
Six grid/adaptive checkpoints supply the additional 14-query comparison.
All 198 selected model/noise conditions include individual-task arrays.

Experiment 3.1 compares three free queries, four calls repeating the first cue,
and four free queries at noise SD 0.02. The three additional repeated-cue
checkpoints and all nine conditions are included; free-query checkpoints are
shared with Experiment 2. Reported fourth-query example traces are retained.

Experiment 3.2 compares adaptive frontiers across four task families. There
are 132 agents: four families, eleven budgets (3,4,5,6,8,10,12,14,16,20,26),
and three seeds. Each agent has 26 history slots and 17,122 parameters. Both
training stages and validation use noise SD 0.08. One selected checkpoint per
agent remains fixed across 63 test noise levels, giving 8,316 model/noise
evaluations. Each evaluation contains 512 tasks and eight noise repetitions.
Spatial grid maxima precede averaging; mean errors across the three seeds
precede frontier crossings. No measured budget or seed is discarded.

task_family_scaling/ contains the adaptive selection, summaries, frontiers,
132 training records and a portable selection.json. The 33 oscillatory-value
checkpoints, histories, and 2,079 error arrays are reused directly from
uniform_query_frontier_26/ without duplication. The remaining 99 checkpoints
and histories are in task_family_scaling/. Their 6,237 grid-maximum arrays are
packed by model into 99 NPZ files: grid_sup has shape (63,8,512), with the
corresponding noise_levels vector. Float32 values are preserved losslessly.
selection.json resolves every checkpoint, history and error array locally.
The original row metadata for all 8,316 conditions is retained in results.json.

Scientific training modules and configuration files are frozen copies.
The broader historical config describes fixed-policy controls and an early
conjecture; that conjecture was rejected in the final interpretation. The
manuscript selection contains only the four adaptive families, documented in
selection.json and source_manifest.json. Fixed/supplied-policy diagnostics
and their weights are not needed for any reported figure and are not included.
The identity and oscillatory rules use internal IDs simple_value/hard_value
and simple_address/hard_address; figure labels use simple/oscillatory.

All selected weights and reported metric arrays are retained in the archives.
Archives omit final optimizer states, auxiliary rollout traces, caches,
regenerable figure copies, and an obsolete workspace preservation manifest.
The local folder may retain some historical auxiliary files. These omissions
affect resuming original optimizer states, not evaluation or fresh training.
Rejected narrow-spike and 56-query runs are outside the package.

SOFTWARE

Training used CPU PyTorch 2.14.1+cpu and NumPy 2.5.3. Figures use Matplotlib
3.11.2. Each process uses one PyTorch thread. No GPU is required.
requirements-pinned.txt records these versions; requirements.txt retains the
original broader compatibility bounds. Create a Python environment, then run:

  python -m pip install -r requirements-pinned.txt

Use CPU PyTorch for the closest arithmetic match. The verification commands
fail on numerical mismatches instead of replacing delivered measurements.
Package checks used the installed scientific libraries through PYTHONPATH;
all model/data inputs were loaded from this package. Libraries are not bundled.

FAST RECONSTRUCTION AND CHECKS

  python reproduce.py --mode sources
  python reproduce.py --mode figures
  python reproduce.py --mode replay --quick
  python reproduce.py --mode audit

Figures mode regenerates the five current manuscript figures as PDF/PNG:
address_queries, noiseless_query_errors, noise_and_budget, query_recovery,
adaptive_frontiers_by_family.
It also rebuilds the earlier value-only frontier for provenance. No training
is performed. The adaptive figure uses a 2x2 layout, one family per panel,
with colors distinguishing error thresholds 0.10, 0.15, 0.20, and 0.25.
Lines connect measured budgets; no scaling law is fitted. Generated table
macros are in generated/result_tables.tex. AdaptiveFrontierRows contains the
four families at budgets 14 and 26; older macro names retain historical
experiment numbering. The previously included figures remain unchanged.

The quick replay covers six legacy representatives and one 26-query seed-zero
agent per task family, plus one clean three-query guided agent per family.
The adaptive replay checks checkpoint validation scores
and bitwise equality of all 4,096 test errors at noise SD 0.08. The full audit
checks all delivered metric arrays and independently reconstructs the frontier
summaries/crossings, selected checkpoint hashes and complete training histories.
The audit does not alter weights or measurements. Verification records are
written under verification/.

For all saved checkpoints at noise SD 0.08, or every frontier noise level:

  python reproduce.py --mode replay
  python reproduce.py --mode replay --all-noise

The latter is substantially more expensive. To check only the four-family
frontier independently:

  python adaptive_frontiers.py --mode audit
  python adaptive_frontiers.py --mode replay --quick
  python adaptive_frontiers.py --mode replay
  python adaptive_frontiers.py --mode figures

To audit, replay or plot only the noiseless budget sweep:

  python noiseless_budgets.py --mode audit
  python noiseless_budgets.py --mode replay --quick
  python noiseless_budgets.py --mode replay --workers 3
  python noiseless_budgets.py --mode figures

The portable wrapper imports the frozen noiseless_task_sweeps.py and uses
the original query_budget.py training and evaluation functions unchanged.
It recreates the exact original mean and standard-deviation summaries.

To exercise training cheaply in an untouched package copy:

  python reproduce.py --mode smoke

The smoke test performs two guidance and two joint updates with small batches.
It is an implementation check, not scientific evidence. Remove the bundled
verification/smoke/ in that separate copy before rerunning; the command refuses
to overwrite an existing smoke run.

TRAINING FROM SCRATCH

  python reproduce.py --mode train --workers 3 --output fresh_run

Choose a new output directory. The wrapper creates a separate workspace with
frozen sources/configurations, trains and evaluates all reported conditions,
and leaves delivered measurements unchanged. It runs 645 training jobs:
48 for the three-query comparison, 288 for the noiseless budget sweep,
174 for Experiment 2, three extra repetition models, and 132 frontier models.
Twenty-four clean guided value conditions occur in both the sweep and the
noise study; fresh reproduction trains these in their respective folders.
Six constructed-query controls are also recreated. The
six free-query recovery models are shared with Experiment 2. These runs are
expensive; --workers controls CPU parallelism. No pilot threshold discards a
reproduced seed. Original training functions are called without modification.

After completion:

  cd fresh_run
  python reproduce.py --mode figures

To reproduce only one part in a new workspace:

  python reproduce.py --mode train --experiment 1 --workers 3 --output fresh_exp1
  python reproduce.py --mode train --experiment 2 --workers 3 --output fresh_exp2
  python reproduce.py --mode train --experiment 3 --workers 3 --output fresh_exp3

Experiment 3 includes recovery and all four adaptive frontier families. The
33 oscillatory-value models are trained by their original driver; the other
99 models use the frozen expanded-study driver. Checkpoint weights are not
copied into fresh runs. Configurations, budgets, seeds, update counts and
random-stream definitions remain unchanged. Partial runs cannot build the
combined figures until the other experiment data are also available.

SOURCE HISTORY AND PORTABILITY

source_manifest.json records frozen source hashes and selected conditions.
training_noise_study/config.json references an earlier agentic.py; its exact
copy is historical_sources/agentic_training_noise.py. The current file adds
identity value/address branches and their prescribed query rules. Existing
oscillatory branches retain identical computations, verified by replay.
The two frontier configuration hash maps match current frozen sources.

Use reproduce.py for the portable selected study. Original standalone drivers
sometimes expect omitted fixed-policy studies or historical workspace audits.
Their sources remain unchanged for provenance. The portable wrapper invokes
training/evaluation functions directly and performs the relevant data checks.
Optional legacy .deps search paths in agentic.py are unused after dependencies
are installed into the active Python environment. No .deps directory is needed.

To install the five current generated PDFs into the supplied manuscript:

  python reproduce.py --mode install-assets --output ../figures/numerical

Supply the destination explicitly if a fresh run is stored elsewhere. Generated
table macros preserve historical names; use AdaptiveFrontierRows for the updated
frontier table and retain the manuscript's labels for other tables.

VALIDATION RECORDS

The new adaptive audit verifies 132 checkpoint hashes and training histories,
8,316 grid-maximum error arrays, 2,772 summary rows, and 704 frontier records.
Every reconstructed summary/frontier equals the original adaptive selection.
Original complete-study checkpoint replay records are preserved as the filtered
132-agent checks/original_checkpoint_replay.json. All 132 selected checkpoints were also replayed in the portable package: their
validation scores and all test errors at noise SD 0.08 matched exactly. Portable
replay records in verification/ give the complete model list.
Legacy verification records remain available. No scientific model was retrained
for packaging and not every test noise level was reevaluated from its checkpoint.
All saved errors at all 63 noise levels were independently checked against the
reported means and frontier crossings. See JSON records for exact check counts.
The added noiseless audit verifies 288 checkpoint hashes, all 3,456 metric
arrays, and all 96 three-seed summary rows. In the original completed sweep,
every validation score and test metric array was reproduced exactly by
reloading all 288 checkpoints. The portable package retains that record and
adds its own source/data audit and representative replay checks.

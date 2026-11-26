NOISELESS QUERY-BUDGET COMPARISON ACROSS FOUR TASK FAMILIES

Plan fixed before the new runs
  Add simple value and simple address tasks to the existing noiseless
  oscillatory value/address budget comparison. Keep all earlier agents.
  Methods: predetermined grid, adaptive, guided adaptive.
  Budgets: 3,4,5,6,8,10,12,14. Seeds: 0,1,2.
  144 new simple-task agents; 144 reused oscillatory-task agents.
  Pretraining, joint training, validation, and testing all use zero noise.

The frozen original query_budget.py training function is called directly.
Guidance: 1,500 updates, batch128. Reconstruction: 5,000 updates, batch32.
Architecture: 14 padded slots; adaptive/guided13,666 parameters, grid13,753.
All seeds and reversals are retained; no performance-based retraining.
The reference check retrains one complete original oscillatory-value model
and compares every selected weight bitwise to the old checkpoint.

Run from Experiments/agentic_pilot with the original scientific dependencies:
  python noiseless_task_sweeps.py --mode check
  python noiseless_task_sweeps.py --mode run --workers 8
  python noiseless_task_sweeps.py --mode audit
  python noiseless_task_sweeps.py --mode replay --workers 8
  python noiseless_task_sweeps_report.py

Completed training jobs are cached; an interrupted unfinished individual
job restarts from its original initialization. Reference/source paths are
relative to this experiment directory. The earlier query_budget_extended
and training_noise_study files are read only and are needed for the reused
agents. No manuscript or submission package is altered by these sweeps.

The fixed grid is a coverage control, not Experiment1's learned fixed queries.
This is a comparison of separately trained query budgets, with identical
architecture and schedule within each method; it is not a single frozen
agent evaluated at different stopping times. Historical noise repetitions
are identical at zero noise and add no independent observations.

Outputs
  models/,histories/,training/,rows/,per_task/: new simple-task runs.
  results.json: combined per-seed records with local source paths and hashes.
  summary.json: three-seed means/standard deviations for all curves.
  checks/: frozen-protocol, array and exact checkpoint-replay verification.
  noiseless_query_errors.pdf/.png: four-panel figure after completion.
  report.pdf/.tex/.html: results, interpretation and self-contained protocol.
  report_provenance.json: source and output hashes.

Completed 9 October 2026
  All 144 new runs completed, with 144 unchanged oscillatory-task agents.
  Combined study: 12 curves and 96 three-seed curve points.
  Every source/checkpoint hash and all 3,456 saved metric arrays passed
  the audit. Reloading all 288 checkpoints reproduced every validation
  score and all test metric arrays exactly.

Principal findings
  Simple value: low error at three calls; no consistent gain from more calls.
  Simple address: adaptive/guided errors are 0.070/0.061 at three calls,
    and 0.076/0.059 at fourteen. Grid error drops from 0.409 to 0.074.
  Oscillatory value: unguided adaptive error drops from 0.245 to 0.095;
    guided agents already reach 0.055 at three calls.
  Oscillatory address: guided error drops from 0.481 to 0.073.
  These are mean maximum errors; full seed variability is in the figure,
  table and summary.json. Some errors increase at larger query budgets.

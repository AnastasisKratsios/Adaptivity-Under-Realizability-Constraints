# Adaptivity Under Realizability Constraints
### Comparing In-Context and Agentic Learning

[Anastasis Kratsios](https://anastasiskratsios.github.io/) · [A. Martina Neuman](https://sites.google.com/view/a-martina-neuman/home?authuser=0) · [Philipp Petersen](http://www.pc-petersen.eu/)

**[Read the paper](https://arxiv.org/abs/2605.04995)** · [Reproduction guide](docs/reproducing.md) · [Mathematics → code](docs/mathematics.md) · [Validation report](docs/validation.md)

Code, saved checkpoints, measurements, and figures for studying **when adaptive queries help—and how that changes when query selection and reconstruction must be implemented by ReLU networks.** The numerical experiments compare simple and oscillatory value/address tasks, then investigate observation noise and additional queries.

The scientific sources and all supplied reference files are preserved byte for byte. A small command interface handles the organized layout and creates separate workspaces for new runs.

## Start here

| Your goal | Command | What it establishes |
| --- | --- | --- |
| See available and missing inputs | `python reproduce.py status` | Package coverage; no scientific dependencies needed |
| Check the delivered numerical records | `python reproduce.py audit` | File hashes, 6,348 metric-array means, seed statistics, and available frontier aggregates |
| Rebuild the pictures | `python reproduce.py figures` | Six PNG/PDF figures from recorded measurements, summaries, and plot data |
| Re-evaluate representative models | `python reproduce.py replay --comparison numerical --atol 1e-5` | Numerical checkpoint replay; detailed residuals are saved |
| Check implementation properties | `python -m pytest -q` | Independent mathematical oracles and workflow tests |
| Exercise training cheaply | `python reproduce.py smoke` | Two guidance and two joint updates, checkpoint loading, and evaluation |
| Inspect the full retraining plan | `python reproduce.py train --plan` | Required inputs and training-job count; starts no training |

> **Coverage of this release.** The supplied `reproducibility.zip` is the first part of a three-archive package. The two companion archives, `reproducibility_frontiers_value.zip` and `reproducibility_frontiers_address.zip`, were not supplied. The selected measurements for Experiments 1–2 and fourth-query recovery are included. For the frontier study, plot records and 33 oscillatory-value checkpoints are present, but the original per-task frontier error arrays and the other 99 checkpoints are missing. Full-scope commands fail explicitly until those inputs are added. [See the exact coverage map.](docs/reproducing.md#coverage-and-missing-archives)

## Quick start

From the extracted repository directory, use Python 3.12 and CPU PyTorch:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev]'

python reproduce.py status
python reproduce.py audit
python -m pytest -q
python reproduce.py figures
python reproduce.py replay --comparison numerical --atol 1e-5
```

The audit writes `outputs/audit/audit.json`; figures appear in `outputs/figures/`; replay writes `outputs/replay/replay.json` and `run.log`. Replay and training require a **new** output directory on each run; use `--output outputs/another-run` to run again. Reference artifacts are never overwritten by these commands.

The checked setup uses Python 3.12, PyTorch 2.14.1+cpu, NumPy 2.5.3, and Matplotlib 3.11.2. No dataset download or GPU is needed. For Windows activation and other installation details, see [the reproduction guide](docs/reproducing.md#installation).

**Numerical versus bitwise replay.** The default `--comparison exact` checks bitwise equality and reports a failure on this validation host. With the explicit `--comparison numerical --atol 1e-5`, continuous errors are compared at absolute tolerance (10^{-5}), with zero relative tolerance; hit/count diagnostics still require exact agreement. The largest observed representative discrepancy was (9.0003\times10^{-6}). This is numerical agreement, not exact equality. [The validation report records the stricter failures as well.](docs/validation.md)

For a minimal executable example that recomputes a paper result directly from three saved arrays:

```bash
python examples/check_recorded_result.py
# Oscillatory value, guided, three queries: 0.047 +/- 0.006
```

## What the paper shows

The theory compares fixed and adaptive queries, both without representational constraints and with bounded-size ReLU realizability. Adaptive learners can imitate fixed-query learners. Across different task families, all four patterns of advantage occur:

| Pattern | Advantage without realizability constraints | Advantage under ReLU realizability |
| --- | --- | --- |
| No advantage | No | No |
| Advantage survives | Yes | Yes |
| Realizability creates an advantage | No | Yes |
| Realizability removes an advantage | Yes | No |

The experiments explore related value/address constructions and noise. They measure finite-grid errors averaged over sampled tasks; they do **not** prove the theoretical worst-case statements.

### 1. Reading a value and finding an address are different problems

With three noiseless queries, guided querying helps with an oscillatory value. Learning an oscillatory address remains difficult for the tested training procedure, even though a prescribed query rule succeeds.

| Task family | Fixed | Adaptive | Guided | Prescribed |
| --- | ---: | ---: | ---: | ---: |
| Simple value | 0.038 ± 0.003 | 0.053 ± 0.006 | 0.044 ± 0.009 | 0.041 ± 0.007 |
| Oscillatory value | 0.241 ± 0.002 | 0.244 ± 0.003 | 0.047 ± 0.006 | 0.048 ± 0.005 |
| Simple address | 0.397 ± 0.002 | 0.050 ± 0.006 | 0.054 ± 0.006 | 0.048 ± 0.009 |
| Oscillatory address | 0.466 ± 0.008 | 0.468 ± 0.007 | 0.469 ± 0.006 | 0.055 ± 0.004 |

*Table 1: mean grid-maximum reconstruction error ± sample standard deviation of three seed means. Lower is better. The test set has 512 tasks per seed.*

![Learned third-query locations for simple and oscillatory address tasks](docs/assets/address_queries.png)

*Figure 4 data: the third query follows the simple address rule; the learned oscillatory-address policies remain nearly constant. The six saved query curves are also checked against checkpoints during representative replay.*

### 2. Additional noiseless queries help some families more than others

![Noiseless query-budget sweeps for all four task families](docs/assets/noiseless_query_errors.png)

*Figure 5 data: 288 independently trained agents, four families, three methods, eight budgets, and three seeds. Shading is the sample standard deviation of seed means. Parameter counts and training schedules are fixed across budgets within each method. The fixed-grid and shared-query architectures differ from the three-query comparison above.*

### 3. Noise during joint training makes additional queries useful

![Reconstruction error versus query budget for four noise-training conditions](docs/assets/noise_and_budget.png)

*Figure 6 data: at test noise SD 0.08, clean training gives errors 0.525 → 0.526 when increasing from 3 to 14 queries. Training both stages under noise gives 0.364 → 0.131. Noisy joint training alone reaches 0.148 at 14 queries. Error bars are sample standard deviations across three seed means; the unsuccessful 12-query seed is retained.*

### 4. A new query location helps more than repeating the first cue

![Fourth-query recovery comparison](docs/assets/recovery_comparison.png)

*Table 2 data, test noise SD 0.02: three free queries give error 0.269; four calls that repeat the first cue give 0.207; four free queries give 0.099. The repetition policy averages two initial measurements and then makes two learned queries. [Individual saved query trajectories](docs/assets/query_recovery.png) provide further examples, but do not isolate dependence of query four on response three.*

### 5. Noise tolerance depends on the task family

![Noise-query frontiers for four task families and four error thresholds](docs/assets/adaptive_frontiers_by_family.png)

*Figure 7 plot records: value tasks continue to gain noise tolerance through 26 queries; address-task gains flatten over the tested larger budgets. Every point is a first crossing of mean error, after averaging over tasks, noise repetitions, and seeds. Lines join measured budgets; they are not fitted scaling laws. The full raw-data verification of this figure requires the missing companion archives.*

## How to check a paper result

Equation, figure, and table numbers below refer to **Section 5 and Appendix F of the supplied 32-page manuscript**. The linked public arXiv version may have different numbering or numerical content. The exact manuscript hash is retained in [provenance/manuscript.json](provenance/manuscript.json).

| Paper result | Recorded source under `artifacts/reference/` | Check |
| --- | --- | --- |
| Table 1; Figure 4 | `results/`, `simple_address_control/`, `simple_value_control/`, `generated/address_query_curves.json` | `audit`; `replay` |
| Figure 5 | `noiseless_task_sweeps/` plus the referenced reused models/arrays | `audit`; `replay --suite all` |
| Figure 6; Table 4 | `training_noise_study/`, `query_budget_extended/` | `audit`; `replay --suite all` |
| Table 2; Figure 8 | `query_budget_extended/summary.json`, `per_task/`, `examples/` | `audit`; `replay` |
| Figure 7; Table 5 | `generated/adaptive_frontier_plot_data.json`; `uniform_query_frontier_26/` | Available aggregate checks now; `audit --scope full` after importing companions |

Every replay command accepts `--comparison numerical --atol 1e-5`; omitting it selects the stricter bitwise check. `--suite all` evaluates all available selected checkpoint conditions and is more expensive than the representative suite. See [exact commands, outputs, and scope](docs/reproducing.md).

## Repository layout

| Location | Purpose |
| --- | --- |
| [reproduce.py](reproduce.py) | One public command entry point |
| [src/adaptivity/](src/adaptivity) | Maintained CLI, read-only audits, plots, isolated execution, archive import |
| [experiments/core/](experiments/core) | Frozen task simulator, learners, query budgets, and evaluation |
| [experiments/studies/](experiments/studies) | Frozen experiment-specific training drivers |
| [experiments/reports/](experiments/reports) | Original report and figure-generation scripts |
| [experiments/portable/](experiments/portable) | Original portable wrappers, kept for provenance and full-package execution |
| [configs/](configs) | Original configurations, one JSON file per study |
| [artifacts/reference/](artifacts/reference) | Recorded checkpoints, per-task arrays, summaries, histories, and examples, grouped by study |
| [docs/](docs) | Reproduction instructions, mathematical contract, validation evidence, figures |
| [tests/](tests) and [examples/](examples) | Independent mathematical checks and a minimal executable example |
| [provenance/](provenance) | Original-to-new path map, SHA-256 hashes, original README, historical verification records |
| `outputs/` | New reports, figures, and run workspaces; ignored by Git |

Within each study, `models/` contains selected checkpoints, `per_task/` contains measurement arrays, `histories/` contains validation traces, and `results.json`/`summary.json` contain individual and aggregated results. [The experiment guide](experiments/README.md) identifies the main classes and training functions.

## Retraining

```bash
# Inspect a feasible selection before running it.
python reproduce.py train --experiment 1 --plan

# A smaller complete scientific comparison: nine recovery models.
python reproduce.py train --experiment recovery --workers 1 --output outputs/fresh-recovery

# Other independent selections.
python reproduce.py train --experiment 1 --workers 3 --output outputs/fresh-exp1
python reproduce.py train --experiment 2 --workers 3 --output outputs/fresh-exp2
python reproduce.py train --experiment frontier-value --workers 3 --output outputs/fresh-value-frontier
```

These call the original training functions with the original schedules and seeds. Fresh workspaces contain sources and configurations, **no copied trained weights**. The complete 645-job reproduction additionally requires the companion frontier configuration. Full retraining was not performed while organizing this repository; the training smoke test is deliberately separate from scientific reproduction.

## Citation

Please cite the paper when using these experiments. [citation.bib](citation.bib) and [CITATION.cff](CITATION.cff) are included.

```bibtex
@article{kratsios2026adaptivity,
  title={Adaptivity Under Realizability Constraints: Comparing In-Context and Agentic Learning},
  author={Kratsios, Anastasis and Neuman, A Martina and Petersen, Philipp},
  journal={arXiv preprint arXiv:2605.04995},
  year={2026}
}
```

## Contributing and provenance

Run `python -m pytest -q` and `python -m ruff check src tests examples reproduce.py` before changing the maintained tooling. The supplied GitHub Actions workflow runs these checks, the available-data audit, plots, training smoke test, and representative numerical replay. Frozen sources are excluded from formatting to preserve their recorded hashes. Changes to mathematical definitions or training protocols belong in an explicitly versioned new study.

The input archive did not specify a software license; this reorganization does not assign one. The public paper remains available at the link above.

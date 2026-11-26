# Reproducing the numerical results

All commands run from the repository root. The public interface is `python reproduce.py`; after an editable install, `adaptivity` is equivalent. A non-editable installation needs `adaptivity --repo /path/to/checkout ...` because research artifacts are intentionally kept in the checkout rather than embedded in a wheel.

## Installation

The checked environment is Python 3.12.14, CPU PyTorch 2.14.1+cpu, NumPy 2.5.3, and Matplotlib 3.11.2 on Linux x86-64. CPU floating-point arithmetic can still vary between builds and machines. A GPU is not part of the validated interface.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev]'
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1` in PowerShell; use the same subsequent `python -m pip` commands. Windows and macOS were not exercised during this packaging pass. Do not run verification with `python -O` or `PYTHONOPTIMIZE`: original scientific checks use assertions, and the public CLI rejects optimized execution.

For plots and array audits alone, PyTorch is not imported; `numpy==2.5.3` and `matplotlib==3.11.2` suffice. `status` uses only the Python standard library. Scientific dependencies are not bundled. No external dataset or private workspace is needed for the available-data checks.

## Coverage and missing archives

The original README asks for three archives. Only `reproducibility.zip` was supplied for this release. Its complete inventory, checksums, and new locations are in [the archive manifest](../provenance/archive_manifest.json).

| Study | Supplied evidence | What can be checked now |
| --- | --- | --- |
| Three-query comparison | 48 trained checkpoints and 48 per-task NPZ files; six additional constructed controls | All reported error/hit summaries; checkpoint replay |
| Noiseless budgets | 288 selected agents, with 144 reused oscillatory agents and 144 simple-task agents; 288 selected error files | 3,456 metric arrays; 96 three-seed groups; weights/histories; replay |
| Noise-training study | 198 selected model/noise conditions; their selected weights and error files | 66 three-seed groups for Figure 6 and Table 4; replay |
| Fourth-query recovery | Nine conditions; three repeated-cue checkpoints plus six shared free-query checkpoints; examples | Table 2, Figure 8, and representative checkpoint replay |
| Oscillatory-value frontier | 33 checkpoints, histories, 2,079 recorded condition rows, 693 summaries, 176 frontier records | Weight hashes; checkpoint selection from histories; mean/SD and first-crossing reconstruction from recorded means; checkpoint validation/aggregate replay |
| Other three frontier families | Mean frontier plot records in `generated/adaptive_frontier_plot_data.json` | Plot reconstruction and local interpolation-bracket consistency only |

Counts overlap across studies. There are **545 supplied NPZ measurement files containing 6,348 arrays**, not the sum of every row in every historical aggregate JSON. The archive preserves broader historical metadata whose unselected raw arrays were intentionally omitted. The audit verifies every supplied measurement file and checks that all selected earlier-study rows have their required inputs; it does not silently treat omitted historical rows as raw-data verification.

The full frontier raw-data audit is blocked by 2,079 absent oscillatory-value NPZ files and the missing `task_family_scaling/` selection, configuration, and data. The latter includes 99 other checkpoints and their 6,237 model/noise grid-error arrays (originally packed by model). The five known missing metadata files plus the 2,079 named NPZ files produce 2,084 directly enumerated missing paths in `status`; this count is not the total number of files in the missing archives.

To add the original companion archives when available:

```bash
python reproduce.py import-archives /path/to/reproducibility_frontiers_value.zip /path/to/reproducibility_frontiers_address.zip
python reproduce.py status --strict
python reproduce.py audit --scope full --output outputs/full-audit
```

The importer checks all member paths and content conflicts before writing, retains existing identical files, and adds new file hashes to the manifest. It expects the original `reproducibility/` ZIP root. It never replaces conflicting scientific files. Synthetic importer tests passed; the actual companion archives were unavailable, so their import and subsequent full-scope execution have not been tested here.

## 1. Audit saved measurements

```bash
python reproduce.py audit --scope available --output outputs/audit
```

Expected status: `PASS_FOR_AVAILABLE_SCOPE`. The report separates byte integrity, original source hashes, raw arrays, selected summaries, and frontier aggregates. It records counts and residuals. Available-scope success is explicitly not full frontier validation.

For the delivered data, all 6,348 recorded array means compare exactly. The array audit permits absolute mean error up to (10^{-8}); its observed maximum is zero. Three-seed aggregation and independently recomputed crossings use absolute tolerance (10^{-12}). Original training histories and available checkpoint hashes are also checked. No model is trained or evaluated by this command.

The original full audit can be invoked after importing companions. It runs in a copied workspace under the chosen output path, so original summarizers cannot alter the reference artifacts.

## 2. Rebuild figures

```bash
python reproduce.py figures --output outputs/figures
```

| Output stem | Paper source | Input |
| --- | --- | --- |
| `address_queries` | Figure 4 | Saved query curves |
| `noiseless_query_errors` | Figure 5 | Noiseless three-seed summaries |
| `noise_and_budget` | Figure 6 | Selected noise-training summaries |
| `recovery_comparison` | Table 2 | Recovery policy summaries |
| `query_recovery` | Figure 8 | First four recorded test trajectories |
| `adaptive_frontiers_by_family` | Figure 7 | Supplied mean-frontier plot records |

Each figure is written as PNG and PDF. `figure_provenance.json` identifies the source records and evidence level. Repository figures use refreshed typography and layout with the recorded numerical points. They are not promised to be byte-identical to the manuscript's original PDFs. Plotting Figure 7 from saved plot records does not regenerate its missing raw measurements. The source table macros remain available in [artifacts/reference/generated/result_tables.tex](../artifacts/reference/generated/result_tables.tex).

## 3. Replay checkpoints

```bash
# Representative coverage, with the declared portable comparison criterion.
python reproduce.py replay --suite quick --comparison numerical --atol 1e-5 --output outputs/replay-quick

# All available selected conditions; more expensive.
python reproduce.py replay --suite all --comparison numerical --atol 1e-5 --output outputs/replay-all

# Strict bitwise replay: a distinct claim, which failed on the validation host.
python reproduce.py replay --suite quick --comparison exact --output outputs/replay-exact

# Also evaluate the available frontier checkpoints at all 63 noise levels.
python reproduce.py replay --suite all --all-noise --comparison numerical --atol 1e-5 --output outputs/replay-all-noise
```

The representative suite covers four three-query agents, one cross-stage noise-training condition, one repeated-cue model, four noiseless-sweep agents, and one 26-query oscillatory-value frontier agent. It compares **104 saved metric arrays from ten conditions**, replays the frontier agent's validation score and twelve recorded test means, and reconstructs six address-query curves. The frontier agent's missing original per-task arrays cannot be compared. `replay.json` records every numerical residual and whether it was exactly zero.

The all-available suite covers 48 three-query conditions, 198 selected noise conditions, three repeated-cue conditions, 288 noiseless-sweep conditions, and 33 frontier checkpoints. Some agents are shared across these selections. Without `--all-noise`, frontier test replay uses noise SD 0.08; `--all-noise` uses all 63 test levels. This all-available suite was not run during packaging.

Comparison rules are explicit:

- `exact`: all compared values must agree bitwise. No tolerance is applied.
- `numerical`: continuous metrics use `--atol` and zero relative tolerance; hit indicators, counts, and close-pair fractions still require exact equality.
- The default numerical tolerance is (10^{-6}). It failed for 19 representative comparisons on the validation host. The documented (10^{-5}) invocation passed with maximum residual (9.0003\times10^{-6}), 50 times smaller than the half-unit rounding interval of a three-decimal error table. This is an empirical acceptance criterion, not a proven forward-error bound.
- Every failed comparison remains in the report. The command exits nonzero on failure and never overwrites recorded measurements with newly evaluated values.

After the companions are available, `replay --scope full` delegates to the original wrapper and supports **exact** comparison only. That path has not been run in this release.

## 4. Exercise and retrain the scientific code

```bash
python reproduce.py smoke --output outputs/smoke
python reproduce.py train --experiment 1 --plan
python reproduce.py train --experiment 2 --plan
python reproduce.py train --experiment recovery --plan
python reproduce.py train --experiment frontier-value --plan
```

The smoke test uses the original frontier trainer with two guidance and two joint updates, small validation/test sets, and no warmup. Its altered settings are recorded; it is a software-path test, not a shortened replacement for the paper's protocol.

| `--experiment` | Training jobs | Scope and prerequisites |
| --- | ---: | --- |
| `1` | 336 | 48 three-query agents + 288 noiseless-sweep agents; also constructs six query controls |
| `2` | 174 | Selected guided noise-stage conditions and 14-query baselines |
| `recovery` | 9 | Six free-query agents and three repeated-cue agents |
| `frontier-value` | 33 | Original oscillatory-value frontier; 63 noise levels per agent |
| `3` | 141 | Nine recovery agents + 132 four-family frontier agents; requires companion configuration |
| `all` | 645 | Shared six recovery agents are reused from Experiment 2; requires companion configuration |

To execute a selection, omit `--plan`, specify `--workers`, and choose a new `--output` directory. Each process uses one PyTorch thread. Budgets, seeds, losses, optimizers, checkpoint selection, and random streams follow the original functions. The wrapper copies only sources/configurations into fresh workspaces, then calls those functions. It does not copy checkpoint weights or change budgets in response to results.

Full retraining is substantially more expensive than replay. No total runtime is claimed here because it was not benchmarked. Original final optimizer states are generally not provided; the release supports fresh training and evaluation of selected checkpoints, not generic continuation of the original completed optimizers.

Fresh-run summaries and arrays are written under `outputs/<run>/workspace/<study>/`. They are new measurements. Original report scripts may be used within that workspace once their required experiments are complete; do not run the root `figures` command expecting it to plot a fresh workspace, because the root command intentionally plots the repository's reference records.

## Outputs and failure behavior

| Command | Outputs | Failure behavior |
| --- | --- | --- |
| `status --strict` | JSON on stdout | Exit 2 for incomplete full frontier inputs |
| `audit` | `audit.json` | Exit 2 on missing required inputs or inconsistent data |
| `figures` | PNG/PDF and provenance JSON | Exit 2 if a required reference is unavailable |
| `replay` | Workspace, `run.log`, `run.json`, `replay.json` | Exit 2 through the CLI on comparison/worker failure |
| `smoke` | Workspace, `run.log`, `run.json`, `smoke.json` | Exit 2 on training/evaluation failure |
| `train` | Fresh workspace, logs, selected weights, histories and measurements | Refuses an existing output path; reports child-process failures |

`provenance/supplied_verification/` contains reports shipped by the original archive. Those may refer to a larger original package and are **not** evidence that all those checks were rerun here. Fresh packaging evidence is separately stored in [docs/validation/](validation).

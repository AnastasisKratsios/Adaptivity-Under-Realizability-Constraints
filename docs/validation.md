# Validation and review report

## Scope and outcome

This report covers repository organization, the Section 5/Appendix F numerical specification, preserved scientific sources, available reference artifacts, and the new tooling. It is not a blind mathematical referee report or a verdict on the paper's theorems. No theorem proofs or manuscript text were modified. The accompanying mathematical protocol informed formula tracing, independent oracles, edge-case checks, and evidence separation.

All **55 tests pass**. All **4,822** files supplied in the original archive are preserved byte for byte (80,320,461 uncompressed bytes). All **6,348** means from **545** supplied measurement files reproduce exactly from those arrays. The audit also reconstructs 16 Table 1 groups, 96 noiseless-budget groups, 66 selected noise-training groups, and three recovery groups. The 33 available value-frontier checkpoint hashes and histories, 693 aggregate rows, and 176 crossing records are checked at their available evidence level.

The original archive is incomplete for full frontier verification. The absence of two companion archives is an input limitation, not a finding that the paper's frontier conclusions are false. Read [the coverage map](reproducing.md#coverage-and-missing-archives) before interpreting any successful available-scope check.

## Commands and machine-readable evidence

| Check | Command | Result / evidence |
| --- | --- | --- |
| Recorded-data audit | `python reproduce.py audit` | Pass; [available-audit.json](validation/available-audit.json) |
| Mathematical and workflow tests | `python -m pytest -q` | Final command log and timing in [checks.json](validation/checks.json) |
| Maintained-code lint | `python -m ruff check src tests examples reproduce.py` | Final command log in [checks.json](validation/checks.json) |
| Six PNG/PDF figures | `python reproduce.py figures` | Rebuilt; [figure_provenance.json](assets/figure_provenance.json); all six inspected visually |
| Tiny training path | `python reproduce.py smoke` | Pass; two guidance + two joint updates, evaluation and checkpoint reload; [smoke.json](validation/smoke.json) |
| Representative numerical replay | `python reproduce.py replay --comparison numerical --atol 1e-5` | Pass; [replay-numerical.json](validation/replay-numerical.json) |
| Stricter numerical replay | `python reproduce.py replay --comparison numerical --atol 1e-6` | Failed 19 comparisons; [residuals](validation/replay-atol-1e-6-failed.json) |
| Initial bitwise replay | `python reproduce.py replay --comparison exact` | Failed; first grid-error difference (8.9407\times10^{-8}); [log](validation/initial-bitwise-failure.log) |
| Full-package checks | `python reproduce.py audit --scope full` | Correctly blocked by missing companion inputs; full verification not performed |
| Full scientific retraining | `python reproduce.py train --experiment all` | Not performed; 645-job plan retained |

Final command runtimes are recorded by the command harness in [checks.json](validation/checks.json). These are wall-clock observations on the packaging host, not hardware-independent performance promises. The representative numerical replay's scientific execution took approximately 5.44 seconds; [replay-run.json](validation/replay-run.json) records process overhead as well. The environment is Python 3.12.14, CPU PyTorch 2.14.1+cpu, NumPy 2.5.3, and Matplotlib 3.11.2.

## Review A: formula and assumption trace

The [mathematics-to-code contract](mathematics.md) maps equations (14)–(18), (34)–(35), and the training schedule to original functions. The audit checked the distinction between four value-map compositions and five address-map compositions; history normalization and masks; physical versus logical calls; the augmented evaluation grid; spatial-maximum-before-average; three-seed sample SD; and mean-before-first-crossing. Parameter counts are derived independently and compared with actual tensors.

Original scientific definitions, weights, losses, seeds, optimizers, and data were not rewritten. All new figures use supplied numerical records. The first-crossing audit uses an independent implementation with explicit validation and compares against the original records. Finite-grid task averages are not labeled worst-case uniform approximation guarantees.

## Review B: falsification and independent oracles

Tests cover rational tent-map values; hat boundaries and smooth-point finite-difference gradients; scalar task-family reference calculations; batched versus per-task evaluation; clipped grid landmarks; exact parameter counts; history masks; counted calls and unbounded responses; repeated-cue averaging; hidden-bit nonleakage; optimizer updates in query and decoder components; checkpoint round trips; deterministic streams; and zero-noise repeated arrays. A zero-output decoder gives a known maximum error at the included task peaks. Constructed query rules are checked in float64 on tent knots and intervening dyadic points.

Counterexamples distinguish a maximum of means from a mean of maxima and a mean crossing from a mean of individual crossings. First-crossing tests include a later error decrease, equality at a knot, failure at zero noise, and right censoring. Invalid levels, NaNs, negative thresholds, malformed input shapes, invalid query locations, and invalid CLI tolerances are rejected at their appropriate interfaces.

The strict replay failures are retained. Continuous float32 replay discrepancies ranged up to **(9.000301361083984\times10^{-6})** in the representative suite. Hit/count/close-pair diagnostics agreed exactly. The explicit (10^{-5}) criterion is much smaller than the reported three-decimal error resolution, but is not a certified error bound or a statement of bitwise equivalence. The cause of every individual discrepancy was not isolated; the sources, saved weights, and data passed their integrity checks.

## Review C: software interface and reproducibility

The public entry point now has bounded choices and useful errors; immutable input paths are separated from output workspaces; already-existing run directories are refused; archive import checks path traversal, conflicts, and duplicate destinations; and hash failures stop execution. A copied workspace preserves the legacy import layout without changing frozen files. Git attributes retain original source/configuration line endings so hashes survive checkout.

Testing distinguishes the incomplete full package from a successful available-data audit. Reports shipped in the source ZIP are held under `provenance/supplied_verification/` and are never presented as checks performed during this reorganization. The GitHub Actions workflow runs the same local checks, but has not itself been executed on GitHub. Production support is scoped to the documented CPU research workflow; no GPU/device-general API is claimed.

The review corrected two issues in the new tooling: premature replay exit now records all completed comparison residuals, and numerical comparison is an explicit option rather than a silently relaxed bitwise check. The reference input files remain unchanged.

## Ten focused code-review checks

The attached referee protocol concerns theorem proofs. For this repository task, the ten sequential checks below are scoped numerical/software reviews, not ten independent mathematical referees or an assertion that a full theorem audit occurred. Commands, return codes, and timings are recorded in [review-rounds.json](validation/review-rounds.json).

| Round | Concrete check | Evidence |
| --- | --- | --- |
| Q1 | Task-family hypotheses and composition depths | Scalar and rational task/tent tests |
| Q2 | Available inputs and dependencies cannot masquerade as complete coverage | Available audit and full-scope guard |
| Q3 | Error reduction and crossing order | Known zero predictor; max/mean and crossing-order counterexamples |
| Q4 | Resource counts and coverage constants | Parameter, mask, and cell-radius tests |
| Q5 | Endpoints and nonsmooth numerical primitives | Hat/grid boundary tests and smooth-point gradient check |
| Q6 | Noise independence conventions, paired streams, zero-noise repetitions | Seeded prefix and repetition tests |
| Q7 | Actual trainable paths and serialization | Optimizer and checkpoint tests |
| Q8 | Claim/source and citation traceability | Archive mappings, documentation links, paper and author URLs |
| Q9 | Malformed and adversarial inputs | Invalid crossing/query/tolerance cases, ZIP traversal and conflicts |
| Q10 | Integrated closure on the final package | Full tests, example, audit, lint, byte-preservation recheck |

## Remaining limits

- Full frontier raw-array verification and replay of the other 99 checkpoints require the two missing companion archives.
- The all-available replay suite, all-noise replay, 645 scientific training jobs, and fresh full-package figures were not run during organization.
- Original optimizer continuation is not generally possible from selected checkpoints alone; omitted final optimizer states are not reconstructed.
- Continuous-domain suprema, worst-case task-family errors, statistical confidence guarantees, global optimizer convergence, and the paper's theoretical proofs are outside this numerical verification.
- Windows, macOS, GPU execution, and remotely hosted CI were not tested. No GitHub repository was published by this packaging pass.

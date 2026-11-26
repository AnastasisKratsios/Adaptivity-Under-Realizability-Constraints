# Scientific source guide

These are the original Python files, moved without changing their bytes. Use the root `reproduce.py` interface. It assembles the historical flat layout in a disposable workspace because original imports and data paths depend on that layout.

| File | Main interfaces | Role |
| --- | --- | --- |
| `core/agentic.py` | `tent`, `hat`, `Tasks`, `Learner`, `evaluate`, `train_one` | Task equations; three-query models; clean evaluation |
| `core/query_budget.py` | `NoisyAccess`, `BudgetLearner`, `RepeatLearner`, `evaluate` | Counted noisy calls; shared policy and padded histories; repeated-cue control |
| `core/query_scaling.py` | `ScalingLearner`, `data`, `train_one` | Variable history capacity; seeded streams; frontier training/evaluation engine |
| `core/compiled_queries.py` | `set_exact_query_weights` | Constructed ReLU query controls; not learned query weights |
| `core/noise_study.py` | `evaluation_data`, `NoisyLearner` | Shared original noise streams and historical noise study |
| `studies/simple_value_control.py`, `studies/simple_address_control.py` | `train_seed`, `summarize` | Identity-rule controls |
| `studies/noiseless_task_sweeps.py` | `key_for`, `replay_job` | Four-family noiseless sweep metadata and exact original replay |
| `studies/training_noise.py` | `specifications`, `load_model`, `train_one`, `evaluate_one` | Separate pretraining/joint-training noise levels |
| `studies/uniform_query_frontier_26.py` | `Learner`, `configure`, `train_one` | 26-slot, 17,122-parameter oscillatory-value frontier |
| `studies/task_family_scaling.py` | `make_model`, `train_one` | Expanded four-family frontier; includes historical controls outside the manuscript selection |
| `studies/query_noise_frontier.py` | `crossing` | Original first-crossing computation |
| `portable/reproduce.py` | `train_local`, `smoke`, `array_audit` | Original selected-experiment orchestration |
| `portable/adaptive_frontiers.py` | `audit`, `replay`, `plot` | Full four-family selection, requiring companion archives |
| `portable/noiseless_budgets.py` | `audit`, `replay`, `train_job` | Noiseless sweep wrapper |
| `reports/` | Original plot/report entry points | Preserved historical formatting and diagnostics |
| `historical/agentic_training_noise.py` | Historical simulator snapshot | Earlier source version referenced by the noise-study configuration |

`oracle` in original identifiers means the paper's **Prescribed** method: the query rule uses observed history and the known rule, not access to latent task parameters. `value`/`address` mean oscillatory tasks; `value_linear`/`address_linear` mean simple tasks. Frontier condition names `hard_value`/`hard_address` and `simple_value`/`simple_address` refer to the same four families.

Historical sources include earlier 56-slot studies, continuation experiments, fixed/supplied-query controls, and a superseded conjecture. Their presence does not make them current paper results. The public CLI selects the reported study; it does not invoke historical pilot gates or discard unsuccessful seeds.

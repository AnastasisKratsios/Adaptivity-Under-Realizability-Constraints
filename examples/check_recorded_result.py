"""Minimal example: recompute the three-seed mean and SD for Table 1.

Run from the repository root: python examples/check_recorded_result.py
No model training or network access is needed.
"""

import json
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
rows = json.loads((root / "artifacts/reference/results/results.json").read_text())
chosen = sorted(
    (r for r in rows if r["family"] == "value" and r["method"] == "guided"), key=lambda r: r["seed"]
)
means = []
for row in chosen:
    file = root / "artifacts/reference/results/per_task" / f"value_guided_seed{row['seed']}.npz"
    with np.load(file, allow_pickle=False) as data:
        means.append(float(data["grid_sup"].mean()))
assert len(means) == 3
print(f"Oscillatory value, guided, three queries: {np.mean(means):.3f} +/- {np.std(means, ddof=1):.3f}")

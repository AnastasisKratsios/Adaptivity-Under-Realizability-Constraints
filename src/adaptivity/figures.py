"""Rebuild repository visuals from supplied summaries and saved plot data.

No training or checkpoint evaluation occurs here. Figure data provenance is
recorded beside each PNG/PDF; plotting is not treated as scientific validation.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .audit import one
from .repository import Repository, write_json

COLORS = {"fixed": "#8993A2", "grid": "#8993A2", "adaptive": "#E19838", "guided": "#126D83"}
FAMILIES = {
    "value_linear": "Simple value",
    "value": "Oscillatory value",
    "address_linear": "Simple address",
    "address": "Oscillatory address",
}


def generate(repo: Repository, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    records = []
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelcolor": "#27364B",
            "text.color": "#27364B",
            "axes.edgecolor": "#CCD4DD",
            "xtick.color": "#526174",
            "ytick.color": "#526174",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
        }
    )

    def save(fig, name, sources, status="recorded data; no checkpoint evaluation"):
        for suffix in ("png", "pdf"):
            fig.savefig(output / f"{name}.{suffix}", dpi=180, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        records.append({"name": name, "sources": sources, "evidence": status})

    def finish(axes, ylabel="Mean grid-maximum error"):
        for ax in np.asarray(axes).flat:
            ax.grid(alpha=0.18, color="#8192A6")
            ax.set_axisbelow(True)
            ax.set_xlabel("Number of queries")
            ax.set_ylabel(ylabel)

    data = repo.read("generated/address_query_curves.json")
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.3), sharey=True)
    for ax, family in zip(axes, ("address_linear", "address")):
        curve = data[family]
        ax.plot(curve["cue"], curve["address"], color="#334155", lw=1.4, alpha=0.6, label="True address")
        for method, label in (("fixed", "Fixed"), ("adaptive", "Adaptive"), ("guided", "Guided")):
            ax.plot(
                curve["cue"],
                curve[method],
                color=COLORS[method],
                lw=2,
                ls="--" if method == "guided" else "-",
                label=label,
            )
        ax.set(
            title=FAMILIES[family], xlabel=r"Observed first response $s_1$", xlim=(0, 1), ylim=(0.64, 1.025)
        )
        ax.grid(alpha=0.15)
    axes[0].set_ylabel("Third query location")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc="lower center", frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    save(fig, "address_queries", ["generated/address_query_curves.json"])

    source = "noiseless_task_sweeps/summary.json"
    data = repo.read(source)
    budgets = [3, 4, 5, 6, 8, 10, 12, 14]
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 6.6), sharex=True, sharey=True)
    for ax, family in zip(axes.flat, FAMILIES):
        for method, label in (("grid", "Fixed grid"), ("adaptive", "Adaptive"), ("guided", "Guided")):
            rows = [one(data, family=family, method=method, budget=n) for n in budgets]
            mean = np.array([r["mean_grid_sup"] for r in rows])
            sd = np.array([r["seed_sd_grid_sup"] for r in rows])
            ax.plot(budgets, mean, "o-", color=COLORS[method], lw=2, ms=4, label=label)
            ax.fill_between(budgets, mean - sd, mean + sd, color=COLORS[method], alpha=0.15)
        ax.set(title=FAMILIES[family], ylim=(0, 0.55), xticks=budgets)
    finish(axes)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "noiseless_query_errors", [source])

    source = "training_noise_study/summary.json"
    data = repo.read(source)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.9), sharey=True)
    styles = [
        (0, 0, "Both clean", "#8993A2", "o"),
        (1, 0, "Noisy pretraining only", "#E19838", "s"),
        (0, 1, "Noisy joint training only", "#6574BD", "^"),
        (1, 1, "Both noisy", "#126D83", "D"),
    ]
    for ax, eta in zip(axes, (0.02, 0.08)):
        for pre, joint, label, color, marker in styles:
            rows = [
                one(
                    data,
                    family="value",
                    method="guided",
                    budget=n,
                    pretrain_noise=pre * eta,
                    joint_noise=joint * eta,
                    test_noise=eta,
                )
                for n in budgets
            ]
            ax.errorbar(
                budgets,
                [r["mean_grid_sup"] for r in rows],
                yerr=[r["seed_sd_grid_sup"] for r in rows],
                color=color,
                marker=marker,
                lw=1.8,
                capsize=3,
                elinewidth=1,
                ms=4,
                label=label,
            )
        ax.set(title=rf"Test noise $\eta={eta:.2f}$", xticks=budgets, ylim=(0, 0.73))
    finish(axes)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.18, 1, 1))
    save(fig, "noise_and_budget", [source])

    source = "query_budget_extended/summary.json"
    data = repo.read(source)
    selections = [
        (3, "trained", "free", "Three free queries"),
        (4, "trained_repeat", "first", "Four calls: repeat cue"),
        (4, "trained", "free", "Four free queries"),
    ]
    rows = [
        one(
            data,
            family="value",
            method="guided",
            budget=n,
            regime=regime,
            allocation=allocation,
            noise_std=0.02,
        )
        for n, regime, allocation, _ in selections
    ]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    values = [r["mean_grid_sup"] for r in rows]
    ax.barh(
        range(3),
        values,
        xerr=[r["seed_sd_grid_sup"] for r in rows],
        color=["#8993A2", "#E19838", "#126D83"],
        height=0.56,
        capsize=4,
    )
    ax.set(
        yticks=range(3),
        yticklabels=[s[3] for s in selections],
        xlabel="Mean grid-maximum error (lower is better)",
        xlim=(0, 0.32),
        title="An additional location helps more than repeating the cue",
    )
    for i, value in enumerate(values):
        ax.text(value + 0.012, i, f"{value:.3f}", va="center", fontsize=12, weight="bold")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.15)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "recovery_comparison", [source])

    source = "query_budget_extended/examples/trained_value_guided_n4_seed0_noise0p02_free.json"
    examples = repo.read(source)
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 5.7))
    x = np.linspace(0.62, 1.045, 600)
    for number, (ax, ex) in enumerate(zip(axes.flat, examples[:4]), 1):
        a, amplitude = ex["address"], ex["amplitude"]
        ax.plot(x, amplitude * np.maximum(0, 1 - np.abs(x - a) / 0.04), color="#334155", lw=1.8)
        ax.axvspan(a - 0.04, a + 0.04, color="#126D83", alpha=0.08)
        for i, color, marker in ((2, "#E19838", "o"), (3, "#126D83", "D")):
            q, y = ex["locations"][i], ex["responses"][i]
            ax.scatter(q, y, color=color, marker=marker, s=40, zorder=5)
            ax.annotate(str(i + 1), (q, y), xytext=(5, 7), textcoords="offset points", color=color)
        ax.set(
            title=f"Test task {number}",
            xlim=(0.62, 1.045),
            ylim=(-0.06, max(0.2, amplitude + 0.15)),
            xlabel="Query location",
            ylabel="Response",
        )
        ax.grid(alpha=0.15)
    handles = [
        Line2D([], [], color="#334155", label="Clean moving hat"),
        Line2D([], [], color="#E19838", marker="o", ls="", label="Query 3"),
        Line2D([], [], color="#126D83", marker="D", ls="", label="Query 4"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "query_recovery", [source])

    source = "generated/adaptive_frontier_plot_data.json"
    data = repo.read(source)
    families = {
        "simple_value": "Simple value",
        "hard_value": "Oscillatory value",
        "simple_address": "Simple address",
        "hard_address": "Oscillatory address",
    }
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7), sharex=True, sharey=True)
    for ax, (family, title) in zip(axes.flat, families.items()):
        for eps, color in zip((0.10, 0.15, 0.20, 0.25), ("#126D83", "#6574BD", "#D49134", "#A65A80")):
            rows = sorted(
                (r for r in data if r["condition"] == family and r["error_threshold"] == eps),
                key=lambda r: r["budget"],
            )
            ax.plot(
                [np.nan if r["noise"] is None else r["noise"] for r in rows],
                [r["budget"] for r in rows],
                "o-",
                color=color,
                ms=4,
                mfc="white",
                lw=1.8,
                label=rf"$\varepsilon={eps:.2f}$",
            )
            for row in rows:
                if row["status"] == "right_censored":
                    ax.scatter(row["noise"], row["budget"], marker=">", color=color)
        ax.set(
            title=title,
            xlim=(0, 0.30),
            ylim=(2, 27),
            yticks=[3, 6, 10, 14, 20, 26],
            xlabel=r"Tolerated observation noise SD $\eta$",
            ylabel="Queries",
        )
        ax.grid(alpha=0.15)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
    fig.text(
        0.5,
        0.007,
        "Recorded plot data; full frontier raw measurements require the companion archives.",
        ha="center",
        color="#64748B",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    save(
        fig,
        "adaptive_frontiers_by_family",
        [source],
        "supplied plot records; not a raw-array frontier verification",
    )
    result = {"figures": records, "count": len(records), "plotting_only": True}
    write_json(output / "figure_provenance.json", result)
    return result

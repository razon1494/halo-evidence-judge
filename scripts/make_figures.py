"""Draw the README / research-note figures from results/analysis.json, robustness.json and rq3.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS, FIGURES = Path("results"), Path("figures")
JUDGES = ["9B-base", "4B-base", "9B-SFT", "4B-SFT"]
N_ACCEPTABLE, N_ITEMS = 229, 400
BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1-2 (validated palette)
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
MARKER = 9

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "figure.dpi": 200,
})


def dumbbell(ax, rows, left, right, labels, colors):
    """One row per entry: a thin connector and two dots."""
    for y, (a, b) in enumerate(zip(left, right)):
        ax.plot([a, b], [y, y], color=GRID, linewidth=2, zorder=1)
        ax.scatter([a], [y], s=MARKER ** 2, color=colors[0], edgecolor="white", linewidth=2, zorder=3, label=labels[0] if y == 0 else None)
        ax.scatter([b], [y], s=MARKER ** 2, color=colors[1], edgecolor="white", linewidth=2, zorder=3, label=labels[1] if y == 0 else None)
    ax.set_yticks(range(len(rows)), rows)
    ax.invert_yaxis()
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)


def title(fig, text, subtitle):
    fig.text(0.02, 0.97, text, ha="left", va="top", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.02, 0.905, subtitle, ha="left", va="top", fontsize=9.5, color=INK_2)


def fig_consistency_gate(robustness):
    """Raw accuracy gap next to the gap that verdict mix cannot produce, for every complete run."""
    runs = {name: r["consistency"] for name, r in robustness["runs"].items() if r["consistency"]["raw_accuracy_gap"]}
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    fig.subplots_adjust(left=0.16, right=0.96, top=0.76, bottom=0.12)
    ax.axvline(0, color=INK_2, linewidth=1, linestyle=(0, (3, 3)), zorder=1)
    series = [("raw_accuracy_gap", "Raw accuracy gap", BLUE, -0.16),
              ("balanced_accuracy_gap", "Balanced-accuracy gap (verdict mix removed)", ORANGE, 0.16)]
    for key, label, color, offset in series:
        for y, report in enumerate(runs.values()):
            gap = report[key]
            ax.plot([gap["low"] * 100, gap["high"] * 100], [y + offset] * 2, color=color, linewidth=2, alpha=0.45, zorder=2)
            ax.scatter([gap["point"] * 100], [y + offset], s=MARKER ** 2, color=color, edgecolor="white", linewidth=2,
                       zorder=3, label=label if y == 0 else None)
    ax.set_yticks(range(len(runs)), [name.replace("/", "  ") for name in runs])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Consistent minus inconsistent verdicts, points (95% CI)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False, fontsize=9)
    title(fig, "The consistency flag's gains come mostly from verdict mix",
          "Once approval rates are accounted for, no run shows a clear gain")
    fig.savefig(FIGURES / "fig1_consistency_gate.png")
    plt.close(fig)


def fig_leniency(data):
    per = data["H1"]["per_judge"]
    on_acc = [per[j]["by_reason"]["acceptable"]["accuracy"] for j in JUDGES]
    on_unacc = [(per[j]["overall_accuracy"] * N_ITEMS - a * N_ACCEPTABLE) / (N_ITEMS - N_ACCEPTABLE)
                for j, a in zip(JUDGES, on_acc)]
    approve = [(a * N_ACCEPTABLE + (1 - u) * (N_ITEMS - N_ACCEPTABLE)) / N_ITEMS for a, u in zip(on_acc, on_unacc)]
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    fig.subplots_adjust(left=0.13, right=0.82, top=0.70, bottom=0.18)
    dumbbell(ax, JUDGES, on_acc, on_unacc, ["Gold acceptable (n=229)", "Gold unacceptable (n=171)"], [BLUE, ORANGE])
    ax.text(1.03, -0.62, "approves", transform=ax.get_yaxis_transform(), fontsize=8.5, color=INK_2, fontweight="bold")
    for y, rate in enumerate(approve):
        ax.text(1.03, y, f"{rate:.0%}", transform=ax.get_yaxis_transform(), va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Share of items the judge got right")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=9)
    title(fig, "Similar accuracy, very different biases",
          "Approval rates run from 40% to 80% on the 400 validation items (humans approve 57%)")
    fig.savefig(FIGURES / "fig2_leniency.png")
    plt.close(fig)


def fig_source_models(robustness):
    """Max-min accuracy across the 10 source models, against shuffled model labels."""
    runs = {name: r["source_model_spread"] for name, r in robustness["runs"].items()}
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    fig.subplots_adjust(left=0.24, right=0.86, top=0.76, bottom=0.13)
    for y, spread in enumerate(runs.values()):
        ax.plot([0, spread["null_95th"] * 100], [y, y], color=GRID, linewidth=9, solid_capstyle="butt", zorder=1,
                label="Chance range (up to 95th percentile)" if y == 0 else None)
        ax.plot([spread["null_mean"] * 100] * 2, [y - 0.24, y + 0.24], color=INK_2, linewidth=2, zorder=2,
                label="Chance average" if y == 0 else None)
        ax.scatter([spread["observed"] * 100], [y], s=MARKER ** 2, color=BLUE, edgecolor="white", linewidth=2, zorder=3,
                   label="Observed" if y == 0 else None)
        ax.text(1.03, y, f"{spread['p_value']:.2f}", transform=ax.get_yaxis_transform(), va="center", fontsize=9, color=INK)
    ax.text(1.03, -0.75, "p", transform=ax.get_yaxis_transform(), fontsize=8.5, color=INK_2, fontweight="bold")
    ax.set_yticks(range(len(runs)), [name.replace("/", "  ") for name in runs])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 40)
    ax.set_xlabel("Best minus worst source model, accuracy points")
    ax.legend(loc="lower center", bbox_to_anchor=(0.36, 1.0), ncol=3, frameon=False, fontsize=8.5)
    title(fig, "Accuracy spread across source models is mostly chance",
          "Shuffling the model labels gives spreads this large in 8 of 9 runs (H1c)")
    fig.savefig(FIGURES / "fig3_source_models.png")
    plt.close(fig)


N_UNACCEPTABLE = N_ITEMS - N_ACCEPTABLE
LOCAL_LABELS = {"C0": "C0 plain", "C1": "C1 cite", "C1+G": "C1 + gate G", "C1+G-strict": "C1 + G-strict"}


def recalls(summary: dict) -> tuple[float, float]:
    """(share of gold-acceptable approved, share of gold-unacceptable rejected)."""
    rejected_bad = 1 - summary["false_approval_rate"]
    approved_good = (summary["accuracy"] * N_ITEMS - rejected_bad * N_UNACCEPTABLE) / N_ACCEPTABLE
    return approved_good, rejected_bad


def fig_citation_gate(rq3):
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    fig.subplots_adjust(left=0.12, right=0.96, top=0.82, bottom=0.12)
    ax.plot([0, 1], [1, 0], color=INK_2, linewidth=1, linestyle=(0, (3, 3)), zorder=1)
    ax.text(0.02, 0.03, "dashed line = chance (balanced accuracy 0.5)", fontsize=8.5, color=INK_2)
    local = [recalls(rq3["conditions"][name]) for name in LOCAL_LABELS]
    ax.plot([x for x, _ in local[1:]], [y for _, y in local[1:]], color=BLUE, linewidth=2, alpha=0.35, zorder=2)
    ax.scatter([x for x, _ in local], [y for _, y in local], s=MARKER ** 2, color=BLUE, edgecolor="white",
               linewidth=2, zorder=3, label="Local Qwen2.5-7B judge (this study)")
    local_offsets = {"C0": (10, 2), "C1": (-10, 8), "C1+G": (10, -12), "C1+G-strict": (10, 4)}
    for (x, y), (key, label) in zip(local, LOCAL_LABELS.items()):
        dx, dy = local_offsets[key]
        ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, color=INK,
                    ha="left" if dx > 0 else "right")
    halo = rq3["exploratory"]["halo_judges"]
    points = [recalls(v) for v in halo.values()]
    ax.scatter([x for x, _ in points], [y for _, y in points], s=MARKER ** 2, color=ORANGE, edgecolor="white",
               linewidth=2, zorder=3, label="HALO's saved Qwen3.5 judges")
    halo_offsets = {"9B-base": (-10, 2), "9B-SFT": (10, 2), "4B-base": (-10, -4), "4B-SFT": (-10, 4)}
    for (x, y), label in zip(points, halo):
        dx, dy = halo_offsets.get(label, (10, 2))
        ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, color=INK,
                    ha="left" if dx > 0 else "right")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(True)
    ax.set_xlabel("Good actions approved (gold acceptable, n=229)")
    ax.set_ylabel("Bad actions rejected (gold unacceptable, n=171)")
    ax.legend(loc="upper right", frameon=False, fontsize=8.5)
    title(fig, "The citation gate trades approvals for rejections; it does not add signal",
          "The gates slide the local judge along the chance line; only 9B-SFT sits clearly above it")
    fig.savefig(FIGURES / "fig4_citation_gate.png")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    data = json.loads((RESULTS / "analysis.json").read_text(encoding="utf-8"))
    robustness = json.loads((RESULTS / "robustness.json").read_text(encoding="utf-8"))
    rq3 = json.loads((RESULTS / "rq3.json").read_text(encoding="utf-8"))
    fig_consistency_gate(robustness)
    fig_leniency(data)
    fig_source_models(robustness)
    fig_citation_gate(rq3)
    print("Wrote", sorted(p.name for p in FIGURES.glob("*.png")))


if __name__ == "__main__":
    main()

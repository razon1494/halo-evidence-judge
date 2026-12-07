"""Draw the README / research-note figures from results/analysis.json (and results/rq3.json if present)."""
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


def fig_consistency_gate(data):
    h2 = data["H2"]["per_judge"]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    fig.subplots_adjust(left=0.13, right=0.78, top=0.70, bottom=0.17)
    consistent = [h2[j]["accuracy_consistent"] for j in JUDGES]
    inconsistent = [h2[j]["accuracy_inconsistent"] for j in JUDGES]
    dumbbell(ax, JUDGES, consistent, inconsistent, ["Diagnostics consistent", "Diagnostics inconsistent"], [BLUE, ORANGE])
    for y, judge in enumerate(JUDGES):
        d = h2[judge]["difference"]
        ax.text(1.02, y, f"{d['point']:+.2f}  [{d['low']:+.2f}, {d['high']:+.2f}]\n{h2[judge]['consistency_rate']:.0%} consistent",
                transform=ax.get_yaxis_transform(), va="center", fontsize=8.5, color=INK_2)
    ax.text(1.02, -0.62, "gap  [95% CI]", transform=ax.get_yaxis_transform(), fontsize=8.5, color=INK_2, fontweight="bold")
    ax.set_xlim(0.35, 0.60)
    ax.set_xlabel("Verdict accuracy vs. human gold (400 items)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=9)
    title(fig, "Fine-tuning broke the judge's self-consistency signal",
          "HALO's consistency check flags wrong verdicts for base judges, not for SFT judges (H2)")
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
          "Approval rates run from 40% to 80% (humans approve 57%); fine-tuning made both judges stricter")
    fig.savefig(FIGURES / "fig2_leniency.png")
    plt.close(fig)


def exact(value: float) -> str:
    return f"{value:.3f}".rstrip("0").rstrip(".")


def fig_source_models(data):
    best = data["H1"]["h1c"]["best_judge"]
    by_model = data["H1"]["per_judge"][best]["by_source_model"]
    ranked = sorted(by_model.items(), key=lambda kv: kv[1]["accuracy"], reverse=True)
    names = [name for name, _ in ranked]
    values = [row["accuracy"] for _, row in ranked]
    overall = data["H1"]["per_judge"][best]["overall_accuracy"]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    fig.subplots_adjust(left=0.30, right=0.95, top=0.80, bottom=0.14)
    ax.axvline(overall, color=INK_2, linewidth=1, linestyle=(0, (3, 3)), zorder=1)
    ax.text(overall, -0.9, f"overall {overall:.2f}", ha="center", fontsize=8.5, color=INK_2)
    for y, value in enumerate(values):
        ax.plot([0.35, value], [y, y], color=GRID, linewidth=2, zorder=1)
        ax.scatter([value], [y], s=MARKER ** 2, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
    ax.text(values[0] + 0.01, 0, exact(values[0]), va="center", fontsize=8.5, color=INK)
    ax.text(values[-1] + 0.01, len(values) - 1, exact(values[-1]), va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0.35, 0.72)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Verdict accuracy (40 responses per source model)")
    gap_points = (values[0] - values[-1]) * 100
    title(fig, f"One judge ({best}), a {gap_points:.1f}-point accuracy spread across agents",
          "Accuracy on responses written by each of HALO's 10 source models (H1c)")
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
          "Every judge sits near the chance line; the gates slide the local judge along it (H5 yes, H6 no)")
    fig.savefig(FIGURES / "fig4_citation_gate.png")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    data = json.loads((RESULTS / "analysis.json").read_text(encoding="utf-8"))
    fig_consistency_gate(data)
    fig_leniency(data)
    fig_source_models(data)
    rq3_path = RESULTS / "rq3.json"
    if rq3_path.exists():
        fig_citation_gate(json.loads(rq3_path.read_text(encoding="utf-8")))
    print("Wrote", sorted(p.name for p in FIGURES.glob("*.png")))


if __name__ == "__main__":
    main()

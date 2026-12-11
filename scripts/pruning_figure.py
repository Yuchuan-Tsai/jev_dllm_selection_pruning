"""Accuracy vs LLaDA compute for pruning strategies (offline; no API calls). Needs matplotlib (.venv-fig).

One panel per task: complete sampling with N = 1..8 candidates, the Week 5 fixed top-K Jev pruning
frontier, and the frontier of strategies A-D, all ending with the same frozen Jev selector. Frontiers
are in-sample upper envelopes over many policies (optimistic); the cross-fitted table in the run's
summary.md is the unbiased comparison. Writes PNG (300 dpi), PDF and the plotted points as CSV.

    .venv-fig/bin/python scripts/pruning_figure.py --run artifacts/runs/pruning-strategies-...
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator, PercentFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jev_dllm.experiments.selection import new_run  # noqa: E402

BLUE, ORANGE, GRAY, INK, INK2, GRID = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666", "#e6e6e6"
TASKS = (("gsm8k", "GSM8K"), ("math", "MATH"), ("mbpp", "MBPP"))
NEW = {"A_two_stage", "B_adaptive", "C_abandon", "D_combined"}


def frontier(points):
    best, out = -1.0, []
    for x, y in sorted(points):
        if y > best + 1e-12:
            out.append((x, y))
            best = y
    return out


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--floor", type=json.loads, default={"gsm8k": 0.36, "math": 0.35, "mbpp": 0.60},
                   help="share of complete-8 forward calls already spent when 8 drafts reach the first checkpoint")
    a = p.parse_args()
    run = (ROOT / a.run).resolve()
    grid = [json.loads(l) for l in (run / "evaluation_private" / "grid.jsonl").read_text().splitlines()]
    out = new_run(ROOT / "artifacts/runs", "pruning-figure")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    rows = []
    for ax, (task, title) in zip(axes, TASKS):
        style(ax)
        g = [r for r in grid if r["task"] == task]
        comp = sorted((r["nfe_fraction"], r["accuracy"], r["label"]) for r in g
                      if r["family"] == "complete" and int(r["label"].split("=")[1]) <= 8)
        fixed = frontier([(r["nfe_fraction"], r["accuracy"]) for r in g if r["family"] == "fixed_jev"])
        new = frontier([(r["nfe_fraction"], r["accuracy"]) for r in g if r["family"] in NEW])
        low = comp[0][1] - 0.04
        high = max(y for _, y in fixed + new + [(x, y) for x, y, _ in comp]) + 0.02
        fixed = [(x, max(y, low)) for x, y in fixed]
        new = [(x, max(y, low)) for x, y in new]
        ax.set_ylim(low, high)
        ax.axvspan(0, a.floor[task], color="#f4f4f4", zorder=0)
        ax.text(a.floor[task] / 2, 0.03, f"{a.floor[task]:.0%} of the work is\nspent before the\nfirst checkpoint", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=8, color=INK2)
        ax.step([x for x, _ in fixed], [y for _, y in fixed], where="post", color=GRAY, linewidth=2,
                label="Week 5 fixed top-K (Jev), best per budget")
        ax.step([x for x, _ in new], [y for _, y in new], where="post", color=ORANGE, linewidth=2,
                label="strategies A–D, best per budget")
        ax.plot([x for x, _, _ in comp], [y for _, y, _ in comp], color=BLUE, linewidth=2, marker="o", markersize=5,
                label="complete sampling, N = 1…8", zorder=3)
        for x, y, lab in comp:
            n = int(lab.split("=")[1])
            if n in (1, 2, 4, 8):
                ax.annotate(f"N={n}", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color=INK)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlim(0, 1.05)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
        ax.set_xlabel("LLaDA forward calls (share of complete N = 8)", fontsize=9, color=INK2)
        for name, pts in (("complete", [(x, y) for x, y, _ in comp]), ("fixed_top_k_frontier", fixed), ("a_to_d_frontier", new)):
            rows += [{"task": task, "series": name, "nfe_fraction": round(x, 4), "accuracy": y} for x, y in pts]
    axes[0].set_ylabel("Final accuracy (Jev selects)", fontsize=9, color=INK2)
    handles, labels = axes[0].get_legend_handles_labels()
    order = [2, 0, 1]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower center", ncol=3, fontsize=9,
               frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Accuracy vs LLaDA compute: pruning vs simply sampling fewer candidates (development, 200 questions per task)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.text(0.01, -0.11, "Frontiers are in-sample bests over many policies (optimistic); cross-fitted comparisons are in the table. "
             "Budget excludes Jev latency.", fontsize=8, color=INK2)
    fig.tight_layout()
    stem = out / "pruning-accuracy-vs-compute"
    fig.savefig(f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    with open(f"{stem}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task", "series", "nfe_fraction", "accuracy"])
        w.writeheader()
        w.writerows(rows)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

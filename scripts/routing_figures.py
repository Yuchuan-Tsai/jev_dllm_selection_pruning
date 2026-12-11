"""Report figures for the routing pipeline (offline; no API calls). Needs matplotlib:
`python3 -m venv .venv-fig && .venv-fig/bin/pip install matplotlib` (versions in artifacts/figures-env.txt).

tradeoff   accuracy vs share escalated, one panel per task: line B (fast hosted weak model) and
           line A (LLaDA) as the Jev threshold sweeps, random escalation at the same rate, and
           line B's cross-fitted operating points.
Writes PNG (300 dpi), PDF and the plotted numbers as CSV.

    .venv-fig/bin/python scripts/routing_figures.py --line-b ANALYSIS_DIR --line-a ANALYSIS_DIR
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jev_dllm.experiments.selection import new_run  # noqa: E402

BLUE, ORANGE, GRAY, INK, INK2, GRID = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666", "#e6e6e6"
TASKS = (("gsm8k", "GSM8K"), ("math", "MATH"), ("mbpp", "MBPP"))


def curve(analysis: Path, strong: str, system: str, task: str) -> list[tuple[float, float]]:
    pts = set()
    with (analysis / "curves.csv").open() as f:
        for r in csv.DictReader(f):
            if r["task"] == task and r["strong"] == strong and r["system"] == system:
                pts.add((float(r["escalation_rate"]), float(r["accuracy"])))
    return sorted(pts)


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)


def tradeoff(b_dir: Path, a_dir: Path, strong: str, strong_label: str, weak_b: str, system: str, out: Path):
    b_metrics = json.loads((b_dir / "metrics.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    rows = []
    for ax, (task, title) in zip(axes, TASKS):
        style(ax)
        series = {"B": curve(b_dir, strong, system, task), "A": curve(a_dir, strong, system, task)}
        for key, color, name in (("B", BLUE, f"{weak_b} → Jev → {strong_label}"),
                                 ("A", ORANGE, f"LLaDA → Jev → {strong_label}")):
            pts = series[key]
            ax.plot([0, 1], [pts[0][1], pts[-1][1]], color=GRAY, linewidth=1.3, zorder=1,
                    label="random escalation, same rate" if key == "B" else None)
            ax.plot([e for e, _ in pts], [acc for _, acc in pts], color=color, linewidth=2,
                    solid_joinstyle="round", solid_capstyle="round", zorder=2, label=name)
            rows += [{"task": task, "line": key, "escalation_rate": e, "accuracy": acc} for e, acc in pts]
        ops = b_metrics["tasks"][task]["strong"][strong]["systems"][system]["operating_points"]
        for i, (rule, op) in enumerate(ops.items()):
            c = op["crossfit"]
            ax.scatter([c["escalation_rate"]], [c["accuracy"]], s=42, color=BLUE, edgecolor="white", linewidth=1.8,
                       zorder=4, label="cross-fitted thresholds (line B)" if i == 0 else None)
            name = "match" if rule == "match" else "≈30%"
            right = c["escalation_rate"] > 0.6  # keep the label clear of the panel's right-hand title
            ax.annotate(name, (c["escalation_rate"], c["accuracy"]),
                        xytext=(-4, -14) if right else (4, -13 if rule == "budget" else 7),
                        textcoords="offset points", fontsize=8.5, color=INK, ha="right" if right else "left")
            rows.append({"task": task, "line": f"B {rule} (cross-fitted)", "escalation_rate": c["escalation_rate"],
                         "accuracy": c["accuracy"]})
        strong_acc = series["B"][-1][1]
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK)
        ax.set_title(f"{strong_label} alone: {strong_acc:.1%}", loc="right", fontsize=9, color=INK2)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(0.45, 1.01)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("questions escalated to the strong model", fontsize=9, color=INK2)
    axes[0].set_ylabel("accuracy", fontsize=9, color=INK2)
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(n) for n in labels if "random" not in n] + [labels.index(n) for n in labels if "random" in n]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left", ncol=4, frameon=False,
               fontsize=9, bbox_to_anchor=(0.045, 0.935), labelcolor=INK2)
    fig.suptitle(f"Accuracy vs share of questions escalated to {strong_label} (development set, 200 questions per task)",
                 x=0.05, y=0.99, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.05, 0.01, "Curves: every Jev threshold on development data (escalate when Jev p(correct) < τ). "
             "Dots: thresholds chosen by 2-fold cross-fitting and frozen for held-out. Random: exact expectation.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.87))
    stem = out / "tradeoff-accuracy-vs-escalation"
    fig.savefig(f"{stem}.png", dpi=300)
    fig.savefig(f"{stem}.pdf")
    plt.close(fig)
    with open(f"{stem}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task", "line", "escalation_rate", "accuracy"])
        w.writeheader()
        w.writerows(rows)
    return stem


STRONG_LABELS = {"gpt-6-luna": "GPT-6 Luna", "deepseek-flash-offpeak": "DS Flash off-peak", "deepseek-flash-peak": "DS Flash",
                 "deepseek-v4-pro-peak": "DS V4 Pro*", "gpt-6.2-sol": "GPT-6.2 Sol*", "claude-sonnet-5-5": "Sonnet 5.5*",
                 "gpt-6.2-astra": "GPT-6.2 Astra", "claude-opus-5-5": "Opus 5.5"}


LABELLED = {"claude-sonnet-5-5", "claude-opus-5-5"}


def breakeven(b_dir: Path, a_dir: Path, probe_dir: Path, ref: str, system: str, weak_b: str, out: Path):
    """Money saved vs always-strong as a function of the strong model's price per question.

    At line B's / line A's cross-fitted ~30% operating point (thresholds chosen with `ref`), the bill per
    question is fixed (weak + Jev) + k * e * S, where S is the strong model's cost per question, e the
    escalation rate and k the measured cost ratio of escalated questions to an average question. Saved
    share = 1 - k*e - fixed/S; break-even S* = fixed / (1 - k*e). Dots: strong models we measured.
    """
    metrics = {"B": json.loads((b_dir / "metrics.json").read_text()), "A": json.loads((a_dir / "metrics.json").read_text())}
    probe = json.loads((probe_dir / "summary.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    rows = []
    import math as _m
    for ax, (task, title) in zip(axes, TASKS):
        style(ax)
        ax.axhline(0, color=INK2, linewidth=1)
        costs = {}
        for name, blk in metrics["A"]["tasks"][task]["strong"].items():
            u = blk["always_strong"]["usd_per_question"]
            if u > 0:
                costs[name] = (u, "development")
        for name, pr in probe["tasks"][task]["probe"].items():
            costs.setdefault(name, (pr["usd_per_question"], "20-question probe"))
        xs = [10 ** (i / 50) for i in range(-125, 76)]  # $0.003 to $30 per 1,000 questions
        for key, color, label in (("B", BLUE, f"{weak_b} → Jev → strong"), ("A", ORANGE, "LLaDA → Jev → strong")):
            blk = metrics[key]["tasks"][task]["strong"][ref]
            op = blk["systems"][system]["operating_points"]["budget"]["crossfit"]
            full = blk["always_strong"]["usd_per_question"]
            e = op["escalation_rate"]
            fixed = op["weak_usd_per_question"] + op["gate_usd_per_question"]
            k = op["strong_usd_per_question"] / (e * full) if e > 0 else 1.0
            ys = [1 - k * e - fixed / (x / 1000) for x in xs]
            ax.plot(xs, ys, color=color, linewidth=2, label=label)
            star = fixed / (1 - k * e) * 1000
            rows.append({"task": task, "line": key, "escalation_rate": e, "fixed_usd_per_question": fixed,
                         "escalated_cost_ratio_k": k, "breakeven_usd_per_1000": star})
            ax.annotate(f"${star:.2f}", (star, 0), xytext=(5, -13) if key == "B" else (-5, 6), textcoords="offset points",
                        fontsize=8.5, color=INK, ha="left" if key == "B" else "right")
            ax.scatter([star], [0], s=26, color=color, edgecolor="white", linewidth=1.5, zorder=5)
            if key == "B":
                for i, (name, (u, src)) in enumerate(sorted(costs.items(), key=lambda kv: kv[1][0])):
                    if name == "gpt-6-luna":
                        continue  # line B's weak model itself
                    x = u * 1000
                    y = 1 - k * e - fixed / u
                    ax.scatter([x], [y], s=30, color=INK, edgecolor="white", linewidth=1.5, zorder=6)
                    if name in LABELLED:
                        ax.annotate(STRONG_LABELS[name], (x, y), xytext=(0, -12 if name != "claude-opus-5-5" else 9),
                                    textcoords="offset points", fontsize=8, color=INK2,
                                    ha="center" if name != "claude-opus-5-5" else "right")
                    rows.append({"task": task, "line": "strong model", "model": name, "usd_per_1000": x, "source": src,
                                 "saved_share_line_b": y})
        ax.set_xscale("log")
        ax.set_xlim(0.003, 30)
        ax.set_ylim(-1.0, 0.9)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:g}"))
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK)
        ax.set_xlabel("strong model cost per 1,000 questions (log scale)", fontsize=9, color=INK2)
    axes[0].set_ylabel("money saved vs strong model alone", fontsize=9, color=INK2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.045, 0.935), labelcolor=INK2)
    fig.suptitle("When does Jev routing save money? Saving vs the strong model's price (≈30% escalated, development set)",
                 x=0.05, y=0.99, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.05, 0.01, "Numbers on the 0% line: break-even strong-model price per 1,000 questions. Dots, cheapest to dearest: DS Flash off-peak, "
             "DS Flash, DS V4 Pro*, GPT-6.2 Sol*,\nSonnet 5.5*, GPT-6.2 Astra, Opus 5.5 (* = 20-question probe). "
             "Escalation rate and escalated-question cost from the Opus 5.5 operating point. Qwen3-14B (our GPU) has no token bill.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 0.87))
    stem = out / "breakeven-saving-vs-strong-price"
    fig.savefig(f"{stem}.png", dpi=300)
    fig.savefig(f"{stem}.pdf")
    plt.close(fig)
    (Path(f"{stem}.json")).write_text(json.dumps(rows, indent=1))
    return stem


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--line-b", type=Path, required=True)
    p.add_argument("--line-a", type=Path, required=True)
    p.add_argument("--strong", default="claude-opus-5-5")
    p.add_argument("--strong-label", default="Opus 5.5")
    p.add_argument("--weak-b-label", default="GPT-6 Luna")
    p.add_argument("--system", default="jev@1")
    p.add_argument("--probe", type=Path, help="strong-probe run with summary.json (adds the break-even figure)")
    a = p.parse_args()
    out = new_run(ROOT / "artifacts/runs", "routing-figures")
    stem = tradeoff((ROOT / a.line_b).resolve(), (ROOT / a.line_a).resolve(), a.strong, a.strong_label,
                    a.weak_b_label, a.system, out)
    figures = [f"{stem}.png"]
    if a.probe:
        figures.append(f"{breakeven((ROOT / a.line_b).resolve(), (ROOT / a.line_a).resolve(), (ROOT / a.probe).resolve(), a.strong, a.system, a.weak_b_label, out)}.png")
    print(json.dumps({"status": "complete", "directory": str(out), "figures": figures, "api_calls": 0}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

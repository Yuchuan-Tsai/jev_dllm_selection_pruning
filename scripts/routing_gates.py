"""Gate comparison: which score should decide escalation? (offline; no API calls)

For each analysis run (one weak model) and strong model, every available gate is read off its
development curve at the same footing:
  AUROC          how well the score ranks wrong weak answers below right ones
  acc@30%        best accuracy with at most 30% of questions escalated
  esc for match  fewest escalations that reach always-strong accuracy minus 1 point
Gates: jev@k (Jev p(correct), best of k answers), confidence@1 (LLaDA commit probability),
consistency@k (majority share of k answers), qwen_judge@1 (Qwen2.5-7B yes probability),
prm@1 (Qwen2.5-Math-PRM), oracle@1 (true label, upper bound). @k gates pay for k weak answers.

    python3 scripts/routing_gates.py --analysis A_DIR --label "LLaDA" --analysis B_DIR --label "GPT-6 Luna"
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jev_dllm.experiments.selection import new_run, write_json  # noqa: E402

NAMES = {"jev@1": "Jev, 1 answer", "jev@4": "Jev, best of 4", "jev@8": "Jev, best of 8",
         "confidence@1": "LLaDA confidence", "consistency@4": "self-consistency, 4 answers",
         "consistency@8": "self-consistency, 8 answers", "qwen_judge@1": "Qwen2.5-7B judge",
         "prm@1": "Qwen2.5-Math-PRM", "oracle@1": "oracle (true label)"}


def read_curve(entry: dict) -> list[dict]:
    return sorted(entry["curve"], key=lambda p: (p["escalation_rate"], -p["accuracy"]))


def acc_at(curve: list[dict], rate: float) -> float:
    return max(p["accuracy"] for p in curve if p["escalation_rate"] <= rate + 1e-9)


def esc_for(curve: list[dict], target: float):
    ok = [p["escalation_rate"] for p in curve if p["accuracy"] >= target - 1e-9]
    return min(ok) if ok else None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--analysis", type=Path, action="append", required=True)
    p.add_argument("--label", action="append", required=True)
    p.add_argument("--strong", default="claude-opus-5-5")
    p.add_argument("--rate", type=float, default=0.30)
    a = p.parse_args()
    out = new_run(ROOT / "artifacts/runs", "routing-gates")
    result, lines = {}, ["# Gate comparison: which score should decide escalation?", "",
                         f"Strong model `{a.strong}`, development data (200 questions per task), every gate read off its "
                         f"full threshold curve. acc@{a.rate:.0%}: best accuracy with at most {a.rate:.0%} escalated. "
                         "Esc. for match: fewest escalations reaching always-strong accuracy − 1 point. "
                         "@k gates pay for k weak answers (and k Jev calls for jev@k). The oracle escalates exactly the wrong answers, so its "
                         "esc. for match is the lower bound; its acc@30% is not defined on a threshold curve.", ""]
    for analysis, label in zip(a.analysis, a.label):
        m = json.loads(((ROOT / analysis).resolve() / "metrics.json").read_text())
        result[label] = {}
        lines += [f"## Weak model: {label}", ""]
        for task, t in m["tasks"].items():
            block = t["strong"][a.strong]
            target = block["always_strong"]["accuracy"] - 0.01
            rows = {}
            for system, entry in block["systems"].items():
                c = read_curve(entry)
                rows[system] = {"auroc": entry["auroc_weak_correct"], "acc_at_rate": acc_at(c, a.rate),
                                "escalation_for_match": esc_for(c, target), "weak_only": entry["always_weak"]["accuracy"]}
            result[label][task] = {"always_strong": block["always_strong"]["accuracy"], "gates": rows}
            lines += [f"### {task} (always-strong {block['always_strong']['accuracy']:.1%})", "",
                      f"| Gate | AUROC | acc@{a.rate:.0%} | Esc. for match |", "|---|---:|---:|---:|"]
            for system, r in sorted(rows.items(), key=lambda kv: (kv[0] == "oracle@1", -kv[1]["auroc"])):
                e = "—" if r["escalation_for_match"] is None else f"{r['escalation_for_match']:.1%}"
                acc = "—" if system == "oracle@1" else f"{r['acc_at_rate']:.1%}"  # oracle only escalates all wrong answers or none
                lines.append(f"| {NAMES.get(system, system)} | {r['auroc']:.3f} | {acc} | {e} |")
            lines.append("")
    (out / "summary.md").write_text("\n".join(lines))
    write_json(out / "summary.json", {"strong": a.strong, "rate": a.rate, "analyses": [str(x) for x in a.analysis],
                                      "results": result, "api_calls": 0})
    print(json.dumps({"status": "complete", "directory": str(out), "api_calls": 0}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

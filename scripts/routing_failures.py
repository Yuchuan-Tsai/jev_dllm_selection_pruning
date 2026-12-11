"""Failure analysis of one routing operating point (offline; no API calls).

For every question of an analysis run (cross-fitted outcomes) it sorts the routing decision into:
  missed      Jev passed a wrong weak answer (not escalated, weak wrong)
  wasted      escalated although the weak answer was right
  both_wrong  escalated, but the strong model was wrong too
  rescued     escalated, weak wrong, strong right
  kept        not escalated, weak right
and writes counts (summary.md, shareable) plus examples with answer text
(evaluation_private/examples.md, team only): the most confident misses, the least confident
wasted escalations, and every both_wrong case, up to --per-task examples per task.

    python3 scripts/routing_failures.py --analysis-dir DIR --sources CONFIG --strong claude-opus-5-5
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jev_dllm.experiments import routing as R  # noqa: E402
from jev_dllm.experiments.selection import new_run, write_json  # noqa: E402

KINDS = ("kept", "rescued", "missed", "wasted", "both_wrong")


def kind(escalated: bool, weak_ok: bool, strong_ok: bool) -> str:
    if not escalated:
        return "kept" if weak_ok else "missed"
    if weak_ok:
        return "wasted"
    return "rescued" if strong_ok else "both_wrong"


def snippet(text: str, n: int = 400) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n] + " …"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--analysis-dir", type=Path, required=True)
    p.add_argument("--sources", required=True)
    p.add_argument("--strong", required=True)
    p.add_argument("--system", default="jev@1")
    p.add_argument("--rule", default="budget")
    p.add_argument("--per-task", type=int, default=10)
    p.add_argument("--label", default="")
    a = p.parse_args()
    analysis = (ROOT / a.analysis_dir).resolve()
    sources, _ = R.load_config(ROOT, a.sources)
    protocol, _ = R.load_config(ROOT, R.PROTOCOL)
    outcomes = [r for r in R.read_jsonl(analysis / "evaluation_private/outcomes.jsonl")
                if r["strong"] == a.strong and r["system"] == a.system and r["rule"] == a.rule]
    out = new_run(ROOT / "artifacts/runs", "routing-failures")
    (out / "evaluation_private").mkdir()
    counts, examples = {}, ["# Routing failure examples (team only: contains answers and correctness)", ""]
    for task, spec in sources["tasks"].items():
        data = R.load_task(ROOT, task, spec, protocol)
        rows = {r["question_id"]: r for r in R.weak_rows(data, a.system)}
        strong = data.strong[a.strong]
        texts = {}
        for c in R.read_jsonl(ROOT / spec["weak"]["pool"] / "candidates.jsonl"):
            texts[c["candidate_id"]] = c["text"]
        prompts = {}
        qfile = spec.get("questions") or next((s.get("questions") for s in spec["strong"].values() if s.get("questions")), None)
        if qfile:
            prompts = {q["question_id"]: q["prompt"] for q in json.loads((ROOT / qfile).read_text())}
        decided = []
        for o in outcomes:
            if o["task"] != task:
                continue
            r = rows[o["question_id"]]
            k = kind(o["escalated"], r["weak_ok"], strong[o["question_id"]].correct)
            decided.append((k, r, o))
        c = Counter(k for k, _, _ in decided)
        n = len(decided)
        counts[task] = {"questions": n, **{k: c.get(k, 0) for k in KINDS}}
        picks = sorted([d for d in decided if d[0] == "missed"], key=lambda d: -d[1]["score"])[:4]
        picks += sorted([d for d in decided if d[0] == "wasted"], key=lambda d: d[1]["score"])[:3]
        picks += [d for d in decided if d[0] == "both_wrong"][:a.per_task - len(picks)]
        examples += [f"## {task} → {a.strong} ({a.system}, {a.rule})", ""]
        for k, r, o in picks[:a.per_task]:
            examples += [f"### {k}: {r['question_id']} (Jev {r['score']:.3f})", "",
                         f"- Question: {snippet(prompts.get(r['question_id'], '(prompt not recorded)'), 300)}",
                         f"- Weak answer ({'right' if r['weak_ok'] else 'wrong'}): {snippet(texts.get(r['candidate_id'], ''))}",
                         f"- Strong model: {'right' if strong[r['question_id']].correct else 'wrong'}", ""]
    lines = [f"# Routing failure analysis {a.label}".rstrip(), "",
             f"Analysis `{analysis.name}`, sources `{a.sources}`, strong `{a.strong}`, {a.system} at the "
             f"cross-fitted `{a.rule}` point.", "",
             "| Task | Questions | Kept (weak right, not escalated) | Rescued (escalated, strong right) | "
             "Missed (Jev passed a wrong answer) | Wasted (escalated a right answer) | Both wrong |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for task, cn in counts.items():
        q = cn["questions"]
        lines.append(f"| {task} | {q} | " + " | ".join(f"{cn[k]} ({cn[k] / q:.1%})" for k in KINDS) + " |")
    lines += ["", "Missed answers cost accuracy; wasted escalations cost money and time; both-wrong cases no router can fix.", ""]
    (out / "summary.md").write_text("\n".join(lines))
    (out / "evaluation_private/examples.md").write_text("\n".join(examples))
    write_json(out / "summary.json", {"analysis": analysis.name, "sources": a.sources, "strong": a.strong,
                                      "system": a.system, "rule": a.rule, "counts": counts, "api_calls": 0})
    print(json.dumps({"status": "complete", "directory": str(out), "counts": counts}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

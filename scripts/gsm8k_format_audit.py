"""Week 5 GSM8K formatting-only audit for any answer pool (offline; no API calls).

The audit un-escapes currency (\\$ -> $) and braced thousands separators ({,} -> ,) and then runs
the unchanged gsm8k_units_v3 numeric scorer. It changes no answer text and adds no semantic
normalization. `--check` re-derives the Week 5 audit grades from their saved answers and must
match all of them before any pool is relabeled.

    python3 scripts/gsm8k_format_audit.py --check
    python3 scripts/gsm8k_format_audit.py --pool POOL_DIR --references data/private/gsm8k-heldout-references.json --name NAME
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jev_dllm.evaluation.answers import numeric_answer, numeric_value  # noqa: E402
from jev_dllm.experiments import routing as R  # noqa: E402
from jev_dllm.experiments.selection import new_run, write_json  # noqa: E402

WEEK5_AUDIT = ("artifacts/downloads/hf-jd497-extracted/study-audits/records/week05/artifacts/week05/"
               "gsm8k-parser-overlap-audit-20261116/candidates.jsonl")


def audited_value(text: str):
    return numeric_answer(text.replace("\\$", "$").replace("{,}", ","), "gsm8k_units_v3")


def grade(c: dict, reference: str):
    valid = c["completed"] and not c["truncated"]
    value = audited_value(c["text"]) if valid else None
    return value, bool(value is not None and value == numeric_value(reference))


def check() -> dict:
    rows = R.read_jsonl(ROOT / WEEK5_AUDIT)
    bad = [r["candidate_id"] for r in rows if grade(r, r["reference"])[1] != bool(r["audited_correct"])]
    if bad:
        raise ValueError(f"Audit rule disagrees with Week 5 on {len(bad)} answers, e.g. {bad[0]}")
    return {"week5_answers_checked": len(rows), "disagreements": 0}


def relabel(pool: Path, references: Path, name: str, labels: Path | None = None) -> Path:
    check()
    refs = {r["question_id"]: r["answer"] for r in json.loads(references.read_text())}
    src = R._labels_file(labels or pool)
    original = {r["candidate_id"]: r for r in R.read_jsonl(src)}
    out_rows, changed = [], 0
    for c in R.read_jsonl(pool / "candidates.jsonl"):
        value, ok = grade(c, refs[c["question_id"]])
        base = original[c["candidate_id"]]
        changed += ok != bool(base["correct"])
        out_rows.append({**base, "correct": ok, "status": "parsed" if value is not None else "unparseable",
                         "extracted": None if value is None else str(value), "grading": "gsm8k_units_v3_formatting_audit"})
    out = new_run(ROOT / "artifacts/runs", f"audited-labels-gsm8k-{name}")
    (out / "evaluation_private").mkdir()
    path = out / "evaluation_private" / "labels.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in out_rows))
    rel = lambda p: str(p.resolve().relative_to(ROOT))
    write_json(out / "manifest.json", {
        "status": "complete", "task": "gsm8k", "name": name, "labels": len(out_rows), "changed_grades": changed,
        "original_accuracy": sum(bool(r["correct"]) for r in original.values()) / len(original),
        "audited_accuracy": sum(r["correct"] for r in out_rows) / len(out_rows),
        "inputs_sha256": {rel(pool / "candidates.jsonl"): R.sha256(pool / "candidates.jsonl"),
                          rel(src): R.sha256(src), rel(references): R.sha256(references)},
        "rule": "\\$ -> $, {,} -> , then gsm8k_units_v3 (Week 5 formatting audit)",
        "labels_sha256": R.sha256(path), "api_calls": 0})
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check", action="store_true")
    p.add_argument("--pool", type=Path)
    p.add_argument("--references", type=Path)
    p.add_argument("--name")
    a = p.parse_args()
    if a.check:
        print(json.dumps(check()))
        return 0
    out = relabel((ROOT / a.pool).resolve(), (ROOT / a.references).resolve(), a.name)
    m = json.loads((out / "manifest.json").read_text())
    print(json.dumps({"directory": str(out), **{k: m[k] for k in ("labels", "changed_grades", "original_accuracy", "audited_accuracy")}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

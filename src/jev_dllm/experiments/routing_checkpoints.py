"""Normalize Week 5 checkpoint records into early-exit (R3) inputs for one development task.

For the delivered weak trajectory (candidate index 0, the one the k=1 router keeps), each Week 5
checkpoint gives: the fully predicted draft at that point, the weak GPU seconds spent so far
(including the one prediction forward, which the continuation reuses), and Jev's
`eventual_correct` probability for that draft. Week 5 never graded the drafts themselves, so this
module grades them offline with the task's Week 2 scorer:

  gsm8k  numeric units v3 against the private reference (same scorer as the Week 2 labels)
  math   the frozen Math-Verify worker in the separate math environment
  mbpp   no sandbox here: a draft identical to the final answer inherits the final label;
         any other draft is `ungraded` and the evaluator counts exiting with it as wrong

Note the Jev question differs from a draft-correctness check: Week 5 asked whether continuing the
draft will end correct. The evaluator uses it as the checkpoint score either way and reports it.
Rows hold answer correctness, so they stay under evaluation_private/.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from ..evaluation import math500
from ..evaluation.answers import numeric_answer, numeric_value
from .selection import new_run, write_json

DEV_MANIFEST = "data/manifests/week02-dev.json"
PRESENTATIONS = ("fully_predicted", "raw_masks")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def references(root: Path, task: str) -> dict:
    relative = f"data/private/{task}-w2dev-references.json"
    expected = json.loads((root / DEV_MANIFEST).read_text())["files"].get(relative)
    if expected is not None and sha256(root / relative) != expected:
        raise ValueError("Private references differ from the development manifest")
    return {r["question_id"]: r["answer"] for r in json.loads((root / relative).read_text())}


def jev_scores(plan_dir: Path, presentation: str) -> dict:
    """(candidate_id, block) -> accepted Jev result for one presentation of the partial plan."""
    plan = json.loads((plan_dir / "plan.json").read_text())
    if plan.get("kind") != "partial":
        raise ValueError(f"{plan_dir} is not a Week 5 partial-draft Jev plan")
    responses = {}
    for name in os.listdir(plan_dir / "responses"):
        r = json.loads((plan_dir / "responses" / name).read_text())
        responses[r["request_sha256"]] = r["result"]
    accepted = {}
    for a in read_jsonl(plan_dir / "attempts.jsonl"):
        if a["event"] == "accepted":
            accepted[a["id"]] = a["request_sha256"]
    out = {}
    for req in read_jsonl(plan_dir / "requests.jsonl"):
        if req["presentation"] != presentation:
            continue
        sha = accepted.get(req["id"])
        if sha is None or sha not in responses:
            raise ValueError(f"No accepted Jev response for {req['id']}")
        out[(req["candidate_id"], int(req["checkpoint"]))] = responses[sha]
    return plan, out


def grade_drafts(root: Path, task: str, drafts: list[dict], finals: dict, final_labels: dict,
                 math_python: Path | None) -> dict:
    """draft key -> (correct or None, grading method)."""
    refs = references(root, task) if task in {"gsm8k", "math"} else {}
    graded = {}
    if task == "gsm8k":
        for d in drafts:
            gold = numeric_value(refs[d["question_id"]])
            value = numeric_answer(d["text"], "gsm8k_units_v3")
            graded[d["key"]] = (bool(value is not None and value == gold), "gsm8k_units_v3")
    elif task == "math":
        if math_python is None:
            raise ValueError("MATH drafts need --math-python (the frozen Math-Verify environment)")
        policy = math500.read(root / math500.POLICY)
        check = math500.worker(root, math_python, "validate", policy, controls=math500.read(root / math500.CONTROLS))
        if check["status"] != "passed":
            raise ValueError("Math scorer fixtures failed; inspect before grading drafts")
        by_question = {}
        for d in drafts:
            by_question.setdefault(d["question_id"], []).append(d)
        for qid, items in by_question.items():
            record = math500.worker(root, math_python, "question", policy, question={
                "question_id": qid, "reference": refs[qid],
                "candidates": [{"candidate_id": d["key"], "text": d["text"], "completed": True, "truncated": False}
                               for d in items]})
            for r in record["candidates"]:
                graded[r["candidate_id"]] = (bool(r["correct"]), "math500_math_verify_v1")
    elif task == "mbpp":
        for d in drafts:
            same = d["text"].strip() == finals[d["candidate_id"]].strip()
            graded[d["key"]] = (final_labels[d["candidate_id"]], "identical_to_final") if same else (None, "ungraded")
    else:
        raise ValueError(f"Unknown task {task}")
    return graded


def prepare(root: Path, task: str, pool: Path, plan: Path, labels: Path, presentation: str = "fully_predicted",
            candidate_index: int = 0, math_python: Path | None = None) -> Path:
    if presentation not in PRESENTATIONS:
        raise ValueError(f"presentation must be one of {PRESENTATIONS}")
    plan_body, scores = jev_scores(plan, presentation)
    if Path(plan_body["metadata"]["pool"]).name != pool.name:
        raise ValueError("Jev plan was made from a different pool")
    suffix = f"/c{candidate_index:02}"
    finals = {c["candidate_id"]: c["text"] for c in read_jsonl(pool / "candidates.jsonl")}
    final_labels = {r["candidate_id"]: bool(r["correct"])
                    for r in read_jsonl(labels / "evaluation_private" / "labels.jsonl")}
    costs = {r["candidate_id"]: r for r in read_jsonl(pool / "costs.jsonl")}
    drafts = []
    with (pool / "trajectories.jsonl").open() as f:
        for line in f:
            tr = json.loads(line)
            cid = tr["candidate_id"]
            if not cid.endswith(suffix):
                continue
            for cp in tr["checkpoints"]:
                block = int(cp["completed_blocks"])
                # Exiting always delivers the fully predicted draft, so its prediction forward is always paid;
                # `presentation` only chooses which Jev view of the checkpoint supplies the score.
                drafts.append({"key": f"{cid}/b{block}", "question_id": tr["question_id"], "candidate_id": cid,
                               "block": block, "total_blocks": int(cp["total_blocks"]), "text": cp["predicted_text"],
                               "gpu_s_spent": float(cp["predicted_gpu_seconds"])})
    graded = grade_drafts(root, task, drafts, finals, final_labels, math_python)
    out = new_run(root / "artifacts/runs", f"routing-checkpoints-{task}")
    rows = []
    for d in drafts:
        jev = scores[(d["candidate_id"], d["block"])]
        ok, method = graded[d["key"]]
        rows.append({"question_id": d["question_id"], "candidate_id": d["candidate_id"], "block": d["block"],
                     "total_blocks": d["total_blocks"], "presentation": presentation,
                     "predicted_correct": ok, "grading": method,
                     "jev_now": float(jev["eventual_correct_probability"]),
                     "jev_input_tokens": jev["usage"]["input_tokens"], "jev_output_tokens": jev["usage"]["output_tokens"],
                     "jev_seconds": float(jev.get("request_seconds") or 0.0), "gpu_s_spent": d["gpu_s_spent"],
                     "final_gpu_s": float(costs[d["candidate_id"]]["generation_gpu_seconds"]),
                     "final_correct": final_labels[d["candidate_id"]]})
    (out / "evaluation_private").mkdir()
    path = out / "evaluation_private" / "checkpoints.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    by_block = {}
    for r in rows:
        b = by_block.setdefault(str(r["block"]), {"drafts": 0, "graded": 0, "draft_correct": 0, "final_correct": 0})
        b["drafts"] += 1
        b["graded"] += r["predicted_correct"] is not None
        b["draft_correct"] += bool(r["predicted_correct"])
        b["final_correct"] += r["final_correct"]
    inputs = {str(p.relative_to(root)) if p.is_relative_to(root) else str(p): sha256(p) for p in (
        pool / "candidates.jsonl", pool / "costs.jsonl", pool / "trajectories.jsonl", plan / "plan.json",
        plan / "requests.jsonl", plan / "attempts.jsonl", labels / "evaluation_private" / "labels.jsonl")}
    write_json(out / "manifest.json", {
        "status": "complete", "task": task, "presentation": presentation, "candidate_index": candidate_index,
        "rows": len(rows), "by_block": by_block, "inputs_sha256": inputs,
        "checkpoints_sha256": sha256(path), "api_calls": 0,
        "note": "Jev score is Week 5 eventual_correct for the draft; draft grading per module docstring."})
    return out


def audited_labels(root: Path, audit: Path, model: str, original: Path) -> Path:
    """Label run with the Week 5 GSM8K formatting-only audit grades for one model.

    The audit (escaped currency, braced thousands separators, then the unchanged numeric scorer)
    re-grades saved answers; it changes no answer text. Every other field is kept from the
    original label run, whose primary grades must match the audit's primary grades exactly.
    """
    rows = [r for r in read_jsonl(audit / "candidates.jsonl") if r["model"] == model]
    if not rows:
        raise ValueError(f"No audited candidates for {model}")
    original_rows = {r["candidate_id"]: r for r in read_jsonl(original / "evaluation_private" / "labels.jsonl")}
    out_rows, changed = [], 0
    for r in rows:
        base = original_rows[r["candidate_id"]]
        if bool(base["correct"]) != bool(r["primary_correct"]):
            raise ValueError(f"Audit primary grade differs from the original label for {r['candidate_id']}")
        changed += bool(r["audited_correct"]) != bool(base["correct"])
        out_rows.append({**base, "correct": bool(r["audited_correct"]),
                         "status": "parsed" if r["audited_extracted"] is not None else "unparseable",
                         "extracted": r["audited_extracted"], "grading": "gsm8k_units_v3_formatting_audit"})
    if set(original_rows) != {r["candidate_id"] for r in rows}:
        raise ValueError("Audit does not cover exactly the original label run")
    out = new_run(root / "artifacts/runs", f"routing-audited-labels-gsm8k-{model}")
    (out / "evaluation_private").mkdir()
    path = out / "evaluation_private" / "labels.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in out_rows))
    rel = lambda p: str(p.relative_to(root)) if p.is_relative_to(root) else str(p)
    write_json(out / "manifest.json", {
        "status": "complete", "task": "gsm8k", "model": model, "labels": len(out_rows), "changed_grades": changed,
        "inputs_sha256": {rel(audit / "candidates.jsonl"): sha256(audit / "candidates.jsonl"),
                          rel(original / "evaluation_private" / "labels.jsonl"): sha256(original / "evaluation_private" / "labels.jsonl")},
        "labels_sha256": sha256(path), "api_calls": 0})
    return out

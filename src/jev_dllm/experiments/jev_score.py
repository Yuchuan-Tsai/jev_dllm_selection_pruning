"""Jev pointwise scores for new answer pools, with the exact Week 5 request (model and instructions).

Held-out routing applies thresholds frozen on Week 5 development scores, so a held-out answer
must be scored with the same Jev model and the same two noul instructions. The template is the
Week 5 final plan of the matching development task (math instructions for GSM8K and MATH, code
instructions for MBPP/HumanEval); only state.question and state.candidate change.

  plan  write requests.jsonl for every answer in a pool (no API calls)
  run   send unanswered requests (paid, TYPESAFE_API_KEY from the environment or the .env line);
        resumable; writes results.jsonl in the Week 2 live format that routing.jev_results reads.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import threading

from . import routing as R
from ..judges import pointwise
from ..schema import Candidate
from .selection import load_questions, new_run, write_json

VERSION = "jev_score_v1"
W5 = "artifacts/downloads/hf-jd497-extracted/hosted-extension/records/week05/artifacts/runs/"
TEMPLATES = {"gsm8k": W5 + "w5plan-final-20261115T012334Z-70599082",
             "math": W5 + "w5plan-final-20261115T012334Z-41357f45",
             "mbpp": W5 + "w5plan-final-20261115T012335Z-a49baac1"}


def template(root: Path, dev_task: str) -> dict:
    """The one (model, questions) pair every request of the Week 5 plan used."""
    seen = {}
    for r in R.read_jsonl(root / TEMPLATES[dev_task] / "requests.jsonl"):
        body = r["request"]
        seen[json.dumps({"model": body["model"], "questions": body["questions"]}, sort_keys=True)] = None
    if len(seen) != 1:
        raise ValueError(f"Week 5 {dev_task} plan does not use one fixed Jev request template")
    return json.loads(next(iter(seen)))


def plan(root: Path, pool: Path, questions_path: str | Path, dev_task: str) -> Path:
    tmpl = template(root, dev_task)
    questions = {q.question_id: q for q in load_questions(root / questions_path)}
    out = new_run(root / "artifacts/runs", f"jev-score-{pool.parent.name}-{pool.name}")
    rows = []
    for c in R.read_jsonl(pool / "candidates.jsonl"):
        cand = Candidate(question_id=c["question_id"], candidate_id=c["candidate_id"], seed=int(c.get("seed") or 0),
                         text=c["text"], completed=bool(c["completed"]), truncated=bool(c["truncated"]))
        request = {"model": tmpl["model"], "state": pointwise.pointwise_state(questions[c["question_id"]], cand),
                   "questions": tmpl["questions"]}
        rows.append({"id": c["candidate_id"], "question_id": c["question_id"], "candidate_id": c["candidate_id"],
                     "request": request})
    with (out / "requests.jsonl").open("x") as s:
        for r in rows:
            s.write(json.dumps(r, ensure_ascii=False) + "\n")
    write_json(out / "plan.json", {
        "version": VERSION, "kind": "pointwise_rescore", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "pool": str(pool.relative_to(root)), "candidates_sha256": R.sha256(pool / "candidates.jsonl"),
        "questions": str(questions_path), "questions_sha256": R.sha256(root / questions_path),
        "development_task": dev_task, "template_plan": TEMPLATES[dev_task],
        "template_requests_sha256": R.sha256(root / TEMPLATES[dev_task] / "requests.jsonl"),
        "jev_model": tmpl["model"], "code_sha256": R.sha256(Path(__file__)),
        "requests": len(rows), "requests_sha256": R.sha256(out / "requests.jsonl"), "api_calls": 0})
    return out


def _load_key(root: Path) -> None:
    if not os.environ.get("TYPESAFE_API_KEY"):
        from ..judges.credentials import load_api_key
        load_api_key(root / ".env")  # reads only the TYPESAFE_API_KEY line


def run(root: Path, plan_dir: Path, workers: int = 8, limit: int | None = None, post=None) -> dict:
    body = json.loads((plan_dir / "plan.json").read_text())
    if R.sha256(plan_dir / "requests.jsonl") != body["requests_sha256"]:
        raise ValueError("requests.jsonl changed since planning")
    results = plan_dir / "results.jsonl"
    done = {r["candidate_id"] for r in R.read_jsonl(results)} if results.exists() else set()
    todo = [r for r in R.read_jsonl(plan_dir / "requests.jsonl") if r["candidate_id"] not in done]
    if limit is not None:
        todo = todo[:limit]
    if post is None:
        _load_key(root)
        post = lambda req: pointwise.post(req, pointwise.parse_pointwise_response, 60)
    (plan_dir / "raw").mkdir(exist_ok=True)
    lock, errors = threading.Lock(), []

    def one(r):
        try:
            res = post(r["request"])
        except Exception as exc:  # no automatic retry: rerun the command to resend
            with lock:
                errors.append(r["id"])
                with (plan_dir / "errors.jsonl").open("a") as s:
                    s.write(json.dumps({"id": r["id"], "error_type": type(exc).__name__, "message": str(exc)[:300],
                                        "time_utc": datetime.now(timezone.utc).isoformat()}) + "\n")
            return
        raw = json.dumps(res.pop("raw_response", None), sort_keys=True)
        digest = hashlib.sha256(raw.encode()).hexdigest()
        row = {"kind": "pointwise", "question_id": r["question_id"], **res, "raw_sha256": digest,
               "time_utc": datetime.now(timezone.utc).isoformat()}
        if row["candidate_id"] != r["candidate_id"]:
            raise ValueError(f"Jev answered for {row['candidate_id']}, expected {r['candidate_id']}")
        with lock:
            (plan_dir / "raw" / f"{digest}.json").write_text(raw)
            with results.open("a") as s:
                s.write(json.dumps(row) + "\n")

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        list(ex.map(one, todo))
    rows = R.read_jsonl(results) if results.exists() else []
    tokens_in = sum(r["usage"]["input_tokens"] for r in rows)
    tokens_out = sum(r["usage"]["output_tokens"] for r in rows)
    return {"attempted": len(todo), "scored": len(rows), "planned": body["requests"], "errors": len(errors),
            "input_tokens": tokens_in, "output_tokens": tokens_out}

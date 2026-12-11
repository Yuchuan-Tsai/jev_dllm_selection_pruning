"""Small paid probe of frontier reasoning models as the routing strong model.

Three steps, each its own command (scripts/routing.py probe-plan / probe-run / probe-label):

  plan   fix the question subset, render prompts, write requests.jsonl. No API calls.
  run    send the requests that have no response yet, one answer per question, under a hard
         dollar budget: before each request the worst case (prompt + the task's output cap at list
         price) is reserved, so the recorded spend can never pass the budget. Resumable.
  label  grade the answers with the Week 2 scorers (GSM8K units v3, MATH Math-Verify,
         MBPP single-block in offline Docker), write hosted_pool-compatible pool and label
         directories, and a summary next to LLaDA, the Jev gate and the strong models already
         measured on the same questions.

API keys come only from the environment (ANTHROPIC_API_KEY, OPENAI_API_KEY, DEEPSEEK_API_KEY)
and are never written anywhere. Answers and labels stay in the run directory; labels are in
evaluation_private/.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, median
import threading
import time

from . import routing as R
from .selection import load_questions, new_run, write_json

VERSION = "strong_probe_v1"
CONFIG = "configs/routing/strong-probe-v1.json"
KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "deepseek": "DEEPSEEK_API_KEY"}
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
CODE_FILES = ("src/jev_dllm/experiments/strong_probe.py",)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def select_questions(question_ids: list[str], n: int, salt: str) -> list[str]:
    """Deterministic subset: the n ids with the smallest sha256(salt:id)."""
    return sorted(question_ids, key=lambda q: sha256_text(f"{salt}:{q}"))[:n]


def render(template: str, slot: str, prompt: str) -> str:
    if template.count(slot) != 1:
        raise ValueError(f"Prompt template must contain {slot} exactly once")
    return template.replace(slot, prompt)


def request_body(spec: dict, content: str, max_tokens: int, seed: int | None = None) -> dict:
    """Provider request body (keyword arguments for the SDK call). Plain answer mode by default
    (thinking off where the API allows it). No sampling parameters unless the model spec pins them
    (`sampling`, `seeded`), as for a weak model that must match its Week 5 generation settings."""
    body = _base_body(spec, content, max_tokens)
    body.update(spec.get("sampling", {}))
    if spec.get("seeded") and seed is not None:
        body["seed"] = seed
    return body


def candidate_seed(salt: str, model: str, candidate_id: str) -> int:
    return int(hashlib.sha256(f"{salt}:{model}:{candidate_id}".encode()).hexdigest()[:16], 16) >> 1


def _base_body(spec: dict, content: str, max_tokens: int) -> dict:
    messages = [{"role": "user", "content": content}]
    provider = spec["provider"]
    if provider == "anthropic":
        body = {"model": spec["model"], "max_tokens": max_tokens, "messages": messages,
                "thinking": {"type": "between_tools" if spec.get("thinking") == "off" else "adaptive"}}
        if spec.get("effort"):
            body["output_config"] = {"effort": spec["effort"]}
        return body
    if provider == "openai":
        return {"model": spec["model"], "messages": messages, "max_completion_tokens": max_tokens,
                "reasoning_effort": spec["reasoning_effort"], "store": False}
    if provider == "deepseek":
        return {"model": spec["model"], "messages": messages, "max_tokens": max_tokens,
                "extra_body": {"thinking": {"type": spec["thinking"]}}}
    raise ValueError(f"Unknown provider {provider}")


def normalize(provider: str, resp: dict) -> dict:
    """Answer text, token usage and stop status from a provider response (as a plain dict)."""
    if provider == "anthropic":
        usage = resp.get("usage") or {}
        text = "".join(b.get("text", "") for b in resp.get("content") or [] if b.get("type") == "text")
        stop = resp.get("stop_reason")
        tin = (usage.get("input_tokens") or 0) + (usage.get("cache_creation_input_tokens") or 0) \
            + (usage.get("cache_read_input_tokens") or 0)
        return {"text": text, "input_tokens": tin, "output_tokens": usage.get("output_tokens") or 0,
                "reasoning_tokens": None, "finish_reason": stop, "truncated": stop == "max_tokens",
                "completed": stop in ("end_turn", "stop_sequence")}
    choice = (resp.get("choices") or [{}])[0]
    usage = resp.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    finish = choice.get("finish_reason")
    return {"text": (choice.get("message") or {}).get("content") or "",
            "input_tokens": usage.get("prompt_tokens") or 0, "output_tokens": usage.get("completion_tokens") or 0,
            "reasoning_tokens": details.get("reasoning_tokens"), "finish_reason": finish,
            "truncated": finish == "length", "completed": finish == "stop"}


def make_client(provider: str):
    if provider == "anthropic":
        import anthropic
        return anthropic.Anthropic(max_retries=4)
    import openai
    if provider == "openai":
        return openai.OpenAI(max_retries=4)
    return openai.OpenAI(api_key=os.environ[KEY_ENV["deepseek"]], base_url=DEEPSEEK_BASE_URL, max_retries=4)


def sdk_versions() -> dict:
    from importlib import metadata
    import platform
    out = {"python": platform.python_version()}
    for name in ("anthropic", "openai"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def call(provider: str, client, body: dict) -> dict:
    if provider == "anthropic":
        # Streaming avoids HTTP timeouts at a large max_tokens; the final message is the same object.
        with client.messages.stream(**body) as stream:
            return stream.get_final_message().model_dump(mode="json")
    return client.chat.completions.create(**body).model_dump(mode="json")


class Budget:
    """Reserve the worst case before a request, settle to the actual cost after it."""

    def __init__(self, cap: float, spent: float = 0.0):
        self.cap, self.spent, self.reserved = cap, spent, 0.0
        self.lock = threading.Lock()

    def reserve(self, amount: float) -> bool:
        with self.lock:
            if self.spent + self.reserved + amount > self.cap:
                return False
            self.reserved += amount
            return True

    def settle(self, reserved: float, actual: float) -> None:
        with self.lock:
            self.reserved -= reserved
            self.spent += actual


# --------------------------------------------------------------------------- plan

def plan(root: Path, models: list[str] | None = None, config_path: str | Path = CONFIG,
         protocol_path: str | Path = R.PROTOCOL, per_task: int | None = None) -> Path:
    config, config_file = R.load_config(root, config_path)
    protocol, protocol_file = R.load_config(root, protocol_path)
    models = models or config["default_models"]
    unknown = [m for m in models if m not in config["models"]]
    if unknown:
        raise ValueError(f"Unknown probe models: {unknown}")
    for m in models:
        if config["models"][m]["price"] not in protocol["usd_per_million_tokens"]:
            raise ValueError(f"No price for {m} in {protocol_path}")
    n = per_task or config["questions_per_task"]
    out = new_run(root / "artifacts/runs", "strong-probe")
    requests, questions, inputs = [], {}, {}
    for task, spec in config["tasks"].items():
        rows = {q.question_id: q for q in load_questions(root / spec["questions"])}
        template = (root / spec["prompt"]).read_text()
        chosen = select_questions(sorted(rows), len(rows) if n == "all" else n, config["selection_salt"])
        questions[task] = chosen
        inputs[spec["questions"]] = R.sha256(root / spec["questions"])
        inputs[spec["prompt"]] = R.sha256(root / spec["prompt"])
        for qid in chosen:
            content = render(template, spec["slot"], rows[qid].prompt)
            for m in models:
                for j in range(int(config["models"][m].get("candidates", 1))):
                    cid = f"{qid}/c{j:02d}"
                    row = {"id": f"{m}/{cid}", "model": m, "task": task, "question_id": qid,
                           "candidate_id": cid, "max_tokens": spec["max_output_tokens"], "content": content}
                    if config["models"][m].get("seeded"):
                        row["seed"] = candidate_seed(config["selection_salt"], m, cid)
                    requests.append(row)
    with (out / "requests.jsonl").open("x") as stream:
        for r in requests:
            stream.write(json.dumps(r, ensure_ascii=False) + "\n")
    write_json(out / "plan.json", {
        "version": VERSION, "status": "planned", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": config.get("split", "dev"),
        "config": str(config_path), "config_sha256": R.sha256(config_file),
        "protocol": str(protocol_path), "protocol_sha256": R.sha256(protocol_file),
        "code_sha256": {CODE_FILES[0]: R.sha256(Path(__file__))}, "git_commit": R.git_commit(root),
        "models": {m: config["models"][m] for m in models},
        "prices": {m: protocol["usd_per_million_tokens"][config["models"][m]["price"]] for m in models},
        "max_output_tokens": {t: v["max_output_tokens"] for t, v in config["tasks"].items()}, "budget_usd": config["budget_usd"],
        "questions_per_task": n, "questions": questions, "input_sha256": inputs,
        "requests": len(requests), "requests_sha256": R.sha256(out / "requests.jsonl"), "api_calls": 0})
    return out


# --------------------------------------------------------------------------- run

def _read_plan(run_dir: Path) -> tuple[dict, list[dict]]:
    body = json.loads((run_dir / "plan.json").read_text())
    if R.sha256(run_dir / "requests.jsonl") != body["requests_sha256"]:
        raise ValueError("requests.jsonl changed since planning")
    return body, R.read_jsonl(run_dir / "requests.jsonl")


def _done(run_dir: Path) -> dict:
    path = run_dir / "responses.jsonl"
    return {r["id"]: r for r in R.read_jsonl(path)} if path.exists() else {}


def worst_case_usd(content: str, max_tokens: int, price: dict) -> float:
    # A token is at least one character in these tokenizers; add room for chat formatting.
    return R.usd(len(content) + 64, max_tokens, price)


def run(root: Path, run_dir: Path, limit: int | None = None, workers: int = 4, budget_usd: float | None = None,
        models: list[str] | None = None, clients: dict | None = None) -> dict:
    body, requests = _read_plan(run_dir)
    cap = float(body["budget_usd"] if budget_usd is None else budget_usd)
    done = _done(run_dir)
    todo, seen = [], {}
    for r in requests:
        if models and r["model"] not in models:
            continue
        key = (r["model"], r["task"])
        seen[key] = seen.get(key, 0) + 1
        if limit is not None and seen[key] > limit:
            continue
        if r["id"] not in done:
            todo.append(r)
    providers = {body["models"][r["model"]]["provider"] for r in todo}
    missing = sorted(KEY_ENV[p] for p in providers if not os.environ.get(KEY_ENV[p]))
    if missing and clients is None:
        raise ValueError(f"Set these environment variables first: {', '.join(missing)}")
    if clients is None and todo:
        write_json(run_dir / f"run-env-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json", sdk_versions())
    clients = clients or {p: make_client(p) for p in providers}
    budget = Budget(cap, spent=sum(r["usd"] for r in done.values()))
    lock, stopped, errors = threading.Lock(), [], []
    (run_dir / "raw").mkdir(exist_ok=True)

    def one(r):
        spec, price = body["models"][r["model"]], body["prices"][r["model"]]
        worst = worst_case_usd(r["content"], r["max_tokens"], price)
        if not budget.reserve(worst):
            with lock:
                stopped.append(r["id"])
            return
        req = request_body(spec, r["content"], r["max_tokens"], r.get("seed"))
        started = time.monotonic()
        try:
            resp = call(spec["provider"], clients[spec["provider"]], req)
        except Exception as exc:  # SDKs already retried; record and move on
            budget.settle(worst, 0.0)
            with lock:
                errors.append(r["id"])
                with (run_dir / "errors.jsonl").open("a") as stream:
                    stream.write(json.dumps({"id": r["id"], "error_type": type(exc).__name__,
                                             "message": str(exc)[:500],
                                             "time_utc": datetime.now(timezone.utc).isoformat()}) + "\n")
            return
        wall = time.monotonic() - started
        n = normalize(spec["provider"], resp)
        cost = R.usd(n["input_tokens"], n["output_tokens"], price)
        budget.settle(worst, cost)
        raw = json.dumps({"request": req, "response": resp}, ensure_ascii=False, sort_keys=True)
        digest = sha256_text(raw)
        with lock:
            (run_dir / "raw" / f"{digest}.json").write_text(raw)
            with (run_dir / "responses.jsonl").open("a") as stream:
                stream.write(json.dumps({**{k: r[k] for k in ("id", "model", "task", "question_id", "candidate_id")},
                                         "provider": spec["provider"], "api_model": resp.get("model"), **n,
                                         "usd": cost, "wall_seconds": wall, "raw_sha256": digest,
                                         "time_utc": datetime.now(timezone.utc).isoformat()},
                                        ensure_ascii=False) + "\n")
            print(f"{r['id']}: {n['output_tokens']} output tokens, ${cost:.4f}, {wall:.1f}s; "
                  f"spent ${budget.spent:.4f} of ${cap:.2f}", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        list(executor.map(one, todo))
    final = _done(run_dir)
    result = {"attempted": len(todo), "answered": len(final), "planned": len(requests), "errors": len(errors),
              "skipped_for_budget": len(stopped), "spent_usd": round(sum(r["usd"] for r in final.values()), 6),
              "budget_usd": cap}
    if stopped:
        write_json(run_dir / f"budget-stop-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json",
                   {**result, "not_sent": stopped})
    return result


# --------------------------------------------------------------------------- label and summarize

def references(root: Path, spec: dict, task: str, everything: list) -> dict:
    """Private references: the Week 2 development file, or (held-out) the file named in the task
    spec, checked against its Week 1 data manifest."""
    from ..evaluation import week2_labels as W
    if "references" not in spec:
        return W.references(root, task, everything)
    pinned = json.loads((root / spec["references_manifest"]).read_text())["files"][spec["references"]]
    if R.sha256(root / spec["references"]) != pinned:
        raise ValueError(f"{spec['references']} differs from {spec['references_manifest']}")
    refs = {r["question_id"]: r for r in json.loads((root / spec["references"]).read_text())}
    if set(refs) != {q.question_id for q in everything}:
        raise ValueError("References must cover exactly the task questions")
    return refs


def _grade(root: Path, task: str, qids: list[str], candidates: list, out: Path, math_python: Path | None,
           config_path: str | Path = CONFIG) -> list[dict]:
    from ..evaluation import week2_labels as W
    spec = json.loads((root / config_path).read_text())["tasks"][task]
    grader = spec.get("grader", task)
    everything = load_questions(root / spec["questions"])
    refs = references(root, spec, task, everything)
    qs = [q for q in everything if q.question_id in set(qids)]
    pools = {q.question_id: [c for c in candidates if c.question_id == q.question_id] for q in qs}
    if grader == "gsm8k":
        rows, _ = W.gsm8k_labels(qs, pools, refs)
    elif grader == "math":
        if math_python is None:
            raise ValueError("MATH labels need the Math-Verify interpreter (--math-python, make math500-scoring-setup)")
        rows, _ = W.math_labels(root, math_python, qs, pools, refs, out)
    else:
        rows, _ = W.mbpp_labels(root, qs, pools, refs, out)
    return rows


def label(root: Path, run_dir: Path, math_python: Path | None = None, tasks: list[str] | None = None) -> dict:
    from ..schema import Candidate
    body, _ = _read_plan(run_dir)
    answers = _done(run_dir)
    pools_dir = run_dir / "pools"
    result = {}
    for m in body["models"]:
        for task, qids in body["questions"].items():
            if tasks and task not in tasks:
                continue
            wanted = set(qids)
            rows = sorted((r for r in answers.values() if r["model"] == m and r["question_id"] in wanted),
                          key=lambda r: r["candidate_id"])
            if not rows:
                continue
            out = pools_dir / m / task
            (out / "evaluation_private").mkdir(parents=True, exist_ok=True)
            candidates = [Candidate(question_id=r["question_id"], candidate_id=r["candidate_id"], seed=0, text=r["text"],
                                    completed=bool(r["completed"]), truncated=bool(r["truncated"])) for r in rows]
            write_json(out / "questions.json", [{"question_id": q, "dataset": task, "split": body.get("split", "dev")}
                                                for q in sorted({r["question_id"] for r in rows})])
            with (out / "candidates.jsonl").open("w") as s:
                for c in candidates:
                    s.write(json.dumps({"question_id": c.question_id, "candidate_id": c.candidate_id, "seed": 0,
                                        "text": c.text, "completed": c.completed, "truncated": c.truncated,
                                        "confidence": None}, ensure_ascii=False) + "\n")
            with (out / "costs.jsonl").open("w") as s:
                for r in rows:
                    s.write(json.dumps({"question_id": r["question_id"], "candidate_id": r["candidate_id"],
                                        "generation_gpu_seconds": None, "generation_wall_seconds": r["wall_seconds"],
                                        "provider": r["provider"], "model": r["api_model"],
                                        "usage": {"prompt_tokens": r["input_tokens"], "completion_tokens": r["output_tokens"]},
                                        "reasoning_tokens": r["reasoning_tokens"], "finish_reason": r["finish_reason"],
                                        "list_price_usd": r["usd"]}) + "\n")
            try:
                graded = _grade(root, task, sorted({r["question_id"] for r in rows}), candidates, out, math_python,
                                body["config"])
            except Exception as exc:  # e.g. Docker not running for MBPP: keep the other tasks
                result[f"{m}/{task}"] = {"error": f"{type(exc).__name__}: {exc}"}
                (out / "evaluation_private/labels.jsonl").unlink(missing_ok=True)
                continue
            with (out / "evaluation_private/labels.jsonl").open("w") as s:
                for g in graded:
                    s.write(json.dumps(g) + "\n")
            write_json(out / "manifest.json", {"version": VERSION, "format": "hosted_pool", "model": m, "task": task,
                                               "answers": len(rows), "planned": len(qids), "run": run_dir.name,
                                               "candidates_sha256": R.sha256(out / "candidates.jsonl"),
                                               "labels_sha256": R.sha256(out / "evaluation_private/labels.jsonl")})
            result[f"{m}/{task}"] = len(rows)
    summary = summarize(root, run_dir)
    write_json(run_dir / "summary.json", summary)
    (run_dir / "summary.md").write_text(summary_markdown(summary))
    return result


def _stats(rows: list[dict], labels: dict) -> dict:
    lat = [r["wall_seconds"] for r in rows]
    return {"answers": len(rows), "accuracy": mean(labels[r["candidate_id"]] for r in rows),
            "input_tokens": mean(r["input_tokens"] for r in rows), "output_tokens": mean(r["output_tokens"] for r in rows),
            "usd_per_question": mean(r["usd"] for r in rows), "latency_mean_s": mean(lat), "latency_median_s": median(lat),
            "latency_max_s": max(lat), "truncated": sum(bool(r["truncated"]) for r in rows)}


def summarize(root: Path, run_dir: Path, sources_path: str | Path = R.DEV_SOURCES) -> dict:
    """Probe models next to LLaDA, the Jev gate and the already-measured strong models, on the same questions."""
    body, _ = _read_plan(run_dir)
    answers = _done(run_dir)
    protocol, _ = R.load_config(root, body["protocol"])
    sources, _ = R.load_config(root, sources_path)
    full = {t: len(load_questions(root / s["questions"])) for t, s in json.loads((root / body["config"]).read_text())["tasks"].items()
            if t in body["questions"]}
    tasks = {}
    for task, qids in body["questions"].items():
        entry = {"questions": len(qids), "full_development_questions": full[task], "probe": {}, "reference": {}}
        for m in body["models"]:
            lab = run_dir / "pools" / m / task / "evaluation_private/labels.jsonl"
            rows = [answers[f"{m}/{q}/c00"] for q in qids if f"{m}/{q}/c00" in answers]
            if not rows or not lab.exists():
                continue
            labels = {r["candidate_id"]: bool(r["correct"]) for r in R.read_jsonl(lab)}
            s = _stats(rows, labels)
            s["projected_full_development_usd"] = s["usd_per_question"] * full[task]
            entry["probe"][m] = s
        spec = sources["tasks"].get(task)
        if spec:
            weak, _ = R.load_weak(root, spec["weak"], protocol)
            first = [weak[q][0] for q in qids if q in weak]
            if first:
                entry["reference"]["llada (weak, 1 answer)"] = {
                    "accuracy": mean(c.correct for c in first), "gpu_s_per_question": mean(c.gpu_s for c in first)}
                entry["jev_gate_usd_per_question"] = mean(c.jev_usd for c in first)
            for name, sspec in spec["strong"].items():
                try:
                    strong, _ = R.load_strong(root, sspec, protocol, root / spec["weak"]["jev"])
                except (OSError, KeyError, ValueError):
                    continue
                got = [strong[q] for q in qids if q in strong]
                if got:
                    entry["reference"][name] = {"accuracy": mean(a.correct for a in got),
                                                "usd_per_question": mean(a.usd for a in got),
                                                "latency_mean_s": mean(a.latency_s for a in got)}
        gate = entry.get("jev_gate_usd_per_question")
        for s in entry["probe"].values():
            s["jev_gate_share_of_strong"] = gate / s["usd_per_question"] if gate and s["usd_per_question"] > 0 else None
        tasks[task] = entry
    spent = sum(r["usd"] for r in answers.values())
    projected = {m: sum(t["probe"][m]["projected_full_development_usd"] for t in tasks.values() if m in t["probe"])
                 for m in body["models"]}
    return {"version": VERSION, "run": run_dir.name, "spent_usd": spent, "answers": len(answers),
            "planned": body["requests"], "tasks": tasks, "projected_full_development_usd": projected,
            "note": "Accuracy on a small subset has wide uncertainty (20 questions: one answer = 5 points). "
                    "Costs use list prices and provider-reported tokens; thinking tokens are billed as output."}


def summary_markdown(s: dict) -> str:
    pct = lambda x: "—" if x is None else f"{x:.1%}"
    lines = [f"# Strong-model probe ({s['run']})", "",
             f"Spent ${s['spent_usd']:.4f} for {s['answers']}/{s['planned']} answers. {s['note']}", ""]
    for task, t in s["tasks"].items():
        lines += [f"## {task} ({t['questions']} questions)", "",
                  "| Model | Accuracy | In tok | Out tok | $/question | Latency mean / median / max (s) | Truncated | Jev gate share | Projected $ full dev |",
                  "|---|---:|---:|---:|---:|---|---:|---:|---:|"]
        for m, p in t["probe"].items():
            lines.append(f"| {m} | {pct(p['accuracy'])} | {p['input_tokens']:.0f} | {p['output_tokens']:.0f} | "
                         f"{p['usd_per_question']:.5f} | {p['latency_mean_s']:.1f} / {p['latency_median_s']:.1f} / "
                         f"{p['latency_max_s']:.1f} | {p['truncated']} | {pct(p['jev_gate_share_of_strong'])} | "
                         f"{p['projected_full_development_usd']:.2f} |")
        if t["reference"]:
            lines += ["", "Same questions, already measured:", "", "| System | Accuracy | $/question | Latency or GPU s |",
                      "|---|---:|---:|---:|"]
            for name, r in t["reference"].items():
                usd = r.get("usd_per_question")
                lines.append(f"| {name} | {pct(r['accuracy'])} | {'—' if usd is None else f'{usd:.5f}'} | "
                             f"{r.get('latency_mean_s', r.get('gpu_s_per_question', 0)):.1f} |")
            if t.get("jev_gate_usd_per_question") is not None:
                lines.append(f"\nJev gate: ${t['jev_gate_usd_per_question']:.6f} per question.")
        lines.append("")
    lines += ["## Projected cost of the full development set (200 questions per task)", ""]
    lines += [f"- {m}: ${v:.2f}" for m, v in s["projected_full_development_usd"].items()]
    return "\n".join(lines) + "\n"

"""Jev-gated routing between a weak dLLM and a stronger model, replayed offline.

Each question is first answered by the weak generator (LLaDA). A routing score
for the delivered weak answer decides: keep it when score >= tau, otherwise
escalate to one strong-model answer. The main score is Jev's pointwise
`correct` probability; other scores are baselines. Everything here replays
saved generations, labels and Jev scores: no API request, no model load.

Costs stay in separate units and are never added across units:
  usd      token bill: Jev calls + strong-model API tokens (the weak model
           runs on our own GPU and is not billed per token)
  gpu_s    measured generation GPU seconds (weak always; strong if local)
  latency  serial seconds per question: weak GPU + gate + strong
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import random
from statistics import mean
import subprocess

from ..evaluation.week3_metrics import auroc
from ..selection import week3 as select_rule
from .selection import new_run, paired_summary, write_json

VERSION = "routing_v1"
PROTOCOL = "configs/routing/routing-protocol-v1.json"
DEV_SOURCES = "configs/routing/dev-sources-v1.json"
FREEZE_RECORD = "configs/routing/routing-freeze-v1.json"
FREEZE_SCOPE = "routing_operating_points"
CODE_FILES = ("src/jev_dllm/experiments/routing.py", "src/jev_dllm/experiments/routing_checkpoints.py",
              "scripts/routing.py")
SEED = 20261008
BOOTSTRAP = 2000
FOLDS = 2
# Held-out benchmark -> the development task whose thresholds it uses (as in the frozen selector).
HELDOUT_TO_DEV = {"gsm8k500": "gsm8k", "math500": "math", "humaneval": "mbpp"}
DEFAULT_SYSTEMS = ("jev@1", "jev@4", "jev@8", "confidence@1", "consistency@4", "consistency@8",
                   "qwen_judge@1", "prm@1", "oracle@1")
PRIMARY_SYSTEM = "jev@1"
OPERATING_POINTS = ("match", "budget")


# --------------------------------------------------------------------------- data


@dataclass(frozen=True)
class WeakCandidate:
    candidate_id: str
    correct: bool
    jev: float | None = None
    confidence: float | None = None
    gpu_s: float = 0.0
    jev_usd: float = 0.0
    jev_s: float = 0.0
    answer_key: str | None = None
    judges: dict = field(default_factory=dict)
    usd: float = 0.0               # the weak model's own token bill (hosted weak models only)
    wall_s: float | None = None    # API wall time per answer (hosted weak models only)


@dataclass(frozen=True)
class StrongAnswer:
    correct: bool
    usd: float
    gpu_s: float = 0.0
    latency_s: float = 0.0
    input_tokens: float = 0.0
    output_tokens: float = 0.0
    tokens_estimated: bool = False


@dataclass
class TaskData:
    task: str
    questions: list[str]
    weak: dict            # question_id -> list[WeakCandidate] in pool order
    strong: dict          # strong name -> {question_id: StrongAnswer}
    notes: dict = field(default_factory=dict)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        raise ValueError(f"Incomplete JSONL file: {path}")
    return [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]


def _labels_file(path: Path) -> Path:
    return path if path.is_file() else path / "evaluation_private" / "labels.jsonl"


def _question_of(candidate_id: str) -> str:
    return candidate_id.rsplit("/", 1)[0]


def usd(tokens_in: float, tokens_out: float, price: dict) -> float:
    return (tokens_in * price["input"] + tokens_out * price["output"]) / 1e6


def answer_key(label: dict) -> str | None:
    """Normalized final answer used for agreement voting; None when unparseable or not voteable."""
    if label.get("status") in {None, "unparseable", "no_match"} or "extracted" not in label:
        return None
    value = label["extracted"]
    if isinstance(value, list):
        value = value[-1] if value else None
    return None if value in (None, "") else str(value)


def tokens_per_char(jev_dir: Path) -> float:
    """Within-question least-squares slope of Jev input_tokens on candidate characters.

    Pointwise requests for the same question differ only in the candidate text, so the slope is
    the marginal token count per candidate character under Jev's tokenizer. Used only to estimate
    strong-model token counts when the strong generator recorded none.
    """
    requests = {r["call_index"]: r for r in read_jsonl(jev_dir.parent / "requests.jsonl")
                if r.get("kind") == "pointwise"}
    by_question = {}
    for r in read_jsonl(jev_dir / "results.jsonl"):
        if r.get("kind") != "pointwise":
            continue
        text = requests[r["call_index"]]["body"]["state"]["candidate"]["text"]
        by_question.setdefault(r["question_id"], []).append((len(text), r["usage"]["input_tokens"]))
    num = den = 0.0
    for points in by_question.values():
        mc, mt = mean(c for c, _ in points), mean(t for _, t in points)
        num += sum((c - mc) * (t - mt) for c, t in points)
        den += sum((c - mc) ** 2 for c, _ in points)
    if den <= 0:
        raise ValueError(f"Cannot calibrate tokens per character from {jev_dir}")
    return num / den


def jev_results(path: Path) -> dict:
    """candidate_id -> pointwise Jev result, from a Week 2 live directory (results.jsonl) or a
    Week 5 final plan (plan.json, requests.jsonl, attempts.jsonl, responses/)."""
    if (path / "results.jsonl").exists():
        return {r["candidate_id"]: r for r in read_jsonl(path / "results.jsonl")
                if r.get("kind", "pointwise") == "pointwise"}
    plan = json.loads((path / "plan.json").read_text())
    if plan.get("kind") != "final":
        raise ValueError(f"{path} is neither a Jev results directory nor a Week 5 final plan")
    responses = {}
    for name in os.listdir(path / "responses"):
        r = json.loads((path / "responses" / name).read_text())
        responses[r["request_sha256"]] = r["result"]
    accepted = {a["id"]: a["request_sha256"] for a in read_jsonl(path / "attempts.jsonl") if a["event"] == "accepted"}
    out = {}
    for req in read_jsonl(path / "requests.jsonl"):
        sha = accepted.get(req["id"])
        if sha is None or sha not in responses:
            raise ValueError(f"No accepted Jev response for {req['id']} in {path}")
        if responses[sha]["candidate_id"] != req["candidate_id"]:
            raise ValueError(f"Jev response does not match request {req['id']}")
        out[req["candidate_id"]] = responses[sha]
    return out


def load_weak(root: Path, spec: dict, protocol: dict) -> tuple[dict, dict]:
    """Weak candidates with labels and Jev scores. `format: hosted_pool` marks an API weak model
    (Week 5 hosted extension): its token bill counts in usd and its wall time in latency; otherwise
    the weak model is local (LLaDA) and costs GPU seconds only."""
    pool = root / spec["pool"]
    labels = {r["candidate_id"]: r for r in read_jsonl(_labels_file(root / spec["labels"]))}
    candidates = read_jsonl(pool / "candidates.jsonl")
    costs = {r["candidate_id"]: r for r in read_jsonl(pool / "costs.jsonl")}
    jev_price = protocol["usd_per_million_tokens"][protocol["jev_price"]]
    hosted = spec.get("format") == "hosted_pool"
    weak_price = protocol["usd_per_million_tokens"][spec["price"]] if hosted else None
    jev = jev_results(root / spec["jev"])
    judges = {}
    for name, path in spec.get("judges", {}).items():
        judges[name] = {r["candidate_id"]: r for r in read_jsonl(root / path / "results.jsonl")}
    weak = {}
    for c in candidates:
        cid = c["candidate_id"]
        if cid not in labels:
            raise ValueError(f"Weak candidate {cid} has no label")
        j = jev.get(cid)
        judge_scores = {}
        for name, rows in judges.items():
            if cid in rows:
                row = rows[cid]
                judge_scores[name] = (row.get("p_yes") if "p_yes" in row else row.get("score"),
                                      float(row.get("seconds") or 0.0))
        weak.setdefault(c["question_id"], []).append(WeakCandidate(
            candidate_id=cid, correct=bool(labels[cid]["correct"]),
            jev=None if j is None else float(j["correct_probability"]),
            confidence=None if c.get("confidence") is None else float(c["confidence"]),
            gpu_s=0.0 if hosted else float(costs[cid]["generation_gpu_seconds"]) if cid in costs else 0.0,
            usd=usd(costs[cid]["usage"]["prompt_tokens"], costs[cid]["usage"]["completion_tokens"], weak_price) if hosted else 0.0,
            wall_s=float(costs[cid]["generation_wall_seconds"]) if hosted else None,
            jev_usd=0.0 if j is None else usd(j["usage"]["input_tokens"], j["usage"].get("output_tokens", 0), jev_price),
            jev_s=0.0 if j is None else float(j.get("request_seconds") or 0.0),
            answer_key=answer_key(labels[cid]), judges=judge_scores))
    for qid in weak:
        weak[qid].sort(key=lambda w: w.candidate_id)
    notes = {"weak_candidates": len(candidates), "jev_scored": sum(1 for c in candidates if c["candidate_id"] in jev),
             "weak_format": spec.get("format", "local_pool")}
    if hosted:
        notes["weak_price"] = spec["price"]
    return weak, notes


def load_strong(root: Path, spec: dict, protocol: dict, calibration_jev: Path | None) -> tuple[dict, dict]:
    """First answer per question from a strong generator, with its token bill.

    Formats: `local_pool` (candidates/costs/labels from our own GPU run; tokens estimated unless
    recorded) and `normalized` (one JSONL row per question with recorded token usage).
    """
    price = protocol["usd_per_million_tokens"][spec["price"]]
    fmt = spec["format"]
    out, notes = {}, {"format": fmt, "price": spec["price"]}
    if fmt == "normalized":
        for r in read_jsonl(root / spec["answers"]):
            out[r["question_id"]] = StrongAnswer(
                correct=bool(r["correct"]), usd=usd(r["input_tokens"], r["output_tokens"], price),
                gpu_s=float(r.get("gpu_seconds") or 0.0), latency_s=float(r.get("latency_seconds") or 0.0),
                input_tokens=float(r["input_tokens"]), output_tokens=float(r["output_tokens"]))
        return out, notes
    if fmt == "hosted_pool":
        # Week 5 hosted extension: provider-reported token usage per answer; no local GPU.
        pool = root / spec["pool"]
        labels = {r["candidate_id"]: bool(r["correct"]) for r in read_jsonl(_labels_file(root / spec["labels"]))}
        costs = {r["candidate_id"]: r for r in read_jsonl(pool / "costs.jsonl")}
        first = {}
        for c in read_jsonl(pool / "candidates.jsonl"):
            qid = c["question_id"]
            if qid not in first or c["candidate_id"] < first[qid]["candidate_id"]:
                first[qid] = c
        recorded = {}
        for qid, c in first.items():
            cost = costs[c["candidate_id"]]
            tin, tout = cost["usage"]["prompt_tokens"], cost["usage"]["completion_tokens"]
            wall = float(cost.get("generation_wall_seconds") or 0.0)
            out[qid] = StrongAnswer(correct=labels[c["candidate_id"]], usd=usd(tin, tout, price), gpu_s=0.0,
                                    latency_s=wall, input_tokens=float(tin), output_tokens=float(tout))
            if cost.get("estimated_charge") is not None:
                recorded[cost.get("currency")] = recorded.get(cost.get("currency"), 0.0) + cost["estimated_charge"]
        notes.update({"model": next(iter(costs.values())).get("model"), "first_answer_tokens_recorded": True,
                      "provider_estimated_charge_first_answers": recorded})
        return out, notes
    if fmt != "local_pool":
        raise ValueError(f"Unknown strong-model format: {fmt}")
    pool = root / spec["pool"]
    labels = {r["candidate_id"]: bool(r["correct"]) for r in read_jsonl(_labels_file(root / spec["labels"]))}
    costs = {r["candidate_id"]: r for r in read_jsonl(pool / "costs.jsonl")}
    questions = {q["question_id"]: q["prompt"] for q in json.loads((root / spec["questions"]).read_text())}
    template = (root / spec["prompt"]).read_text()
    tpc = spec.get("tokens_per_char")
    if tpc is None:
        if calibration_jev is None:
            raise ValueError("Token estimation needs tokens_per_char or a weak Jev plan to calibrate")
        tpc = tokens_per_char(calibration_jev)
    notes["tokens_per_char_estimate"] = tpc
    notes["billing"] = spec.get("billing", "tokens")
    first = {}
    for c in read_jsonl(pool / "candidates.jsonl"):
        qid = c["question_id"]
        if qid not in first or c["candidate_id"] < first[qid]["candidate_id"]:
            first[qid] = c
    for qid, c in first.items():
        cid = c["candidate_id"]
        cost = costs.get(cid, {})
        recorded = cost.get("output_tokens")
        tin = cost.get("input_tokens") or (len(template) + len(questions[qid])) * tpc
        tout = recorded if recorded is not None else len(c["text"]) * tpc
        gpu = float(cost.get("generation_gpu_seconds") or 0.0)
        # A model we run ourselves (billing "gpu") has no token bill, like LLaDA: it costs GPU seconds only.
        bill = 0.0 if spec.get("billing") == "gpu" else usd(tin, tout, price)
        out[qid] = StrongAnswer(correct=labels[cid], usd=bill, gpu_s=gpu, latency_s=gpu,
                                input_tokens=float(tin), output_tokens=float(tout),
                                tokens_estimated=recorded is None)
    return out, notes


def load_task(root: Path, task: str, spec: dict, protocol: dict) -> TaskData:
    weak, notes = load_weak(root, spec["weak"], protocol)
    calibration = root / spec["weak"].get("calibration_jev", spec["weak"]["jev"])
    strong = {}
    for name, sspec in spec.get("strong", {}).items():
        strong[name], notes[f"strong:{name}"] = load_strong(root, sspec, protocol, calibration)
    questions = sorted(weak)
    for name, answers in strong.items():
        missing = set(questions) - set(answers)
        if missing:
            raise ValueError(f"{task}: strong model {name} lacks {len(missing)} questions, e.g. {sorted(missing)[0]}")
    return TaskData(task=task, questions=questions, weak=weak, strong=strong, notes=notes)


# --------------------------------------------------------------------------- weak systems


def parse_system(system: str) -> tuple[str, int]:
    name, _, k = system.partition("@")
    if not k.isdigit() or int(k) < 1:
        raise ValueError(f"System must look like name@k: {system}")
    return name, int(k)


def available(data: TaskData, system: str) -> bool:
    name, k = parse_system(system)
    pools = data.weak.values()
    if any(len(p) < k for p in pools):
        return False
    if name == "jev":
        return all(c.jev is not None for p in pools for c in p[:k])
    if name == "confidence":
        return all(p[0].confidence is not None for p in pools)
    if name == "consistency":
        return k > 1 and any(c.answer_key is not None for p in pools for c in p[:k])
    if name in {"oracle", "random"}:
        return True
    return all(name in p[0].judges for p in pools)


def weak_rows(data: TaskData, system: str) -> list[dict]:
    """Per question: the delivered weak answer, its routing score and the weak-side costs."""
    name, k = parse_system(system)
    rows = []
    for qid in data.questions:
        pool = data.weak[qid][:k]
        ids = [c.candidate_id for c in pool]
        by_id = {c.candidate_id: c for c in pool}
        gate_usd = gate_s = 0.0
        extra_gpu = 0.0
        if name == "jev":
            pick = select_rule.highest(ids, {c.candidate_id: c.jev for c in pool})
            score = by_id[pick].jev
            gate_usd = sum(c.jev_usd for c in pool)
            gate_s = max(c.jev_s for c in pool)  # independent requests can run concurrently
        elif name == "consistency":
            groups = select_rule.groups(ids, {c.candidate_id: c.answer_key for c in pool})
            if groups:
                best = max(groups, key=len)  # max keeps the first of equal-size groups
                pick, score = best[0], len(best) / k
            else:
                pick, score = ids[0], 0.0
        elif name == "confidence":
            pick, score = ids[0], pool[0].confidence
        elif name == "oracle":
            pick = ids[0]
            score = 1.0 if pool[0].correct else 0.0
        elif name == "random":
            pick, score = ids[0], 0.0
        else:  # local judge model on the first answer; its GPU time counts as weak-side GPU
            pick = ids[0]
            score, extra_gpu = pool[0].judges[name]
        hosted = any(c.wall_s is not None for c in pool)
        rows.append({"question_id": qid, "candidate_id": pick, "weak_ok": by_id[pick].correct,
                     "score": -math.inf if score is None else float(score),
                     "weak_gpu_s": sum(c.gpu_s for c in pool) + extra_gpu,
                     "weak_usd": sum(c.usd for c in pool),
                     # hosted answers are independent requests (concurrent); local LLaDA answers run one after another
                     "weak_s": (max(c.wall_s for c in pool) + extra_gpu) if hosted else sum(c.gpu_s for c in pool) + extra_gpu,
                     "gate_usd": gate_usd, "gate_s": gate_s})
    return rows


# --------------------------------------------------------------------------- routing arithmetic


def outcome(row: dict, strong: StrongAnswer, escalate: bool) -> dict:
    return {"question_id": row["question_id"], "escalated": escalate,
            "ok": strong.correct if escalate else row["weak_ok"],
            "usd": row.get("weak_usd", 0.0) + row["gate_usd"] + (strong.usd if escalate else 0.0),
            "strong_usd": strong.usd if escalate else 0.0,
            "gpu_s": row["weak_gpu_s"] + (strong.gpu_s if escalate else 0.0),
            "latency_s": row.get("weak_s", row["weak_gpu_s"]) + row["gate_s"] + (strong.latency_s if escalate else 0.0),
            "weak_s": row.get("weak_s", row["weak_gpu_s"]), "gate_s": row["gate_s"],
            "weak_usd": row.get("weak_usd", 0.0), "gate_usd": row["gate_usd"]}


def summarize(outcomes: list[dict]) -> dict:
    n = len(outcomes)
    if not n:
        raise ValueError("No questions to summarize")
    return {"questions": n, "accuracy": mean(o["ok"] for o in outcomes),
            "escalation_rate": mean(o["escalated"] for o in outcomes),
            "usd_per_question": sum(o["usd"] for o in outcomes) / n,
            "strong_usd_per_question": sum(o["strong_usd"] for o in outcomes) / n,
            "gpu_s_per_question": sum(o["gpu_s"] for o in outcomes) / n,
            "latency_s_per_question": sum(o["latency_s"] for o in outcomes) / n,
            "weak_s_per_question": sum(o.get("weak_s", 0.0) for o in outcomes) / n,
            "gate_s_per_question": sum(o.get("gate_s", 0.0) for o in outcomes) / n,
            "weak_usd_per_question": sum(o.get("weak_usd", 0.0) for o in outcomes) / n,
            "gate_usd_per_question": sum(o.get("gate_usd", 0.0) for o in outcomes) / n}


def route(rows: list[dict], strong: dict, tau: float) -> list[dict]:
    """Escalate exactly the questions whose score is below tau (deployable threshold rule)."""
    return [outcome(r, strong[r["question_id"]], r["score"] < tau) for r in rows]


def route_count(rows: list[dict], strong: dict, count: int) -> list[dict]:
    """Escalate the `count` lowest-scored questions, ties broken by question order (analysis only)."""
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["score"], i))
    chosen = set(order[:count])
    return [outcome(r, strong[r["question_id"]], i in chosen) for i, r in enumerate(rows)]


def thresholds(rows: list[dict]) -> list[float]:
    values = sorted({r["score"] for r in rows if math.isfinite(r["score"])})
    return [-math.inf, *values, math.inf]


def curve(rows: list[dict], strong: dict) -> list[dict]:
    points = []
    for tau in thresholds(rows):
        points.append({"tau": json_number(tau), **summarize(route(rows, strong, tau))})
    return points


def always_strong(rows: list[dict], strong: dict) -> dict:
    """Strong model on every question, without any gate cost."""
    outs = [{"question_id": r["question_id"], "escalated": True, "ok": strong[r["question_id"]].correct,
             "usd": strong[r["question_id"]].usd, "strong_usd": strong[r["question_id"]].usd,
             "gpu_s": strong[r["question_id"]].gpu_s, "latency_s": strong[r["question_id"]].latency_s}
            for r in rows]
    return summarize(outs)


def random_expectation(rows: list[dict], strong: dict, rate: float) -> dict:
    """Exact expectation of escalating a uniformly random `rate` share (no gate cost)."""
    weak = summarize([outcome({**r, "gate_usd": 0.0, "gate_s": 0.0}, strong[r["question_id"]], False) for r in rows])
    full = always_strong(rows, strong)
    return {"questions": len(rows), "escalation_rate": rate,
            "accuracy": (1 - rate) * weak["accuracy"] + rate * full["accuracy"],
            "usd_per_question": weak["usd_per_question"] + rate * full["usd_per_question"],
            "gpu_s_per_question": weak["gpu_s_per_question"] + rate * full["gpu_s_per_question"]}


def choose_tau(rows: list[dict], strong: dict, rule: str, protocol: dict) -> float:
    """Pick a threshold on the given questions only.

    match:  cheapest threshold whose accuracy is within the protocol tolerance of always-strong;
            if none, escalate everything.
    budget: the largest escalation not above the protocol budget rate.
    """
    target = always_strong(rows, strong)["accuracy"] - protocol["accuracy_loss_tolerance"]
    best, best_key = math.inf, None
    for tau in thresholds(rows):
        s = summarize(route(rows, strong, tau))
        if rule == "match":
            if s["accuracy"] + 1e-12 >= target:
                key = (s["usd_per_question"], s["escalation_rate"], tau)
                if best_key is None or key < best_key:
                    best, best_key = tau, key
        elif rule == "budget":
            if s["escalation_rate"] <= protocol["budget_escalation_rate"] + 1e-12:
                key = (-s["escalation_rate"], tau)
                if best_key is None or key < best_key:
                    best, best_key = tau, key
        else:
            raise ValueError(f"Unknown operating-point rule: {rule}")
    return best


def fold_of(question_id: str, folds: int = FOLDS) -> int:
    return int(hashlib.sha256(question_id.encode("utf-8")).hexdigest()[:8], 16) % folds


def crossfit(rows: list[dict], strong: dict, rule: str, protocol: dict) -> dict:
    """Choose tau on the other fold(s), apply it to each fold; every question is evaluated once."""
    outs, taus = {}, {}
    for f in range(FOLDS):
        train = [r for r in rows if fold_of(r["question_id"]) != f]
        test = [r for r in rows if fold_of(r["question_id"]) == f]
        if not train or not test:
            raise ValueError("Cross-fitting needs questions in every fold")
        tau = choose_tau(train, strong, rule, protocol)
        taus[str(f)] = tau_to_json(tau)
        for o in route(test, strong, tau):
            outs[o["question_id"]] = o
    ordered = [outs[r["question_id"]] for r in rows]
    return {"fold_taus": taus, "outcomes": ordered, **summarize(ordered)}


def bootstrap_mean(values: list[float], seed: int) -> dict:
    """Question-level percentile bootstrap of a mean of real-valued paired differences."""
    rng = random.Random(seed)
    estimates = sorted(mean(rng.choices(values, k=len(values))) for _ in range(BOOTSTRAP))
    lo, hi = int(0.025 * BOOTSTRAP) - 1, int(0.975 * BOOTSTRAP) - 1
    return {"mean_difference": mean(values), "bootstrap_95_percent_interval": [estimates[lo], estimates[hi]],
            "bootstrap_replicates": BOOTSTRAP, "bootstrap_seed": seed, "unit": "question"}


def compare_point(rows: list[dict], outcomes: list[dict], strong: dict, reference_rows: list[dict] | None) -> dict:
    """Paired comparisons for one routed result against always-strong, random and a reference router."""
    strong_ok = [strong[r["question_id"]].correct for r in rows]
    ok = [bool(o["ok"]) for o in outcomes]
    rate = mean(o["escalated"] for o in outcomes)
    weak_ok = [r["weak_ok"] for r in rows]
    random_diff = [o - ((1 - rate) * w + rate * s) for o, w, s in zip(ok, weak_ok, strong_ok)]
    result = {"vs_always_strong": paired_summary(ok, strong_ok, SEED),
              "vs_random_same_rate": bootstrap_mean(random_diff, SEED)}
    if reference_rows is not None:
        count = sum(o["escalated"] for o in outcomes)
        ref = route_count(reference_rows, strong, count)
        result["vs_reference_same_count"] = paired_summary(ok, [bool(o["ok"]) for o in ref], SEED)
    return result


def price_sensitivity(outcomes: list[dict], rows: list[dict], strong: dict, multiples: list[float]) -> dict:
    """Token-bill ratio to always-strong when every strong price is scaled by m."""
    n = len(outcomes)
    gate = sum(r["gate_usd"] + r.get("weak_usd", 0.0) for r in rows) / n  # everything not scaled with the strong price
    escalated = sum(o["strong_usd"] for o in outcomes) / n
    full = always_strong(rows, strong)["usd_per_question"]
    table = {str(m): (gate + m * escalated) / (m * full) if full > 0 else None for m in multiples}
    breakeven = gate / (full - escalated) if full > escalated else None
    return {"usd_ratio_by_strong_price_multiple": table,
            "breakeven_strong_price_multiple": breakeven,
            "gate_usd_per_question": gate, "escalated_strong_usd_per_question": escalated,
            "always_strong_usd_per_question": full}


def json_number(x: float):
    return None if not math.isfinite(x) else x


def tau_from_json(x) -> float:
    if x is None:
        raise ValueError("Use '-inf' or 'inf' strings for unbounded thresholds")
    if isinstance(x, str):
        return {"-inf": -math.inf, "inf": math.inf}[x]
    return float(x)


def tau_to_json(x: float):
    return "-inf" if x == -math.inf else "inf" if x == math.inf else x


# --------------------------------------------------------------------------- analysis


def analyze_task(data: TaskData, protocol: dict, systems=DEFAULT_SYSTEMS) -> tuple[dict, dict]:
    """All routers x strong models on one task; returns (metrics, private per-question outcomes)."""
    systems = [s for s in systems if available(data, s)]
    reference = weak_rows(data, "confidence@1") if "confidence@1" in systems else None
    metrics = {"task": data.task, "questions": len(data.questions), "systems": systems,
               "notes": data.notes, "strong": {}}
    private = {}
    for sname, strong in data.strong.items():
        block = {"always_strong": always_strong(weak_rows(data, systems[0]), strong),
                 "random_expectation": [random_expectation(weak_rows(data, "random@1"), strong, r / 10)
                                        for r in range(11)],
                 "systems": {}}
        for system in systems:
            rows = weak_rows(data, system)
            entry = {"auroc_weak_correct": auroc([r["score"] if math.isfinite(r["score"]) else -1e9 for r in rows],
                                                 [r["weak_ok"] for r in rows]),
                     "always_weak": summarize(route(rows, strong, -math.inf)),
                     "curve": curve(rows, strong), "operating_points": {}}
            for rule in OPERATING_POINTS:
                tau = choose_tau(rows, strong, rule, protocol)
                full = route(rows, strong, tau)
                cf = crossfit(rows, strong, rule, protocol)
                entry["operating_points"][rule] = {
                    "tau_full_development": tau_to_json(tau),
                    "in_sample": summarize(full),
                    "crossfit": {k: v for k, v in cf.items() if k != "outcomes"},
                    "crossfit_comparisons": compare_point(rows, cf["outcomes"], strong,
                                                          reference if system != "confidence@1" else None),
                    "crossfit_price_sensitivity": price_sensitivity(cf["outcomes"], rows, strong,
                                                                    protocol["price_multiples"])}
                private[f"{sname}|{system}|{rule}"] = cf["outcomes"]
            block["systems"][system] = entry
        metrics["strong"][sname] = block
    return metrics, private


def git_commit(root: Path) -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True, text=True,
                              capture_output=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def code_pins(root: Path) -> dict:
    return {name: sha256(root / name) for name in CODE_FILES if (root / name).exists()}


def input_pins(root: Path, sources: dict) -> dict:
    """SHA-256 of every input file the analysis reads (directories expanded to their record files)."""
    pins = {}

    def add(path: Path):
        if path.is_file():
            pins[str(path.relative_to(root)) if path.is_relative_to(root) else str(path)] = sha256(path)

    for spec in sources["tasks"].values():
        w = spec["weak"]
        for name in ("candidates.jsonl", "costs.jsonl"):
            add(root / w["pool"] / name)
        add(_labels_file(root / w["labels"]))
        add(root / w["jev"] / "results.jsonl")
        for path in w.get("judges", {}).values():
            add(root / path / "results.jsonl")
        for s in spec.get("strong", {}).values():
            if s["format"] == "normalized":
                add(root / s["answers"])
            else:
                for name in ("candidates.jsonl", "costs.jsonl"):
                    add(root / s["pool"] / name)
                add(_labels_file(root / s["labels"]))
                for key in ("questions", "prompt"):
                    if key in s:
                        add(root / s[key])
    return pins


def load_config(root: Path, path: str | Path) -> tuple[dict, Path]:
    p = Path(path)
    p = p if p.is_absolute() else root / p
    return json.loads(p.read_text()), p


def analyze(root: Path, sources_path: str | Path = DEV_SOURCES, protocol_path: str | Path = PROTOCOL,
            tasks: list[str] | None = None) -> Path:
    sources, sources_file = load_config(root, sources_path)
    protocol, protocol_file = load_config(root, protocol_path)
    if sources.get("split") != "development":
        raise ValueError("analyze chooses thresholds and must only read development sources")
    chosen = tasks or list(sources["tasks"])
    out = new_run(root / "artifacts/runs", "routing-analysis")
    metrics, private = {"version": VERSION, "split": "development", "tasks": {}}, {}
    for task in chosen:
        data = load_task(root, task, sources["tasks"][task], protocol)
        metrics["tasks"][task], private[task] = analyze_task(data, protocol, protocol.get("systems", DEFAULT_SYSTEMS))
    (out / "evaluation_private").mkdir()
    with (out / "evaluation_private" / "outcomes.jsonl").open("w") as f:
        for task, by_key in private.items():
            for key, outcomes in by_key.items():
                strong, system, rule = key.split("|")
                for o in outcomes:
                    f.write(json.dumps({"task": task, "strong": strong, "system": system, "rule": rule, **o}) + "\n")
    write_json(out / "metrics.json", metrics)
    (out / "summary.md").write_text(summary_markdown(metrics))
    write_curves_csv(out / "curves.csv", metrics)
    write_json(out / "manifest.json", {
        "status": "complete", "version": VERSION, "split": "development", "tasks": chosen,
        "sources": str(sources_file.relative_to(root)) if sources_file.is_relative_to(root) else str(sources_file),
        "sources_sha256": sha256(sources_file), "protocol": str(protocol_file.relative_to(root)) if protocol_file.is_relative_to(root) else str(protocol_file),
        "protocol_sha256": sha256(protocol_file), "code_sha256": code_pins(root), "inputs_sha256": input_pins(root, sources),
        "metrics_sha256": sha256(out / "metrics.json"), "project_commit": git_commit(root), "api_calls": 0})
    return out


def write_curves_csv(path: Path, metrics: dict) -> None:
    cols = ["task", "strong", "system", "tau", "escalation_rate", "accuracy", "usd_per_question",
            "gpu_s_per_question", "latency_s_per_question"]
    lines = [",".join(cols)]
    for task, t in metrics["tasks"].items():
        for sname, block in t["strong"].items():
            for system, entry in block["systems"].items():
                for p in entry["curve"]:
                    lines.append(",".join(str(x) for x in [task, sname, system, "" if p["tau"] is None else p["tau"],
                                                           p["escalation_rate"], p["accuracy"], p["usd_per_question"],
                                                           p["gpu_s_per_question"], p["latency_s_per_question"]]))
    path.write_text("\n".join(lines) + "\n")


def _pct(x):
    return "—" if x is None else f"{100 * x:.1f}%"


def money_and_time_table(always: dict, primary: dict | None) -> list[str]:
    """Absolute money and time per question: always-strong vs weak-only vs routed (primary system, cross-fitted)."""
    rows = [("Always strong", always)]
    if primary is not None:
        rows.append((f"{PRIMARY_SYSTEM} weak only (never escalate)", primary["always_weak"]))
        for rule, op in primary["operating_points"].items():
            rows.append((f"{PRIMARY_SYSTEM} routed ({rule})", op["crossfit"]))
    base_usd, base_lat = always["usd_per_question"], always.get("latency_s_per_question", 0.0)
    out = ["Money and time per question (token bill; weak GPU time and serial latency reported separately):", "",
           "| Pipeline | Escalated | Accuracy | $/question | $ per 1,000 questions | $ saved vs always-strong | GPU-s/question | Latency s/question | Latency vs always-strong |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in rows:
        usd, lat = r["usd_per_question"], r.get("latency_s_per_question", 0.0)
        saved = "—" if not base_usd else f"{100 * (1 - usd / base_usd):+.0f}%"
        out.append(f"| {name} | {_pct(r.get('escalation_rate'))} | {_pct(r['accuracy'])} | {usd:.6f} | {1000 * usd:.3f} | {saved} | "
                   f"{r['gpu_s_per_question']:.2f} | {lat:.2f} | {lat - base_lat:+.2f} s |")
    return out + [""]


def worth_it(always: dict, routed: dict) -> dict:
    """When does weak -> Jev -> strong beat always-strong, at this escalation rate?

    Time: routed = weak + Jev + e * strong, so routing is faster iff weak + Jev < (1 - e) * strong,
    i.e. the strong model must take at least (weak + Jev) / (1 - e) seconds per question.
    Money: fixed = weak + Jev bill per question; routing is cheaper iff fixed + m * escalated < m * always,
    i.e. strong prices at least m* = fixed / (always - escalated) times today's list price.
    """
    e = routed["escalation_rate"]
    weak_s, gate_s, strong_s = routed["weak_s_per_question"], routed["gate_s_per_question"], always["latency_s_per_question"]
    fixed = routed["weak_usd_per_question"] + routed["gate_usd_per_question"]
    full, esc = always["usd_per_question"], routed["strong_usd_per_question"]
    return {"escalation_rate": e, "accuracy_routed": routed["accuracy"], "accuracy_always_strong": always["accuracy"],
            "weak_s": weak_s, "jev_s": gate_s, "strong_s": strong_s,
            "time_saved_s_per_question": strong_s - routed["latency_s_per_question"],
            "strong_s_needed_for_time_win": (weak_s + gate_s) / (1 - e) if e < 1 else None,
            "max_escalation_for_time_win": 1 - (weak_s + gate_s) / strong_s if strong_s > 0 else None,
            "weak_plus_jev_usd": fixed, "strong_usd": full,
            "usd_saved_per_1000": 1000 * (full - routed["usd_per_question"]),
            "breakeven_strong_price_multiple": fixed / (full - esc) if full > esc else None,
            "strong_to_weak_cost_ratio": full / fixed if fixed > 0 else None}


def worth_it_lines(always: dict, primary: dict | None) -> list[str]:
    if primary is None:
        return []
    out = ["When is Jev routing worth it (jev@1, cross-fitted operating points)?", "",
           "| Point | Escalated | Acc routed / strong | Weak s | Jev s | Strong s | Time saved s/q | Strong must take ≥ s | $ saved per 1,000 | Strong price must be ≥ × today |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for rule, op in primary["operating_points"].items():
        w = worth_it(always, op["crossfit"])
        need = "—" if w["strong_s_needed_for_time_win"] is None else f"{w['strong_s_needed_for_time_win']:.1f}"
        be = w["breakeven_strong_price_multiple"]
        be = "never (escalated share costs as much as always-strong)" if be is None else f"{be:.2f}×"
        out.append(f"| {rule} | {_pct(w['escalation_rate'])} | {_pct(w['accuracy_routed'])} / {_pct(w['accuracy_always_strong'])} | "
                   f"{w['weak_s']:.2f} | {w['jev_s']:.2f} | {w['strong_s']:.2f} | {w['time_saved_s_per_question']:+.2f} | {need} | "
                   f"{w['usd_saved_per_1000']:+.3f} | {be} |")
    return out + ["", "Faster iff weak s + Jev s < (1 − escalated) × strong s. Cheaper iff strong list price ≥ the multiple shown "
                  "(below 1× means it is already cheaper today).", ""]


def summary_markdown(metrics: dict) -> str:
    lines = [f"# Routing analysis ({metrics['split']})", "",
             "Cross-fitted operating points (threshold chosen on the other fold). Costs are ratios to always-strong.", ""]
    for task, t in metrics["tasks"].items():
        for sname, block in t["strong"].items():
            a = block["always_strong"]
            lines += [f"## {task} → {sname}", "",
                      f"Always-strong: accuracy {_pct(a['accuracy'])}, ${a['usd_per_question']:.6f}/question, "
                      f"{a['gpu_s_per_question']:.2f} GPU-s/question.", ""]
            lines += money_and_time_table(a, block["systems"].get(PRIMARY_SYSTEM))
            lines += worth_it_lines(a, block["systems"].get(PRIMARY_SYSTEM))
            lines += ["| System | AUROC | Rule | Escalated | Accuracy | vs strong (pp, 95% CI) | vs random (pp, 95% CI) | Token $ ratio | GPU ratio | Break-even price × |",
                      "|---|---:|---|---:|---:|---|---|---:|---:|---:|"]
            for system, e in block["systems"].items():
                for rule, op in e["operating_points"].items():
                    cf, cmp = op["crossfit"], op["crossfit_comparisons"]
                    vs = cmp["vs_always_strong"]
                    vr = cmp["vs_random_same_rate"]
                    ps = op["crossfit_price_sensitivity"]
                    usd_ratio = cf["usd_per_question"] / a["usd_per_question"] if a["usd_per_question"] else None
                    gpu_ratio = cf["gpu_s_per_question"] / a["gpu_s_per_question"] if a["gpu_s_per_question"] else None
                    be = ps["breakeven_strong_price_multiple"]
                    auc = e["auroc_weak_correct"]
                    lines.append(
                        f"| {system} | {'—' if auc is None else f'{auc:.3f}'} | {rule} | {_pct(cf['escalation_rate'])} | {_pct(cf['accuracy'])} | "
                        f"{100*vs['accuracy_difference']:+.1f} [{100*vs['bootstrap_95_percent_interval'][0]:+.1f}, {100*vs['bootstrap_95_percent_interval'][1]:+.1f}] | "
                        f"{100*vr['mean_difference']:+.1f} [{100*vr['bootstrap_95_percent_interval'][0]:+.1f}, {100*vr['bootstrap_95_percent_interval'][1]:+.1f}] | "
                        f"{'—' if usd_ratio is None else f'{usd_ratio:.2f}'} | {'—' if gpu_ratio is None else f'{gpu_ratio:.2f}'} | "
                        f"{'—' if be is None else f'{be:.2f}'} |")
            lines.append("")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- freeze and held-out


def freeze(root: Path, analysis_dir: Path, record: str | Path = FREEZE_RECORD,
           systems: tuple[str, ...] = (PRIMARY_SYSTEM,)) -> Path:
    """Write the versioned threshold record from a development analysis; never overwrite one."""
    target = Path(record)
    target = target if target.is_absolute() else root / target
    if target.exists():
        raise ValueError(f"{target} exists; write a new versioned record instead of overwriting")
    manifest = json.loads((analysis_dir / "manifest.json").read_text())
    if manifest.get("status") != "complete" or manifest.get("split") != "development":
        raise ValueError("Freeze needs a complete development analysis")
    metrics_path = analysis_dir / "metrics.json"
    if sha256(metrics_path) != manifest["metrics_sha256"]:
        raise ValueError("Analysis metrics differ from their manifest")
    metrics = json.loads(metrics_path.read_text())
    taus = {}
    for task, t in metrics["tasks"].items():
        for sname, block in t["strong"].items():
            for system in systems:
                if system not in block["systems"]:
                    continue
                ops = block["systems"][system]["operating_points"]
                taus.setdefault(task, {}).setdefault(sname, {})[system] = {
                    rule: ops[rule]["tau_full_development"] for rule in OPERATING_POINTS}
    protocol_file = root / manifest["protocol"]
    body = {"schema_version": 1, "scope": FREEZE_SCOPE, "version": VERSION,
            "held_out_used_for_choice": False, "thresholds": taus,
            "rule": "escalate to the strong model when score < tau; tau chosen on all development questions",
            "evidence": {"analysis_run": analysis_dir.name, "metrics_sha256": manifest["metrics_sha256"],
                         "inputs_sha256": manifest["inputs_sha256"]},
            "protocol": manifest["protocol"], "protocol_sha256": sha256(protocol_file),
            "code_sha256": code_pins(root), "heldout_to_development": HELDOUT_TO_DEV}
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json(target, body)
    return target


def check_freeze(root: Path, record: str | Path = FREEZE_RECORD) -> dict:
    body, _ = load_config(root, record)
    if body.get("scope") != FREEZE_SCOPE or body.get("held_out_used_for_choice") is not False:
        raise ValueError("Routing freeze record has an unexpected scope")
    if sha256(root / body["protocol"]) != body["protocol_sha256"]:
        raise ValueError("Routing protocol changed since the freeze; write a new versioned record")
    for name, expected in body["code_sha256"].items():
        if sha256(root / name) != expected:
            raise ValueError(f"Routing code changed since the freeze: {name}; write a new versioned record")
    return body


def apply(root: Path, sources_path: str | Path, record: str | Path = FREEZE_RECORD) -> Path:
    """Evaluate frozen thresholds on another split (normally held-out); no threshold is re-chosen."""
    body = check_freeze(root, record)
    sources, sources_file = load_config(root, sources_path)
    protocol, _ = load_config(root, body["protocol"])
    out = new_run(root / "artifacts/runs", "routing-apply")
    metrics = {"version": VERSION, "split": sources.get("split"), "freeze_record": str(record), "tasks": {}}
    private = []
    for task, spec in sources["tasks"].items():
        dev_task = spec.get("development_task", HELDOUT_TO_DEV.get(task, task))
        data = load_task(root, task, spec, protocol)
        reference = weak_rows(data, "confidence@1") if available(data, "confidence@1") else None
        tmetrics = {"development_task": dev_task, "questions": len(data.questions), "strong": {}}
        for sname, strong in data.strong.items():
            frozen = body["thresholds"].get(dev_task, {}).get(sname)
            if frozen is None:
                continue
            block = {}
            for system, by_rule in frozen.items():
                rows = weak_rows(data, system)
                entry = {"always_strong": always_strong(rows, strong),
                         "always_weak": summarize(route(rows, strong, -math.inf)),
                         "auroc_weak_correct": auroc([r["score"] if math.isfinite(r["score"]) else -1e9 for r in rows],
                                                     [r["weak_ok"] for r in rows]),
                         "operating_points": {}}
                for rule, tau_json in by_rule.items():
                    tau = tau_from_json(tau_json)
                    outs = route(rows, strong, tau)
                    entry["operating_points"][rule] = {
                        "tau": tau_json, **summarize(outs),
                        "comparisons": compare_point(rows, outs, strong, reference),
                        "price_sensitivity": price_sensitivity(outs, rows, strong, protocol["price_multiples"])}
                    private += [{"task": task, "strong": sname, "system": system, "rule": rule, **o} for o in outs]
                block[system] = entry
            tmetrics["strong"][sname] = block
        metrics["tasks"][task] = tmetrics
    (out / "evaluation_private").mkdir()
    with (out / "evaluation_private" / "outcomes.jsonl").open("w") as f:
        for row in private:
            f.write(json.dumps(row) + "\n")
    write_json(out / "metrics.json", metrics)
    write_json(out / "manifest.json", {
        "status": "complete", "version": VERSION, "split": sources.get("split"),
        "freeze_record_sha256": sha256(root / record if not Path(record).is_absolute() else Path(record)),
        "sources_sha256": sha256(sources_file), "inputs_sha256": input_pins(root, sources),
        "metrics_sha256": sha256(out / "metrics.json"), "project_commit": git_commit(root), "api_calls": 0})
    return out


# --------------------------------------------------------------------------- R3: early exit


@dataclass(frozen=True)
class Checkpoint:
    """One early look at the weak trajectory that will otherwise run to completion."""
    block: int
    predicted_ok: bool | None  # the provisional answer is already correct; None = ungraded (exit counts as wrong)
    jev_now: float | None     # Jev P(current provisional answer is correct)
    gpu_s_spent: float        # weak GPU seconds spent up to and including this checkpoint
    jev_usd: float = 0.0
    jev_s: float = 0.0


def load_checkpoints(root: Path, path: str | Path, protocol: dict) -> dict:
    """Normalized JSONL: question_id, block, predicted_correct, jev_now, gpu_s_spent, jev_input_tokens."""
    price = protocol["usd_per_million_tokens"][protocol["jev_price"]]
    out = {}
    for r in read_jsonl(Path(path) if Path(path).is_absolute() else root / path):
        out.setdefault(r["question_id"], {})[int(r["block"])] = Checkpoint(
            block=int(r["block"]),
            predicted_ok=None if r["predicted_correct"] is None else bool(r["predicted_correct"]),
            jev_now=None if r.get("jev_now") is None else float(r["jev_now"]),
            gpu_s_spent=float(r["gpu_s_spent"]),
            jev_usd=usd(r.get("jev_input_tokens", 0), r.get("jev_output_tokens", 0), price),
            jev_s=float(r.get("jev_seconds") or 0.0))
    return out


def early_exit(rows: list[dict], strong: dict, checkpoints: dict, block: int,
               tau_exit: float, tau_early: float, tau_final: float) -> list[dict]:
    """The proposed pipeline: checkpoint -> (return | escalate early | continue) -> final gate.

    At `block`, Jev scores the provisional answer: p >= tau_exit returns it and stops the weak
    trajectory; p < tau_early stops the trajectory and escalates at once; otherwise the trajectory
    finishes and the ordinary final gate (score < tau_final -> escalate) applies. `rows` must be
    the jev@1 weak rows (first trajectory) so the continued answer is the one checkpointed.
    """
    if tau_early > tau_exit:
        raise ValueError("tau_early must not exceed tau_exit")
    outs = []
    for r in rows:
        qid = r["question_id"]
        s = strong[qid]
        cp = checkpoints[qid][block]
        p = -math.inf if cp.jev_now is None else cp.jev_now
        stage_usd, stage_s = cp.jev_usd, cp.jev_s
        if p >= tau_exit:
            outs.append({"question_id": qid, "escalated": False, "stage": "exit", "ok": bool(cp.predicted_ok),
                         "ungraded_exit": cp.predicted_ok is None,
                         "usd": stage_usd, "strong_usd": 0.0, "gpu_s": cp.gpu_s_spent,
                         "latency_s": cp.gpu_s_spent + stage_s})
        elif p < tau_early:
            outs.append({"question_id": qid, "escalated": True, "stage": "early_escalate", "ok": s.correct,
                         "usd": stage_usd + s.usd, "strong_usd": s.usd, "gpu_s": cp.gpu_s_spent + s.gpu_s,
                         "latency_s": cp.gpu_s_spent + stage_s + s.latency_s})
        else:
            o = outcome(r, s, r["score"] < tau_final)
            o.update({"stage": "final", "usd": o["usd"] + stage_usd, "latency_s": o["latency_s"] + stage_s})
            outs.append(o)
    return outs


def early_exit_sweep(rows: list[dict], strong: dict, checkpoints: dict, block: int, tau_final: float,
                     grid: list[float]) -> list[dict]:
    """All (tau_early <= tau_exit) pairs on a grid, plus stage shares; the caller picks the Pareto set."""
    points = []
    for tau_exit in [*grid, math.inf]:
        for tau_early in [-math.inf, *[g for g in grid if g <= tau_exit]]:
            outs = early_exit(rows, strong, checkpoints, block, tau_exit, tau_early, tau_final)
            s = summarize(outs)
            s.update({"tau_exit": tau_to_json(tau_exit), "tau_early": tau_to_json(tau_early),
                      "exit_share": mean(o["stage"] == "exit" for o in outs),
                      "early_escalate_share": mean(o["stage"] == "early_escalate" for o in outs)})
            points.append(s)
    return points


def pareto(points: list[dict], cost: str = "usd_per_question") -> list[dict]:
    """Points not dominated in (higher accuracy, lower cost)."""
    keep = []
    for p in sorted(points, key=lambda x: (x[cost], -x["accuracy"])):
        if not keep or p["accuracy"] > keep[-1]["accuracy"] + 1e-12:
            keep.append(p)
    return keep


R3_GRID = tuple(round(0.1 * i, 1) for i in range(1, 10))
R3_OBJECTIVES = {"match_usd": ("usd_per_question", "gpu_s_per_question"),
                 "match_gpu": ("gpu_s_per_question", "usd_per_question")}


def r1_choose(rows: list[dict], strong: dict, objective: str, protocol: dict) -> float:
    """R1 threshold under an R3 objective: cheapest (in that unit) tau within the accuracy tolerance."""
    first, second = R3_OBJECTIVES[objective]
    target = always_strong(rows, strong)["accuracy"] - protocol["accuracy_loss_tolerance"]
    best, key = math.inf, None
    for tau in thresholds(rows):
        s = summarize(route(rows, strong, tau))
        if s["accuracy"] + 1e-12 >= target and (key is None or (s[first], s[second], tau) < key):
            best, key = tau, (s[first], s[second], tau)
    return best


def policies(blocks, grid=R3_GRID):
    """(block, tau_exit, tau_early, tau_final) with tau_early <= tau_exit; inf/-inf switch a stage off."""
    for block in blocks:
        for tau_exit in [*grid, math.inf]:
            for tau_early in [-math.inf, *[g for g in grid if g <= tau_exit]]:
                for tau_final in [-math.inf, *grid, math.inf]:
                    yield block, tau_exit, tau_early, tau_final


def r3_choose(rows, strong, checkpoints, blocks, objective, protocol, grid=R3_GRID):
    first, second = R3_OBJECTIVES[objective]
    target = always_strong(rows, strong)["accuracy"] - protocol["accuracy_loss_tolerance"]
    best, key = None, None
    for policy in policies(blocks, grid):
        s = summarize(early_exit(rows, strong, checkpoints, *policy))
        if s["accuracy"] + 1e-12 >= target:
            k = (s[first], s[second])
            if key is None or k < key:
                best, key = policy, k
    if best is None:  # nothing qualifies: escalate everything at the first checkpoint
        best = (min(blocks), math.inf, math.inf, math.inf)
    return best


def policy_json(policy) -> dict:
    block, tau_exit, tau_early, tau_final = policy
    return {"block": block, "tau_exit": tau_to_json(tau_exit), "tau_early": tau_to_json(tau_early),
            "tau_final": tau_to_json(tau_final)}


def stage_summary(outs: list[dict]) -> dict:
    s = summarize(outs)
    s["exit_share"] = mean(o.get("stage") == "exit" for o in outs)
    s["early_escalate_share"] = mean(o.get("stage") == "early_escalate" for o in outs)
    s["ungraded_exits"] = sum(bool(o.get("ungraded_exit")) for o in outs)
    return s


def early_exit_task(data: TaskData, checkpoints: dict, protocol: dict) -> tuple[dict, dict]:
    rows = weak_rows(data, PRIMARY_SYSTEM)
    missing = [r["question_id"] for r in rows if r["question_id"] not in checkpoints]
    if missing:
        raise ValueError(f"{data.task}: {len(missing)} questions lack checkpoints, e.g. {missing[0]}")
    delivered = {r["question_id"]: r["candidate_id"] for r in rows}
    blocks = sorted(set.intersection(*[set(checkpoints[q]) for q in delivered]))
    per_block = {}
    for b in blocks:
        cps = [checkpoints[q][b] for q in data.questions]
        graded = [c for c in cps if c.predicted_ok is not None]
        per_block[str(b)] = {
            "draft_accuracy_graded": mean(bool(c.predicted_ok) for c in graded) if graded else None,
            "graded_drafts": len(graded),
            "auroc_jev_now_vs_final_correct": auroc([-1e9 if c.jev_now is None else c.jev_now for c in cps],
                                                    [r["weak_ok"] for r in rows]),
            "mean_gpu_s_spent": mean(c.gpu_s_spent for c in cps),
            "mean_final_gpu_s": mean(r["weak_gpu_s"] for r in rows)}
    metrics = {"task": data.task, "questions": len(rows), "blocks": blocks, "checkpoints": per_block, "strong": {}}
    private = {}
    for sname, strong in data.strong.items():
        block = {"always_strong": always_strong(rows, strong), "objectives": {}, "pareto_in_sample": {}}
        for objective in R3_OBJECTIVES:
            r1_outs, r3_outs, chosen = {}, {}, {}
            for f in range(FOLDS):
                train = [r for r in rows if fold_of(r["question_id"]) != f]
                test = [r for r in rows if fold_of(r["question_id"]) == f]
                tau = r1_choose(train, strong, objective, protocol)
                pol = r3_choose(train, strong, checkpoints, blocks, objective, protocol)
                chosen[str(f)] = {"r1_tau": tau_to_json(tau), "r3_policy": policy_json(pol)}
                r1_outs.update({o["question_id"]: o for o in route(test, strong, tau)})
                r3_outs.update({o["question_id"]: o for o in early_exit(test, strong, checkpoints, *pol)})
            r1 = [r1_outs[q] for q in data.questions]
            r3 = [r3_outs[q] for q in data.questions]
            full_pol = r3_choose(rows, strong, checkpoints, blocks, objective, protocol)
            block["objectives"][objective] = {
                "crossfit_choices": chosen,
                "full_development_r3_policy": policy_json(full_pol),
                "full_development_r1_tau": tau_to_json(r1_choose(rows, strong, objective, protocol)),
                "r1_crossfit": stage_summary(r1), "r3_crossfit": stage_summary(r3),
                "r3_vs_r1_accuracy": paired_summary([o["ok"] for o in r3], [o["ok"] for o in r1], SEED),
                "r3_minus_r1_usd": bootstrap_mean([a["usd"] - b["usd"] for a, b in zip(r3, r1)], SEED),
                "r3_minus_r1_gpu_s": bootstrap_mean([a["gpu_s"] - b["gpu_s"] for a, b in zip(r3, r1)], SEED),
                "r3_vs_always_strong": paired_summary([o["ok"] for o in r3],
                                                      [strong[q].correct for q in data.questions], SEED)}
            private[f"{sname}|{objective}|r3"] = r3
            private[f"{sname}|{objective}|r1"] = r1
        points = []
        for pol in policies(blocks):
            s = stage_summary(early_exit(rows, strong, checkpoints, *pol))
            points.append({**policy_json(pol), **s})
        block["pareto_in_sample"] = {"usd": pareto(points, "usd_per_question"),
                                     "gpu": pareto(points, "gpu_s_per_question")}
        metrics["strong"][sname] = block
    return metrics, private


def early_exit_analyze(root: Path, checkpoint_runs: dict, sources_path: str | Path = DEV_SOURCES,
                       protocol_path: str | Path = PROTOCOL) -> Path:
    """R3 on development data: checkpoint -> exit | early escalate | continue -> final gate."""
    sources, sources_file = load_config(root, sources_path)
    protocol, protocol_file = load_config(root, protocol_path)
    if sources.get("split") != "development":
        raise ValueError("early-exit chooses policies and must only read development sources")
    out = new_run(root / "artifacts/runs", "routing-early-exit")
    metrics, private, pins = {"version": VERSION, "split": "development", "tasks": {}}, {}, {}
    for task, run in checkpoint_runs.items():
        run = run if run.is_absolute() else root / run
        manifest = json.loads((run / "manifest.json").read_text())
        path = run / "evaluation_private" / "checkpoints.jsonl"
        if manifest.get("status") != "complete" or sha256(path) != manifest["checkpoints_sha256"] or manifest["task"] != task:
            raise ValueError(f"{run} is not a complete checkpoint run for {task}")
        pins[str(path.relative_to(root)) if path.is_relative_to(root) else str(path)] = sha256(path)
        data = load_task(root, task, sources["tasks"][task], protocol)
        metrics["tasks"][task], private[task] = early_exit_task(data, load_checkpoints(root, path, protocol), protocol)
        metrics["tasks"][task]["checkpoint_run"] = run.name
        metrics["tasks"][task]["presentation"] = manifest["presentation"]
    (out / "evaluation_private").mkdir()
    with (out / "evaluation_private" / "outcomes.jsonl").open("w") as f:
        for task, by_key in private.items():
            for key, outs in by_key.items():
                sname, objective, system = key.split("|")
                for o in outs:
                    f.write(json.dumps({"task": task, "strong": sname, "objective": objective, "system": system, **o}) + "\n")
    write_json(out / "metrics.json", metrics)
    (out / "summary.md").write_text(early_exit_markdown(metrics))
    write_json(out / "manifest.json", {
        "status": "complete", "version": VERSION, "split": "development",
        "sources_sha256": sha256(sources_file), "protocol_sha256": sha256(protocol_file),
        "code_sha256": code_pins(root), "inputs_sha256": {**input_pins(root, sources), **pins},
        "metrics_sha256": sha256(out / "metrics.json"), "project_commit": git_commit(root), "api_calls": 0})
    return out


def early_exit_markdown(metrics: dict) -> str:
    lines = ["# Early exit (R3) vs plain routing (R1), development", "",
             "Each objective picks, on the other fold, the cheapest policy in that unit whose accuracy is within the "
             "protocol tolerance of always-strong. Differences are R3 − R1 per question with 95% bootstrap intervals.", ""]
    for task, t in metrics["tasks"].items():
        lines += [f"## {task} (checkpoint score: Jev eventual_correct, {t['presentation']})", "",
                  "| Block | Draft accuracy (graded) | AUROC vs final correct | GPU-s spent / final |", "|---|---:|---:|---:|"]
        for b, c in t["checkpoints"].items():
            acc = "—" if c["draft_accuracy_graded"] is None else f"{100*c['draft_accuracy_graded']:.1f}% ({c['graded_drafts']})"
            lines.append(f"| {b} | {acc} | {c['auroc_jev_now_vs_final_correct']:.3f} | "
                         f"{c['mean_gpu_s_spent']:.2f} / {c['mean_final_gpu_s']:.2f} |")
        lines.append("")
        for sname, block in t["strong"].items():
            a = block["always_strong"]
            lines += [f"### → {sname} (always-strong {_pct(a['accuracy'])})", "",
                      "| Objective | System | Accuracy | Escalated | Exit | Early esc. | $/q | GPU-s/q | R3−R1 acc (pp) | R3−R1 $/q | R3−R1 GPU-s/q |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---|---|---|"]
            for objective, o in block["objectives"].items():
                for name in ("r1_crossfit", "r3_crossfit"):
                    s = o[name]
                    extra = ["", "", ""]
                    if name == "r3_crossfit":
                        acc, u, g = o["r3_vs_r1_accuracy"], o["r3_minus_r1_usd"], o["r3_minus_r1_gpu_s"]
                        extra = [f"{100*acc['accuracy_difference']:+.1f} [{100*acc['bootstrap_95_percent_interval'][0]:+.1f}, {100*acc['bootstrap_95_percent_interval'][1]:+.1f}]",
                                 f"{u['mean_difference']:+.6f} [{u['bootstrap_95_percent_interval'][0]:+.6f}, {u['bootstrap_95_percent_interval'][1]:+.6f}]",
                                 f"{g['mean_difference']:+.2f} [{g['bootstrap_95_percent_interval'][0]:+.2f}, {g['bootstrap_95_percent_interval'][1]:+.2f}]"]
                    lines.append(f"| {objective} | {name[:2].upper()} | {_pct(s['accuracy'])} | {_pct(s['escalation_rate'])} | "
                                 f"{_pct(s.get('exit_share', 0))} | {_pct(s.get('early_escalate_share', 0))} | "
                                 f"{s['usd_per_question']:.6f} | {s['gpu_s_per_question']:.2f} | " + " | ".join(extra) + " |")
                p = o["full_development_r3_policy"]
                lines.append(f"| {objective} | R3 policy (all dev) | block {p['block']}, exit ≥ {p['tau_exit']}, "
                             f"early < {p['tau_early']}, final < {p['tau_final']} | | | | | | | | |")
            lines.append("")
    return "\n".join(lines) + "\n"

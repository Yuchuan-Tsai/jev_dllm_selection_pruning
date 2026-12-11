"""Stronger pruning strategies on the Week 5 LLaDA records (offline; no API calls, no GPU).

Every Week 5 trajectory ran to completion with checkpoints recorded, and Jev scored the drafts of
the first 8 candidates at every checkpoint in both presentations. A pruning policy is therefore
replayed exactly: a trajectory stopped at checkpoint b is charged the work it had used by b (plus
the one prediction forward if Jev read its fully predicted draft); a kept trajectory is charged its
full recorded cost (the prediction forward is reused by the continuation). The final answer is the
frozen Week 5 selector: highest final Jev p(correct) among completed survivors, ties to the earliest
candidate.

    python3 scripts/pruning_strategies.py cache      # build per-task caches from the Week 5 records
    python3 scripts/pruning_strategies.py reproduce  # must match the Week 5 published grid first
    python3 scripts/pruning_strategies.py analyze    # matched-budget comparison of strategies A-D
"""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jev_dllm.experiments import routing as R  # noqa: E402
from jev_dllm.experiments.routing_checkpoints import jev_scores  # noqa: E402
from jev_dllm.experiments.selection import new_run, write_json  # noqa: E402
from jev_dllm.evaluation.answers import numeric_answer  # noqa: E402

W5 = "artifacts/downloads/hf-jd497-extracted/week05-llada/records/week05/artifacts"
SOURCES = {
    "gsm8k": {"pool": f"{W5}/downloads/lab/w5pool-gsm8k-20261113T071835Z-a65a60d0",
              "partial": f"{W5}/runs/w5plan-partial-20261114T011225Z-536a6b60",
              "final": f"{W5}/runs/w5plan-final-20261114T011226Z-d938510b",
              "labels": f"{W5}/runs/w5labels-gsm8k-20261114T011126Z-5ae196dd"},
    "math": {"pool": f"{W5}/downloads/lab/w5pool-math-20261113T191809Z-f8d2c07e",
             "partial": f"{W5}/runs/w5plan-partial-20261114T011229Z-38956d7b",
             "final": f"{W5}/runs/w5plan-final-20261114T011232Z-4bf583ca",
             "labels": f"{W5}/runs/w5labels-math-20261114T011128Z-304d6b67"},
    "mbpp": {"pool": f"{W5}/downloads/lab/w5pool-mbpp-20261113T201456Z-f39b4cd8",
             "partial": f"{W5}/runs/w5plan-partial-20261114T011235Z-b18690a4",
             "final": f"{W5}/runs/w5plan-final-20261114T011237Z-f83f9ea0",
             "labels": f"{W5}/runs/w5labels-mbpp-20261114T011701Z-910bc800"},
}
CACHE = ROOT / "artifacts/cache/pruning-strategies"
M = 8
SEED = 20261008
RANDOM_SEEDS = 20


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cache(task: str) -> Path:
    s = {k: ROOT / v for k, v in SOURCES[task].items()}
    _, fp = jev_scores(s["partial"], "fully_predicted")
    _, raw = jev_scores(s["partial"], "raw_masks")
    final = R.jev_results(s["final"])
    labels = {r["candidate_id"]: bool(r["correct"]) for r in R.read_jsonl(s["labels"] / "evaluation_private" / "labels.jsonl")}
    costs = {r["candidate_id"]: r for r in R.read_jsonl(s["pool"] / "costs.jsonl")}
    questions = {}
    with (s["pool"] / "trajectories.jsonl").open() as f:
        for line in f:
            tr = json.loads(line)
            cid = tr["candidate_id"]
            idx = int(cid.rsplit("/c", 1)[1])
            c = costs[cid]
            row = {"candidate_id": cid, "index": idx, "correct": labels[cid],
                   "final_jev": float(final[cid]["correct_probability"]),
                   "nfe": int(c["trajectory_nfe"]), "gpu": float(c["generation_gpu_seconds"]),
                   "answer_tokens": int(tr["answer_tokens"]),
                   "commit_probability": tr["commit_probability"], "commit_forward": tr["commit_forward"],
                   "checkpoints": {}}
            for cp in tr["checkpoints"]:
                b = int(cp["completed_blocks"])
                d = {"raw_nfe": int(cp["raw_observed_nfe"]), "pred_nfe": int(cp["predicted_observed_nfe"]),
                     "raw_gpu": float(cp["raw_gpu_seconds"]), "pred_gpu": float(cp["predicted_gpu_seconds"]),
                     "total_blocks": int(cp["total_blocks"]), "predicted_text": cp["predicted_text"]}
                if idx < M:
                    d["jev_fp"] = float(fp[(cid, b)]["eventual_correct_probability"])
                    d["jev_raw"] = float(raw[(cid, b)]["eventual_correct_probability"])
                row["checkpoints"][str(b)] = d
            questions.setdefault(tr["question_id"], []).append(row)
    for rows in questions.values():
        rows.sort(key=lambda r: r["index"])
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / f"{task}.json"
    out.write_text(json.dumps({"task": task, "questions": questions,
                               "inputs": {str(p.relative_to(ROOT)): sha256(p / "plan.json") if (p / "plan.json").exists() else None
                                          for p in s.values()}}))
    return out


def load(task: str) -> dict:
    return json.loads((CACHE / f"{task}.json").read_text())["questions"]


# ---------------------------------------------------------------- preparation

def _boxed(text: str):
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + len("\\boxed{"), 1
    k = j
    while k < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        k += 1
    if depth:
        return None
    s = text[j:k - 1]
    for a, b in (("\\left", ""), ("\\right", ""), ("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"), (" ", ""), ("\\!", ""), ("$", "")):
        s = s.replace(a, b)
    return s.rstrip(".") or None


def provisional_answer(task: str, text: str):
    if task == "gsm8k":
        v = numeric_answer(text, "gsm8k_units_v3")
        return None if v is None else str(v)
    if task == "math":
        return _boxed(text)
    return None


def prepare(task: str) -> list[dict]:
    out = []
    for qid, rows in load(task).items():
        blocks = sorted(int(b) for b in rows[0]["checkpoints"])
        q = {"qid": qid, "fold": R.fold_of(qid), "blocks": blocks,
             "full": [{"nfe": r["nfe"], "gpu": r["gpu"], "final_jev": r["final_jev"], "correct": r["correct"]} for r in rows],
             "cp": {}}
        for b in blocks:
            per = []
            answers = []
            for r in rows[:M]:
                c = r["checkpoints"][str(b)]
                probs = r["commit_probability"][:b * 32]
                conf = sum(math.log(max(p, 1e-12)) for p in probs) / len(probs)
                per.append({"jev_fp": c["jev_fp"], "jev_raw": c["jev_raw"], "conf": conf,
                            "raw_nfe": c["raw_nfe"], "pred_nfe": c["pred_nfe"], "raw_gpu": c["raw_gpu"], "pred_gpu": c["pred_gpu"]})
                answers.append(provisional_answer(task, c["predicted_text"]))
            mu = sum(p["conf"] for p in per) / M
            sd = math.sqrt(sum((p["conf"] - mu) ** 2 for p in per) / M)
            for i, p in enumerate(per):
                p["conf_z"] = (p["conf"] - mu) / sd if sd > 0 else 0.0
                p["agree"] = (sum(answers[j] == answers[i] for j in range(M) if j != i) / (M - 1)) if answers[i] is not None else 0.0
            q["cp"][b] = per
        out.append(q)
    return out


# ---------------------------------------------------------------- policies

USES_PREDICTION = {"jev_fp", "combo"}
JEV_RANKERS = {"jev_fp", "jev_raw", "combo"}


def score(q, b, i, ranker, lam, rng_scores):
    p = q["cp"][b][i]
    if ranker == "combo":
        return p["jev_fp"] + lam[0] * p["agree"] + lam[1] * p["conf_z"]
    if ranker == "random":
        return rng_scores[i]
    return p[ranker]


def run_policy(q: dict, pol: dict, seed: int = 0) -> dict:
    """One question under one policy -> correct, nfe, gpu, partial/final Jev calls."""
    if pol["family"] == "complete":
        rows = q["full"][:pol["n"]]
        best = max(range(len(rows)), key=lambda i: (rows[i]["final_jev"], -i))
        return {"correct": rows[best]["correct"], "nfe": sum(r["nfe"] for r in rows), "gpu": sum(r["gpu"] for r in rows),
                "partial_calls": 0, "final_calls": len(rows), "survived": None, "score": rows[best]["final_jev"], "jev_rounds": 1}
    rng_scores = None
    if any(s["ranker"] == "random" for s in pol["stages"]):
        rnd = random.Random(f"{seed}:{q['qid']}")
        rng_scores = [rnd.random() for _ in range(M)]
    alive = list(range(M))
    nfe = gpu = 0.0
    partial = 0
    for k, st in enumerate(pol["stages"]):
        b, ranker = st["block"], st["ranker"]
        scored = sorted(alive, key=lambda i: (-score(q, b, i, ranker, pol.get("lam"), rng_scores), i))
        if ranker in JEV_RANKERS:
            partial += len(alive)
        top = score(q, b, scored[0], ranker, pol.get("lam"), rng_scores)
        rule = st["rule"]
        if rule[0] == "topk":
            keep = min(rule[1], len(scored))
        else:  # ("delta", delta, kmax)
            keep = sum(1 for i in scored if score(q, b, i, ranker, pol.get("lam"), rng_scores) >= top - rule[1])
            keep = max(1, min(keep, rule[2]))
        ab = pol.get("abandon")
        if k == 0 and ab and top < ab["tau"]:
            keep = 1 if ab["mode"] == "keep1" else 0
        kind = "pred" if ranker in USES_PREDICTION else "raw"
        for i in scored[keep:]:
            nfe += q["cp"][b][i][f"{kind}_nfe"]
            gpu += q["cp"][b][i][f"{kind}_gpu"]
        alive = scored[:keep]
    for i in alive:
        nfe += q["full"][i]["nfe"]
        gpu += q["full"][i]["gpu"]
    if alive:
        best = max(alive, key=lambda i: (q["full"][i]["final_jev"], -i))
        correct, top_final = q["full"][best]["correct"], q["full"][best]["final_jev"]
    else:
        correct, top_final = False, -math.inf
    rounds = sum(1 for st in pol["stages"] if st["ranker"] in JEV_RANKERS) + (1 if alive else 0)
    # score/jev_rounds feed the routing gate (scripts/routing_pruning.py); they do not change any pruning result
    return {"correct": correct, "nfe": nfe, "gpu": gpu, "partial_calls": partial, "final_calls": len(alive),
            "survived": any(q["full"][i]["correct"] for i in alive), "score": top_final, "jev_rounds": rounds}


def evaluate(qs: list[dict], pol: dict) -> list[dict]:
    if any(s["ranker"] == "random" for s in pol.get("stages", [])):
        runs = [[run_policy(q, pol, seed) for q in qs] for seed in range(RANDOM_SEEDS)]
        out = []
        for j, q in enumerate(qs):
            rs = [run[j] for run in runs]
            out.append({k: sum(float(r[k]) for r in rs) / len(rs) for k in ("correct", "nfe", "gpu", "partial_calls", "final_calls", "survived")})
        return out
    return [run_policy(q, pol) for q in qs]


def aggregate(qs, outs, base):
    n = len(qs)
    solvable = [o for q, o in zip(qs, outs) if any(r["correct"] for r in q["full"][:M])]
    return {"accuracy": sum(float(o["correct"]) for o in outs) / n,
            "nfe_fraction": sum(o["nfe"] for o in outs) / base["nfe"],
            "gpu_fraction": sum(o["gpu"] for o in outs) / base["gpu"],
            "survival": (sum(float(o["survived"]) for o in solvable) / len(solvable)) if solvable and outs[0]["survived"] is not None else None,
            "partial_calls_per_question": sum(o["partial_calls"] for o in outs) / n,
            "final_calls_per_question": sum(o["final_calls"] for o in outs) / n}


def label(pol: dict) -> str:
    if pol["family"] == "complete":
        return f"complete N={pol['n']}"
    parts = []
    for s in pol["stages"]:
        r = s["rule"]
        rule = f"top{r[1]}" if r[0] == "topk" else f"within {r[1]} of best (max {r[2]})"
        parts.append(f"block {s['block']} {s['ranker']} {rule}")
    text = " -> ".join(parts)
    if pol.get("abandon"):
        text += f"; if best < {pol['abandon']['tau']}: {pol['abandon']['mode']}"
    if pol.get("lam"):
        text += f"; agree x{pol['lam'][0]}, conf x{pol['lam'][1]}"
    return text


def policies(task: str, blocks: list[int]) -> list[dict]:
    P = [{"family": "complete", "n": n} for n in range(1, 17)]
    for r in ("jev_fp", "jev_raw"):
        for b in blocks:
            for K in range(1, M):
                P.append({"family": "fixed_jev", "stages": [{"block": b, "ranker": r, "rule": ("topk", K)}]})
    for r, fam in (("conf", "fixed_conf"), ("random", "fixed_random")):
        for b in blocks:
            for K in range(1, M):
                P.append({"family": fam, "stages": [{"block": b, "ranker": r, "rule": ("topk", K)}]})
    for r1 in ("conf", "jev_fp", "jev_raw"):
        for r2 in ("jev_fp", "jev_raw"):
            for i1, b1 in enumerate(blocks):
                for b2 in blocks[i1 + 1:]:
                    for K1 in (3, 4, 5, 6):
                        for K2 in (1, 2, 3):
                            if K2 < K1:
                                P.append({"family": "A_two_stage", "stages": [
                                    {"block": b1, "ranker": r1, "rule": ("topk", K1)},
                                    {"block": b2, "ranker": r2, "rule": ("topk", K2)}]})
    for r in ("jev_fp", "jev_raw"):
        for b in blocks:
            for d in (0.02, 0.05, 0.1, 0.2, 0.3):
                for kmax in (2, 3, 4, 6, 8):
                    P.append({"family": "B_adaptive", "stages": [{"block": b, "ranker": r, "rule": ("delta", d, kmax)}]})
            for tau in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
                for mode in ("keep1", "drop"):
                    for K in (2, 4, 8):
                        P.append({"family": "C_abandon", "abandon": {"tau": tau, "mode": mode},
                                  "stages": [{"block": b, "ranker": r, "rule": ("topk", K)}]})
    agrees = (0.0,) if task == "mbpp" else (0.0, 0.25, 0.5, 1.0)
    for b in blocks:
        for K in range(1, 7):
            for la in agrees:
                for lc in (0.0, 0.05, 0.1, 0.2):
                    if la or lc:
                        P.append({"family": "D_combined", "lam": [la, lc],
                                  "stages": [{"block": b, "ranker": "combo", "rule": ("topk", K)}]})
    return P


TARGETS = (0.375, 0.5, 0.625, 0.75)
FAMILIES = ("fixed_jev", "A_two_stage", "B_adaptive", "C_abandon", "D_combined")


def pick(qs, outs_by_pol, pols, family, target, fold_mask):
    """Best-accuracy policy of a family whose budget on the given questions is within target."""
    best = None
    for k, pol in enumerate(pols):
        fam = pol["family"]
        if family == "best_new" and fam not in FAMILIES[1:]:
            continue
        if family != "best_new" and fam != family:
            continue
        outs = [o for o, m in zip(outs_by_pol[k], fold_mask) if m]
        n = len(outs)
        nfe = sum(o["nfe"] for o in outs)
        base = sum(sum(r["nfe"] for r in q["full"][:M]) for q, m in zip(qs, fold_mask) if m)
        frac = nfe / base
        if frac > target + 1e-9:
            continue
        acc = sum(float(o["correct"]) for o in outs) / n
        key = (acc, -frac)
        if best is None or key > best[0]:
            best = (key, k)
    return None if best is None else best[1]


def analyze(tasks: list[str]) -> Path:
    out = new_run(ROOT / "artifacts/runs", "pruning-strategies")
    (out / "evaluation_private").mkdir()
    metrics = {"tasks": {}, "protocol": {
        "data": "Week 5 LLaDA development pools (200 questions per task), first M=8 candidates for pruning; complete sampling uses the first N of 16",
        "selector": "frozen Week 5 final Jev pointwise selector, ties to the earliest candidate",
        "budget": "LLaDA forward calls (NFE) relative to complete sampling with N=8; GPU-seconds reported alongside",
        "crossfit": "2 folds by sha256(question_id); per family and budget target, the most accurate policy within budget on one fold is applied to the other",
        "bootstrap": {"replicates": R.BOOTSTRAP, "seed": SEED},
        "confidence": "mean log commit probability over the completed blocks (reproduces the Week 5 confidence AUROCs)",
        "random": f"expected over {RANDOM_SEEDS} seeded draws"}}
    lines = ["# Stronger pruning strategies vs complete sampling (Week 5 LLaDA records, development)", "",
             "Budget = LLaDA forward calls relative to complete sampling with 8 candidates (GPU-seconds track it closely). "
             "Every system ends with the same frozen final Jev selector. Rows are cross-fitted: each question is evaluated "
             "with the policy chosen on the other fold for that budget. Differences are paired over questions with 95% bootstrap intervals.", ""]
    private_rows = []
    for task in tasks:
        qs = prepare(task)
        blocks = qs[0]["blocks"]
        base = {"nfe": sum(sum(r["nfe"] for r in q["full"][:M]) for q in qs),
                "gpu": sum(sum(r["gpu"] for r in q["full"][:M]) for q in qs)}
        pols = policies(task, blocks)
        outs = [evaluate(qs, pol) for pol in pols]
        grid = []
        for pol, o in zip(pols, outs):
            g = {"family": pol["family"], "label": label(pol), **aggregate(qs, o, base)}
            grid.append(g)
            private_rows.append({"task": task, **g})
        idx = {label(p): k for k, p in enumerate(pols)}
        complete = {n: outs[idx[f"complete N={n}"]] for n in range(1, 17)}
        task_rows = []
        lines += [f"## {task}", "",
                  f"Complete sampling (all candidates finish, then Jev selects): " + ", ".join(
                      f"N={n} {grid[idx[f'complete N={n}']]['accuracy']:.1%} @ {grid[idx[f'complete N={n}']]['nfe_fraction']:.0%}"
                      for n in (1, 2, 3, 4, 5, 6, 8, 16)), "",
                  "| Budget ≤ | System | Accuracy | Budget used (NFE / GPU-s) | vs complete N (pp, 95% CI) | vs Week 5 fixed top-K (pp, 95% CI) | Jev draft calls / q | Policy chosen (fold 0 ; fold 1) |",
                  "|---:|---|---:|---|---|---|---:|---|"]
        for target in TARGETS:
            n_ref = round(target * M)
            ref = complete[n_ref]
            fixed_outcome = None
            for family in FAMILIES + ("best_new",):
                chosen, combined = [], [None] * len(qs)
                for f in range(R.FOLDS):
                    train = [R.fold_of(q["qid"]) != f for q in qs]
                    k = pick(qs, outs, pols, family, target, train)
                    chosen.append(None if k is None else label(pols[k]))
                    for j, q in enumerate(qs):
                        if R.fold_of(q["qid"]) == f:
                            combined[j] = outs[k][j] if k is not None else None
                if any(c is None for c in combined):
                    continue
                agg = aggregate(qs, combined, base)
                d_ref = R.bootstrap_mean([float(a["correct"]) - float(b["correct"]) for a, b in zip(combined, ref)], SEED)
                row = {"target": target, "family": family, **agg, "complete_n": n_ref,
                       "complete_accuracy": sum(float(o["correct"]) for o in ref) / len(qs),
                       "complete_nfe_fraction": sum(o["nfe"] for o in ref) / base["nfe"],
                       "vs_complete": d_ref, "policies": chosen}
                if family == "fixed_jev":
                    fixed_outcome = combined
                    vs_fixed = "—"
                else:
                    d_fix = R.bootstrap_mean([float(a["correct"]) - float(b["correct"]) for a, b in zip(combined, fixed_outcome)], SEED)
                    row["vs_fixed_top_k"] = d_fix
                    vs_fixed = f"{100 * d_fix['mean_difference']:+.1f} [{100 * d_fix['bootstrap_95_percent_interval'][0]:+.1f}, {100 * d_fix['bootstrap_95_percent_interval'][1]:+.1f}]"
                task_rows.append(row)
                ci = d_ref["bootstrap_95_percent_interval"]
                name = {"fixed_jev": "Week 5 fixed top-K (Jev)", "A_two_stage": "A two-stage", "B_adaptive": "B adaptive K",
                        "C_abandon": "C abandon hopeless", "D_combined": "D combined score", "best_new": "best of A–D"}[family]
                lines.append(f"| {target:.0%} | {name} | {agg['accuracy']:.1%} | {agg['nfe_fraction']:.0%} / {agg['gpu_fraction']:.0%} | "
                             f"{100 * d_ref['mean_difference']:+.1f} [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}] vs N={n_ref} ({row['complete_accuracy']:.1%} @ {row['complete_nfe_fraction']:.0%}) | "
                             f"{vs_fixed} | {agg['partial_calls_per_question']:.1f} | {chosen[0]} ; {chosen[1]} |")
        lines.append("")
        metrics["tasks"][task] = {"base": base, "blocks": blocks, "policies_evaluated": len(pols), "crossfit": task_rows}
    lines += ["Accuracy counts all 200 questions. Budgets are replayed from recorded per-trajectory work; Jev latency and "
              "orchestration are not included (see the online run for those). Strategy A may use LLaDA confidence (free) at the "
              "first checkpoint and Jev at the second; C stops all but one (keep1) or all (drop, counted wrong) candidates when "
              "the best draft score is below the threshold; D adds draft-answer agreement (math) and standardized confidence to the Jev score.", ""]
    (out / "summary.md").write_text("\n".join(lines))
    write_json(out / "metrics.json", metrics)
    (out / "evaluation_private" / "grid.jsonl").write_text("".join(json.dumps(r) + "\n" for r in private_rows))
    write_json(out / "manifest.json", {"status": "complete", "script": "scripts/pruning_strategies.py",
                                       "script_sha256": sha256(Path(__file__)), "cache_sha256": {t: sha256(CACHE / f"{t}.json") for t in tasks},
                                       "api_calls": 0})
    return out


def reproduce(task: str) -> list[dict]:
    """Week 5 fixed top-K grid rows (Jev and confidence) for comparison with the published tables."""
    qs = prepare(task)
    base = {"nfe": sum(sum(r["nfe"] for r in q["full"][:M]) for q in qs),
            "gpu": sum(sum(r["gpu"] for r in q["full"][:M]) for q in qs)}
    rows = []
    for b in qs[0]["blocks"]:
        for r in ("jev_fp", "jev_raw", "conf"):
            for K in (2, 4):
                pol = {"family": "x", "stages": [{"block": b, "ranker": r, "rule": ("topk", K)}]}
                a = aggregate(qs, evaluate(qs, pol), base)
                rows.append({"block": b, "ranker": r, "K": K, **a})
    full = aggregate(qs, evaluate(qs, {"family": "complete", "n": M}), base)
    rows.append({"complete_N8": full, "base": base})
    return rows


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=["cache", "reproduce", "analyze"])
    p.add_argument("--task", action="append")
    a = p.parse_args()
    tasks = a.task or list(SOURCES)
    if a.command == "cache":
        for task in tasks:
            print(cache(task))
    elif a.command == "reproduce":
        for task in tasks:
            for r in reproduce(task):
                print(task, json.dumps(r))
    else:
        print(analyze(tasks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

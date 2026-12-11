"""R4: LLaDA pruning + Jev selection + Jev gate -> strong model (offline; no API calls, no GPU).

Line A of the routing study, rebuilt on our original method. LLaDA starts 8 trajectories (Week 5
records), a pruning policy from scripts/pruning_strategies.py stops some at a checkpoint, the frozen
final Jev selector picks among the survivors, and the question goes to the strong model when the
picked answer's Jev p(correct) is below tau. A policy that abandons every trajectory escalates at once.
Special cases: complete N=1 is R1, complete N=8 is R2 (jev@8).

The question R4 answers: for a fixed LLaDA compute budget, does pruning + gate need fewer
strong-model calls (or reach higher accuracy) than finishing fewer candidates + gate?
Policy and tau are chosen on one fold of the 200 development questions and applied to the other.

    python3 scripts/pruning_strategies.py cache     # once; builds the Week 5 caches
    python3 scripts/routing_pruning.py              # writes artifacts/runs/routing-pruning-*
"""
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from jev_dllm.experiments import routing as R  # noqa: E402
from jev_dllm.experiments.selection import new_run, write_json  # noqa: E402
import pruning_strategies as P  # noqa: E402

STRONG = "claude-opus-5-5"
TASKS = ("gsm8k", "math", "mbpp")
QUANTILES = 60  # thresholds: score quantiles of each policy's delivered answers, plus +-inf


def taus_for(runs):
    vals = sorted(r["score"] for r in runs if math.isfinite(r["score"]))
    picks = {vals[min(len(vals) - 1, round(i * (len(vals) - 1) / QUANTILES))] for i in range(QUANTILES + 1)} if vals else set()
    return sorted({-math.inf, math.inf, *picks, *[math.nextafter(v, math.inf) for v in picks]})
CAPS = (0.375, 0.5, 0.625, 0.75, 1.0)          # LLaDA GPU-seconds budget, share of complete N = 8
CHECKPOINTS = {  # Week 5 candidate-0 drafts graded offline (routing checkpoints); same trajectories as the cache
    "gsm8k": "artifacts/runs/routing-checkpoints-gsm8k-20261209T184859Z-e9b97142/evaluation_private/checkpoints.jsonl",
    "math": "artifacts/runs/routing-checkpoints-math-20261209T185050Z-27ee6091/evaluation_private/checkpoints.jsonl",
    "mbpp": "artifacts/runs/routing-checkpoints-mbpp-20261209T185101Z-c0291dfc/evaluation_private/checkpoints.jsonl"}
PRUNING = ("fixed_jev", "fixed_conf", "A_two_stage", "B_adaptive", "C_abandon", "D_combined")


def load_strong(task: str, protocol: dict):
    sources = json.loads((ROOT / "configs/routing/dev-sources-v1.json").read_text())
    spec = sources["tasks"][task]
    data = R.load_task(ROOT, task, {"weak": spec["weak"], "strong": {STRONG: spec["strong"][STRONG]}}, protocol)
    pool = [c for p in data.weak.values() for c in p[:8]]
    jev_usd = sum(c.jev_usd for c in pool) / len(pool)   # per Jev request (line A dev Jev runs)
    jev_s = sum(c.jev_s for c in pool) / len(pool)       # per Jev round; requests in a round run concurrently
    return data.strong[STRONG], jev_usd, jev_s


def r3_week5(task, qs, strong, jev_usd, jev_s, protocol):
    """R3 rerun with one consistent source: Week 5 candidate 0 for both the finished answer and its
    checkpoints (the earlier R3 run finished Week 2 candidate 0 but stopped Week 5 candidate 0).
    Uses the pinned routing.early_exit_task unchanged."""
    weak = {q["qid"]: [R.WeakCandidate(candidate_id=f"{q['qid']}/c00", correct=bool(q["full"][0]["correct"]),
                                       jev=q["full"][0]["final_jev"], gpu_s=q["full"][0]["gpu"],
                                       jev_usd=jev_usd, jev_s=jev_s)] for q in qs}
    data = R.TaskData(task=task, questions=sorted(weak), weak=weak, strong={STRONG: strong})
    checkpoints = R.load_checkpoints(ROOT, CHECKPOINTS[task], protocol)
    for qid, w in weak.items():  # the checkpoint rows must describe the same trajectory
        cp = checkpoints[qid][max(checkpoints[qid])]
        assert abs(cp.gpu_s_spent - w[0].gpu_s) < 0.35 * w[0].gpu_s + 0.5, qid
    metrics, _ = R.early_exit_task(data, checkpoints, protocol)
    o = metrics["strong"][STRONG]["objectives"]["match_usd"]
    keep = ("accuracy", "escalation_rate", "usd_per_question", "gpu_s_per_question", "latency_s_per_question",
            "exit_share", "early_escalate_share")
    return {"r1": {k: o["r1_crossfit"][k] for k in keep if k in o["r1_crossfit"]},
            "r3": {k: o["r3_crossfit"][k] for k in keep}, "r3_vs_r1_accuracy": o["r3_vs_r1_accuracy"],
            "r3_minus_r1_gpu_s": o["r3_minus_r1_gpu_s"], "r3_minus_r1_usd": o["r3_minus_r1_usd"],
            "policy_full_dev": o["full_development_r3_policy"], "crossfit_choices": o["crossfit_choices"]}


def outcomes(qs, runs, strong, tau, jev_usd, jev_s):
    out = []
    for q, r in zip(qs, runs):
        s = strong[q["qid"]]
        esc = r["final_calls"] == 0 or r["score"] < tau   # an abandoned pool always goes to the strong model
        calls = r["partial_calls"] + r["final_calls"]
        out.append({"qid": q["qid"], "fold": q["fold"], "ok": s.correct if esc else bool(r["correct"]), "escalated": esc,
                    "gpu": r["gpu"], "usd": calls * jev_usd + (s.usd if esc else 0.0),
                    "latency": r["gpu"] + r["jev_rounds"] * jev_s + (s.latency_s if esc else 0.0)})
    return out


def summary(outs, base_gpu):
    n = len(outs)
    return {"accuracy": sum(o["ok"] for o in outs) / n, "escalation": sum(o["escalated"] for o in outs) / n,
            "gpu_fraction": sum(o["gpu"] for o in outs) / base_gpu, "gpu_s": sum(o["gpu"] for o in outs) / n,
            "usd_per_1k": 1000 * sum(o["usd"] for o in outs) / n, "latency_s": sum(o["latency"] for o in outs) / n}


def choose(cands, fold, cap, objective, opus_acc):
    """cands: (label, family, tau, outs). Pick on questions outside `fold`."""
    best, key = None, None
    for c in cands:
        train = [o for o in c[3] if o["fold"] != fold]
        s = summary(train, c[4][fold])
        if s["gpu_fraction"] > cap + 1e-9:
            continue
        if objective == "match":      # within 1 point of always-strong, fewest dollars, then least GPU
            if s["accuracy"] + 1e-12 < opus_acc[fold] - 0.01:
                continue
            k = (s["usd_per_1k"], s["gpu_fraction"])
        else:                          # escalate at most 30%: most accurate, then least GPU
            if s["escalation"] > 0.3 + 1e-12:
                continue
            k = (-s["accuracy"], s["gpu_fraction"], s["usd_per_1k"])
        if key is None or k < key:
            best, key = c, k
    return best


def crossfit(cands, cap, objective, opus_acc, qs):
    chosen, outs = {}, {}
    for f in range(R.FOLDS):
        c = choose(cands, f, cap, objective, opus_acc)
        if c is None:
            return None
        chosen[f] = {"policy": c[0], "family": c[1], "tau": R.tau_to_json(c[2])}
        outs.update({o["qid"]: o for o in c[3] if o["fold"] == f})
    return chosen, [outs[q["qid"]] for q in qs]


def analyze_task(task, protocol):
    qs = P.prepare(task)
    strong, jev_usd, jev_s = load_strong(task, protocol)
    blocks = qs[0]["blocks"]
    pols = [p for p in P.policies(task, blocks) if p["family"] in PRUNING or (p["family"] == "complete" and p["n"] <= 8)]
    full8 = [P.run_policy(q, {"family": "complete", "n": 8}) for q in qs]
    base = sum(r["gpu"] for r in full8)
    fold_base = {f: sum(r["gpu"] for q, r in zip(qs, full8) if q["fold"] != f) for f in range(R.FOLDS)}
    opus_acc = {f: sum(strong[q["qid"]].correct for q in qs if q["fold"] != f) / sum(q["fold"] != f for q in qs)
                for f in range(R.FOLDS)}
    cands = {"complete": [], "pruning": []}
    for pol in pols:
        runs = [P.run_policy(q, pol) for q in qs]
        group = "complete" if pol["family"] == "complete" else "pruning"
        for tau in taus_for(runs):
            cands[group].append((P.label(pol), pol["family"], tau, outcomes(qs, runs, strong, tau, jev_usd, jev_s), fold_base))
    always = summary([{"ok": strong[q["qid"]].correct, "escalated": True, "gpu": 0.0, "usd": strong[q["qid"]].usd,
                       "latency": strong[q["qid"]].latency_s} for q in qs], base)
    llada8 = summary(outcomes(qs, full8, strong, -math.inf, jev_usd, jev_s), base)
    refs = {}
    for objective in ("match", "budget30"):
        for name, n in (("R1_first_answer", 1), ("R2_best_of_8", 8)):
            sub = [c for c in cands["complete"] if c[0] == f"complete N={n}"]
            chosen, outs = crossfit(sub, 1.0, objective, opus_acc, qs)
            refs[f"{objective}|{name}"] = {"chosen": chosen, **summary(outs, base)}
    res = {"task": task, "references": refs, "r3_week5_consistent": r3_week5(task, qs, strong, jev_usd, jev_s, protocol), "questions": len(qs), "policies": len(pols), "taus_per_policy": f"<= {2 * QUANTILES + 4} score quantiles",
           "always_strong": always, "llada_best_of_8_no_strong": llada8,
           "complete_8_gpu_s_per_question": base / len(qs), "jev_usd_per_request": jev_usd, "jev_s_per_round": jev_s,
           "objectives": {}}
    private = {}
    for objective in ("match", "budget30"):
        rows = []
        for cap in CAPS:
            row = {"gpu_cap": cap}
            picked = {}
            for group in ("complete", "pruning"):
                r = crossfit(cands[group], cap, objective, opus_acc, qs)
                if r is None:
                    row[group] = None
                    continue
                chosen, outs = r
                picked[group] = outs
                row[group] = {"chosen": chosen, **summary(outs, base)}
                private[f"{objective}|{cap}|{group}"] = outs
            if len(picked) == 2:
                a, b = picked["pruning"], picked["complete"]
                row["pruning_minus_complete"] = {
                    "accuracy_pts": R.bootstrap_mean([100 * (x["ok"] - y["ok"]) for x, y in zip(a, b)], R.SEED),
                    "usd_per_1k": R.bootstrap_mean([1000 * (x["usd"] - y["usd"]) for x, y in zip(a, b)], R.SEED),
                    "escalation_pts": R.bootstrap_mean([100 * (x["escalated"] - y["escalated"]) for x, y in zip(a, b)], R.SEED),
                    "gpu_s": R.bootstrap_mean([x["gpu"] - y["gpu"] for x, y in zip(a, b)], R.SEED)}
            rows.append(row)
        res["objectives"][objective] = rows
    return res, private


def fmt(s):
    if s is None:
        return "— | — | — | — | —"
    return (f"{100 * s['accuracy']:.1f}% | {100 * s['escalation']:.1f}% | {100 * s['gpu_fraction']:.0f}% | "
            f"${s['usd_per_1k']:.2f} | {s['latency_s']:.1f} s")


def ci(d, unit=""):
    lo, hi = d["bootstrap_95_percent_interval"]
    return f"{d["mean_difference"]:+.1f}{unit} [{lo:+.1f}, {hi:+.1f}]"


def markdown(metrics):
    L = ["# R4: LLaDA pruning + Jev gate -> Opus 5.5 (development, cross-fitted)", "",
         "Cost columns: accuracy | escalated to Opus | LLaDA GPU (share of complete N = 8) | $ per 1,000 questions (Opus + Jev) | latency per question (LLaDA run sequentially).", ""]
    for t, m in metrics["tasks"].items():
        L += [f"## {t}", "",
              f"- Always Opus: {fmt(m['always_strong'])}",
              f"- LLaDA best of 8, no Opus: {fmt(m['llada_best_of_8_no_strong'])}",
              f"- Complete N = 8 uses {m['complete_8_gpu_s_per_question']:.1f} GPU-s per question.", ""]
        r3 = m["r3_week5_consistent"]
        g = r3["r3_minus_r1_gpu_s"]
        L += ["### R3 rerun on one source (Week 5 candidate 0), money-matched", "",
              f"- R1: {100 * r3['r1']['accuracy']:.1f}%, escalated {100 * r3['r1']['escalation_rate']:.1f}%, "
              f"{r3['r1']['gpu_s_per_question']:.2f} GPU-s, ${1000 * r3['r1']['usd_per_question']:.2f} per 1k",
              f"- R3: {100 * r3['r3']['accuracy']:.1f}%, escalated {100 * r3['r3']['escalation_rate']:.1f}%, "
              f"{r3['r3']['gpu_s_per_question']:.2f} GPU-s, ${1000 * r3['r3']['usd_per_question']:.2f} per 1k; "
              f"exit {100 * r3['r3']['exit_share']:.1f}%, early escalation {100 * r3['r3']['early_escalate_share']:.1f}%",
              f"- R3 − R1 GPU-s: {g['mean_difference']:+.2f} [{g['bootstrap_95_percent_interval'][0]:+.2f}, {g['bootstrap_95_percent_interval'][1]:+.2f}]; "
              f"accuracy: {json.dumps(r3['r3_vs_r1_accuracy'])[:200]}", ""]
        for objective, title in (("match", "Within 1 point of Opus, fewest dollars"), ("budget30", "At most 30% to Opus, most accurate")):
            L += [f"### {title}", "",
                  f"- R1 (first LLaDA answer + gate): {fmt(m['references'][objective + '|R1_first_answer'])}",
                  f"- R2 (best of 8 complete + gate): {fmt(m['references'][objective + '|R2_best_of_8'])}", "", "| GPU cap | fewer complete + gate | pruning + gate | pruning − complete: accuracy | $ / 1k | escalation |",
                  "|---:|---|---|---|---|---|"]
            for row in m["objectives"][objective]:
                d = row.get("pruning_minus_complete")
                diff = f"{ci(d['accuracy_pts'])} | {ci(d['usd_per_1k'])} | {ci(d['escalation_pts'])}" if d else "— | — | —"
                L.append(f"| {row['gpu_cap']:.0%} | {fmt(row['complete'])} | {fmt(row['pruning'])} | {diff} |")
            L.append("")
            for row in m["objectives"][objective]:
                for g in ("complete", "pruning"):
                    if row[g]:
                        ch = "; ".join(f"fold {f}: {c['policy']}, tau {c['tau']}" for f, c in row[g]["chosen"].items())
                        L.append(f"- cap {row['gpu_cap']:.0%} {g}: {ch}")
            L.append("")
    return "\n".join(L)


def main():
    protocol = json.loads((ROOT / "configs/routing/routing-protocol-v1.json").read_text())
    out = new_run(ROOT / "artifacts/runs", "routing-pruning")
    metrics, private = {"split": "development", "strong": STRONG, "tasks": {}}, {}
    for t in TASKS:
        metrics["tasks"][t], private[t] = analyze_task(t, protocol)
    write_json(out / "metrics.json", metrics)
    (out / "summary.md").write_text(markdown(metrics))
    (out / "evaluation_private").mkdir(exist_ok=True)
    with (out / "evaluation_private" / "outcomes.jsonl").open("w") as f:
        for t, d in private.items():
            for k, outs in d.items():
                for o in outs:
                    f.write(json.dumps({"task": t, "arm": k, **o}) + "\n")
    write_json(out / "manifest.json", {"script": "scripts/routing_pruning.py", "inputs": "Week 5 caches (pruning_strategies.py cache), configs/routing/dev-sources-v1.json (Opus answers), routing-protocol-v1.json"})
    print(out)


if __name__ == "__main__":
    main()

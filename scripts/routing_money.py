"""Line A for money: free local LLaDA samples + Jev to cut the Opus bill (offline; no API, no GPU).

LLaDA runs on our own GPU, so its samples are free; the cost that matters is the Opus bill (plus
the small Jev bill), and LLaDA time is reported as the price paid. Levers tested on the Week 5
records (200 development questions per task, 16 trajectories each, all with final Jev scores):

  samples    finish N = 1..16 trajectories, or prune 8 at checkpoints (scripts/pruning_strategies.py)
  selection  jev    highest final Jev p(correct)
             wvote  answer group with the largest summed Jev, then its highest-Jev member
  gate       jev    Jev p(correct) of the delivered answer (the R1/R2 gate)
             agree  share of finished answers that agree with it
             jev+agree (weights 0.5, 1), mass (its group's share of the summed Jev)

Answers agree when their extracted final answers match (GSM8K, MATH: grader extraction) or, for
MBPP, when their code is identical after removing comments, docstrings and whitespace (a rough
proxy: behaviourally equal programs that are written differently do not agree).
Policy, selection, gate and tau are chosen on one fold and applied to the other (2 folds).

    python3 scripts/pruning_strategies.py cache   # once
    python3 scripts/routing_money.py              # writes artifacts/runs/routing-money-*
"""
import io
import json
import math
from pathlib import Path
import re
import sys
import tokenize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from jev_dllm.experiments import routing as R  # noqa: E402
from jev_dllm.experiments.selection import new_run, write_json  # noqa: E402
import pruning_strategies as P  # noqa: E402
import routing_pruning as RP  # noqa: E402

TASKS = ("gsm8k", "math", "mbpp")
COMPLETE_N = (1, 2, 3, 4, 6, 8, 12, 16)
PRUNE_FAMILIES = ("fixed_jev", "A_two_stage", "C_abandon")
GATES = ("jev", "agree", "jev+0.5agree", "jev+1agree", "mass")
SELECTIONS = ("jev", "wvote")
QUANTILES = 60  # thresholds: score quantiles of each system (like routing.thresholds, thinned), plus +-inf


def taus_for(rows):
    vals = sorted(r["score"] for r in rows if math.isfinite(r["score"]))
    picks = {vals[min(len(vals) - 1, round(i * (len(vals) - 1) / QUANTILES))] for i in range(QUANTILES + 1)} if vals else set()
    # a threshold equal to an observed score escalates scores strictly below it; nudge up to include ties
    return sorted({-math.inf, math.inf, *picks, *[math.nextafter(v, math.inf) for v in picks]})


def code_key(text: str):
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    code = m.group(1) if m else text
    try:
        toks = [t for t in tokenize.generate_tokens(io.StringIO(code).readline)
                if t.type not in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT)]
        out, prev = [], None
        for t in toks:
            if t.type == tokenize.STRING and prev in (None, ":") :
                prev = "STR"; continue  # docstring-like
            out.append(t.string); prev = t.string
        return " ".join(out) or None
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return re.sub(r"\s+", " ", code).strip() or None


def answer_keys(task: str) -> dict:
    src = P.SOURCES[task]
    if task == "mbpp":
        return {c["candidate_id"]: code_key(c["text"]) for c in R.read_jsonl(ROOT / src["pool"] / "candidates.jsonl")}
    return {r["candidate_id"]: R.answer_key(r) for r in R.read_jsonl(ROOT / src["labels"] / "evaluation_private" / "labels.jsonl")}


def deliver(full, keys, alive, selection):
    """-> (index, {gate: score}) for the finished set `alive` (non-empty)."""
    groups = {}
    for i in alive:
        groups.setdefault(keys[i] if keys[i] is not None else f"_none{i}", []).append(i)
    if selection == "jev":
        pick = max(alive, key=lambda i: (full[i]["final_jev"], -i))
    else:
        best = max(groups.values(), key=lambda g: (sum(full[i]["final_jev"] for i in g), -min(g)))
        pick = max(best, key=lambda i: (full[i]["final_jev"], -i))
    g = groups[keys[pick] if keys[pick] is not None else f"_none{pick}"]
    jev = full[pick]["final_jev"]
    agree = len(g) / len(alive)
    total = sum(full[i]["final_jev"] for i in alive)
    mass = sum(full[i]["final_jev"] for i in g) / total if total > 0 else 0.0
    return pick, {"jev": jev, "agree": agree, "jev+0.5agree": jev + 0.5 * agree, "jev+1agree": jev + agree, "mass": mass}


def survivors(q, pol):
    """Re-run a pruning policy only to learn which trajectories finish (cost from P.run_policy)."""
    alive = list(range(P.M))
    for k, st in enumerate(pol["stages"]):
        b, ranker = st["block"], st["ranker"]
        scored = sorted(alive, key=lambda i: (-P.score(q, b, i, ranker, pol.get("lam"), None), i))
        top = P.score(q, b, scored[0], ranker, pol.get("lam"), None)
        rule = st["rule"]
        keep = min(rule[1], len(scored)) if rule[0] == "topk" else max(1, min(rule[2], sum(
            1 for i in scored if P.score(q, b, i, ranker, pol.get("lam"), None) >= top - rule[1])))
        ab = pol.get("abandon")
        if k == 0 and ab and top < ab["tau"]:
            keep = 1 if ab["mode"] == "keep1" else 0
        alive = scored[:keep]
    return alive


def systems(task, qs, keys_by_q, strong, jev_usd, jev_s):
    """Yield (family, label, selection, gate, per-question rows); rows hold score/ok/gpu/usd_weak/lat_weak."""
    pols = [{"family": "complete", "n": n} for n in COMPLETE_N]
    pols += [p for p in P.policies(task, qs[0]["blocks"]) if p["family"] in PRUNE_FAMILIES]
    for pol in pols:
        runs = [P.run_policy(q, pol) for q in qs]
        alives = [list(range(pol["n"])) if pol["family"] == "complete" else survivors(q, pol) for q in qs]
        for q, r, a in zip(qs, runs, alives):
            assert len(a) == r["final_calls"], (q["qid"], P.label(pol))
        for sel in SELECTIONS:
            if pol["family"] == "complete" and pol["n"] == 1 and sel == "wvote":
                continue
            delivered = [deliver(q["full"], keys_by_q[q["qid"]], a, sel) if a else (None, None) for q, a in zip(qs, alives)]
            for gate in GATES:
                if pol["family"] == "complete" and pol["n"] == 1 and gate != "jev":
                    continue
                rows = []
                for q, r, (pick, sc) in zip(qs, runs, delivered):
                    calls = r["partial_calls"] + r["final_calls"]
                    rows.append({"qid": q["qid"], "fold": q["fold"],
                                 "score": -math.inf if pick is None else sc[gate],
                                 "ok": False if pick is None else bool(q["full"][pick]["correct"]),
                                 "abandoned": pick is None, "gpu": r["gpu"], "jev_usd": calls * jev_usd,
                                 "lat": r["gpu"] + r["jev_rounds"] * jev_s})
                fam = "complete" if pol["family"] == "complete" else "pruning"
                yield fam, P.label(pol), sel, gate, pol.get("n"), rows


def route(rows, strong, tau):
    out = []
    for r in rows:
        s = strong[r["qid"]]
        esc = r["abandoned"] or r["score"] < tau
        out.append({"qid": r["qid"], "fold": r["fold"], "ok": s.correct if esc else r["ok"], "escalated": esc,
                    "gpu": r["gpu"], "usd": r["jev_usd"] + (s.usd if esc else 0.0),
                    "latency": r["lat"] + (s.latency_s if esc else 0.0)})
    return out


def summ(outs, base_gpu_per_q):
    n = len(outs)
    return {"accuracy": sum(o["ok"] for o in outs) / n, "escalation": sum(o["escalated"] for o in outs) / n,
            "usd_per_1k": 1000 * sum(o["usd"] for o in outs) / n, "gpu_s": sum(o["gpu"] for o in outs) / n,
            "gpu_fraction": sum(o["gpu"] for o in outs) / n / base_gpu_per_q, "latency_s": sum(o["latency"] for o in outs) / n}


FAMILIES = {
    "R1: 1 answer, Jev gate": lambda c: c["fam"] == "complete" and c["n"] == 1,
    "R2: best of 8, Jev gate": lambda c: c["fam"] == "complete" and c["n"] == 8 and c["sel"] == "jev" and c["gate"] == "jev",
    "N <= 16 complete, Jev gate": lambda c: c["fam"] == "complete" and c["sel"] == "jev" and c["gate"] == "jev",
    "N <= 16 complete, new selection + gate": lambda c: c["fam"] == "complete",
    "N <= 8 complete, new selection + gate": lambda c: c["fam"] == "complete" and c["n"] <= 8,
    "pruning (8 started), new selection + gate": lambda c: c["fam"] == "pruning",
}


def analyze_task(task, protocol):
    qs = P.prepare(task)
    strong, jev_usd, jev_s = RP.load_strong(task, protocol)
    keys = answer_keys(task)
    raw = json.loads((P.CACHE / f"{task}.json").read_text())["questions"]
    keys_by_q = {qid: [keys.get(r["candidate_id"]) for r in rows] for qid, rows in raw.items()}
    base = sum(sum(r["gpu"] for r in q["full"][:8]) for q in qs) / len(qs)
    folds = {f: [q["fold"] != f for q in qs] for f in range(R.FOLDS)}
    opus_acc = {f: sum(strong[q["qid"]].correct for q in qs if q["fold"] != f) / sum(q["fold"] != f for q in qs) for f in folds}
    cands = []
    for fam, label, sel, gate, n, rows in systems(task, qs, keys_by_q, strong, jev_usd, jev_s):
        for tau in taus_for(rows):
            outs = route(rows, strong, tau)
            tr = {f: summ([o for o, m in zip(outs, folds[f]) if m], base) for f in folds}
            cands.append({"fam": fam, "label": label, "sel": sel, "gate": gate, "n": n, "tau": tau, "rows": rows, "train": tr})
    always = summ([{"ok": strong[q["qid"]].correct, "escalated": True, "gpu": 0.0, "usd": strong[q["qid"]].usd,
                    "latency": strong[q["qid"]].latency_s} for q in qs], base)
    res = {"task": task, "always_opus": always, "best_of_8_gpu_s": base, "candidates": len(cands), "objectives": {}}
    private = {}
    for objective in ("match", "budget30"):
        rows = {}
        for name, keep in FAMILIES.items():
            for cap in (None, 1.0):
                sub = [c for c in cands if keep(c)]
                chosen, outs = {}, {}
                for f in folds:
                    best, key = None, None
                    for c in sub:
                        t = c["train"][f]
                        if cap is not None and t["gpu_fraction"] > cap + 1e-9:
                            continue
                        if objective == "match":
                            if t["accuracy"] + 1e-12 < opus_acc[f] - protocol["accuracy_loss_tolerance"]:
                                continue
                            k = (t["usd_per_1k"], t["gpu_s"])
                        else:
                            if t["escalation"] > protocol["budget_escalation_rate"] + 1e-12:
                                continue
                            k = (-t["accuracy"], t["usd_per_1k"], t["gpu_s"])
                        if key is None or k < key:
                            best, key = c, k
                    if best is None:
                        break
                    chosen[f] = {"policy": best["label"], "selection": best["sel"], "gate": best["gate"], "tau": R.tau_to_json(best["tau"])}
                    outs.update({o["qid"]: o for o in route(best["rows"], strong, best["tau"]) if o["fold"] == f})
                if len(chosen) < len(folds):
                    continue
                o = [outs[q["qid"]] for q in qs]
                tag = name + ("" if cap is None else " [LLaDA time <= best of 8]")
                rows[tag] = {"chosen": chosen, **summ(o, base)}
                private[f"{objective}|{tag}"] = o
        ref = private.get(f"{objective}|R2: best of 8, Jev gate")
        r1 = private.get(f"{objective}|R1: 1 answer, Jev gate")
        for tag, row in rows.items():
            o = private[f"{objective}|{tag}"]
            for nm, other in (("vs_R2", ref), ("vs_R1", r1)):
                if other:
                    row[nm] = {"usd_per_1k": R.bootstrap_mean([1000 * (a["usd"] - b["usd"]) for a, b in zip(o, other)], R.SEED),
                               "accuracy_pts": R.bootstrap_mean([100 * (a["ok"] - b["ok"]) for a, b in zip(o, other)], R.SEED)}
        res["objectives"][objective] = rows
    return res, private


def ci(d):
    lo, hi = d["bootstrap_95_percent_interval"]
    return f"{d['mean_difference']:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def markdown(metrics):
    L = ["# Line A for money: free LLaDA samples + Jev gate -> Opus (development, cross-fitted)", "",
         "Columns: accuracy | sent to Opus | $ per 1,000 questions (Opus + Jev; LLaDA free) | saved vs always-Opus | LLaDA GPU-s per question (sequential) | latency per question", ""]
    for t, m in metrics["tasks"].items():
        a = m["always_opus"]
        L += [f"## {t}", "", f"Always Opus: {100*a['accuracy']:.1f}%, ${a['usd_per_1k']:.2f} per 1k, {a['latency_s']:.1f} s. Best of 8 = {m['best_of_8_gpu_s']:.1f} GPU-s.", ""]
        for objective, title in (("match", "Within 1 point of Opus, cheapest"), ("budget30", "At most 30% to Opus, most accurate")):
            L += [f"### {title}", "", "| system | acc | to Opus | $ / 1k | saved | GPU-s | latency | $ vs R2 [95% CI] | acc vs R2 |", "|---|---:|---:|---:|---:|---:|---:|---|---|"]
            for tag, r in m["objectives"][objective].items():
                v = r.get("vs_R2")
                L.append(f"| {tag} | {100*r['accuracy']:.1f}% | {100*r['escalation']:.1f}% | {r['usd_per_1k']:.2f} | {100*(1 - r['usd_per_1k']/a['usd_per_1k']):.0f}% | "
                         f"{r['gpu_s']:.1f} | {r['latency_s']:.1f} s | {ci(v['usd_per_1k']) if v else '—'} | {ci(v['accuracy_pts']) if v else '—'} |")
            L.append("")
            for tag, r in m["objectives"][objective].items():
                L.append(f"- {tag}: " + "; ".join(f"fold {f}: {c['policy']}, select {c['selection']}, gate {c['gate']} < {c['tau']}" for f, c in r["chosen"].items()))
            L.append("")
    return "\n".join(L)


def main():
    protocol = json.loads((ROOT / "configs/routing/routing-protocol-v1.json").read_text())
    out = new_run(ROOT / "artifacts/runs", "routing-money")
    metrics, private = {"split": "development", "strong": RP.STRONG, "tasks": {}}, {}
    for t in TASKS:
        metrics["tasks"][t], private[t] = analyze_task(t, protocol)
        print(t, "done", file=sys.stderr)
    write_json(out / "metrics.json", metrics)
    (out / "summary.md").write_text(markdown(metrics))
    (out / "evaluation_private").mkdir(exist_ok=True)
    with (out / "evaluation_private" / "outcomes.jsonl").open("w") as f:
        for t, d in private.items():
            for k, outs in d.items():
                for o in outs:
                    f.write(json.dumps({"task": t, "arm": k, **o}) + "\n")
    write_json(out / "manifest.json", {"script": "scripts/routing_money.py",
                                       "inputs": "Week 5 caches + pools/labels (answer keys), dev-sources-v1.json (Opus), routing-protocol-v1.json"})
    print(out)


if __name__ == "__main__":
    main()

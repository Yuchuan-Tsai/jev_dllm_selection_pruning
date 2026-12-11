"""Three-tier cascade vs two-tier routing (offline; no API calls).

  weak (GPT-6 Luna) -> Jev -> mid (DeepSeek Flash) -> Jev -> strong (Opus 5.5)

Every question gets the weak answer and its Jev score; if p1 < tau1 the mid model answers and is
scored by Jev; if p2 < tau2 the strong model answers. Costs add up along the path (token bills
at list price, Jev at the protocol price), latency is serial. Both answers and Jev scores already
exist from the Week 5 hosted extension; the strong answers are the strong-probe development run.

Thresholds are chosen by the same 2-fold cross-fitting as the two-tier analysis: on one fold,
the cheapest (tau1, tau2) whose accuracy reaches always-strong accuracy - 1 point (`match`), or
with at most 30% of questions reaching the strong model (`budget`), applied to the other fold.

    python3 scripts/routing_cascade.py --weak-sources B_CONFIG --mid-sources FLASH_CONFIG --strong claude-opus-5-5
"""
import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jev_dllm.experiments import routing as R  # noqa: E402
from jev_dllm.experiments.selection import new_run, write_json  # noqa: E402


def first(weak: dict) -> dict:
    return {qid: pool[0] for qid, pool in weak.items()}


def path(qid, w, m, s, t1, t2) -> dict:
    a, b, c = w[qid], m[qid], s[qid]
    out = {"usd": a.usd + a.jev_usd, "latency": (a.wall_s or 0.0) + a.jev_s, "tier": 1, "ok": a.correct}
    if a.jev < t1:
        out.update(usd=out["usd"] + b.usd + b.jev_usd, latency=out["latency"] + (b.wall_s or 0.0) + b.jev_s,
                   tier=2, ok=b.correct)
        if b.jev < t2:
            out.update(usd=out["usd"] + c.usd, latency=out["latency"] + c.latency_s, tier=3, ok=c.correct)
    return out


def two_tier(qid, w, s, t1) -> dict:
    a, c = w[qid], s[qid]
    out = {"usd": a.usd + a.jev_usd, "latency": (a.wall_s or 0.0) + a.jev_s, "tier": 1, "ok": a.correct}
    if a.jev < t1:
        out.update(usd=out["usd"] + c.usd, latency=out["latency"] + c.latency_s, tier=3, ok=c.correct)
    return out


def summary(outs: list[dict]) -> dict:
    n = len(outs)
    return {"questions": n, "accuracy": sum(o["ok"] for o in outs) / n, "usd_per_question": sum(o["usd"] for o in outs) / n,
            "latency_s_per_question": sum(o["latency"] for o in outs) / n,
            "share_reaching_mid": sum(o["tier"] >= 2 for o in outs) / n, "share_reaching_strong": sum(o["tier"] == 3 for o in outs) / n}


def grid(values) -> list[float]:
    return [-math.inf, *sorted(set(values)), math.inf]


def choose(qids, w, m, s, rule, target, three=True):
    t1s = grid(w[q].jev for q in qids)
    t2s = grid(m[q].jev for q in qids) if three else [math.inf]
    best = None
    for t1 in t1s:
        for t2 in t2s:
            outs = [path(q, w, m, s, t1, t2) if three else two_tier(q, w, s, t1) for q in qids]
            r = summary(outs)
            feasible = r["accuracy"] >= target - 1e-9 if rule == "match" else r["share_reaching_strong"] <= 0.30 + 1e-9
            key = (not feasible, r["usd_per_question"] if rule == "match" else -r["accuracy"], r["usd_per_question"])
            if best is None or key < best[0]:
                best = (key, t1, t2)
    return best[1], best[2]


def crossfit(qids, w, m, s, rule, three=True):
    outs, taus = [], {}
    for fold in range(R.FOLDS):
        train = [q for q in qids if R.fold_of(q) != fold]
        test = [q for q in qids if R.fold_of(q) == fold]
        target = sum(s[q].correct for q in train) / len(train) - 0.01
        t1, t2 = choose(train, w, m, s, rule, target, three)
        taus[str(fold)] = [R.json_number(t1), R.json_number(t2)]
        outs += [path(q, w, m, s, t1, t2) if three else two_tier(q, w, s, t1) for q in test]
    return {"fold_taus": taus, **summary(outs)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--weak-sources", required=True)
    p.add_argument("--mid-sources", required=True)
    p.add_argument("--strong", default="claude-opus-5-5")
    a = p.parse_args()
    protocol, _ = R.load_config(ROOT, R.PROTOCOL)
    wsrc, _ = R.load_config(ROOT, a.weak_sources)
    msrc, _ = R.load_config(ROOT, a.mid_sources)
    out = new_run(ROOT / "artifacts/runs", "routing-cascade")
    result, lines = {}, ["# Three-tier cascade vs two-tier routing (development data)", "",
                         f"weak `{wsrc['tasks']['gsm8k']['weak']['price']}` → Jev → mid `{msrc['tasks']['gsm8k']['weak']['price']}` "
                         f"→ Jev → strong `{a.strong}`. Cross-fitted (2 folds). $ = token bills at list price plus Jev; "
                         "latency is serial along each question's path.", "",
                         "| Task | Pipeline | Rule | Accuracy | $ per 1,000 | Saved vs strong only | Latency s/q | Reach mid | Reach strong |",
                         "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for task in wsrc["tasks"]:
        w, _ = R.load_weak(ROOT, wsrc["tasks"][task]["weak"], protocol)
        m, _ = R.load_weak(ROOT, msrc["tasks"][task]["weak"], protocol)
        s, _ = R.load_strong(ROOT, wsrc["tasks"][task]["strong"][a.strong], protocol, None)
        w, m = first(w), first(m)
        qids = sorted(set(w) & set(m) & set(s))
        strong_only = {"accuracy": sum(s[q].correct for q in qids) / len(qids),
                       "usd_per_question": sum(s[q].usd for q in qids) / len(qids),
                       "latency_s_per_question": sum(s[q].latency_s for q in qids) / len(qids)}
        rows = {"strong only": strong_only}
        for rule in ("match", "budget"):
            rows[f"two-tier {rule}"] = crossfit(qids, w, m, s, rule, three=False)
            rows[f"three-tier {rule}"] = crossfit(qids, w, m, s, rule, three=True)
        result[task] = rows
        for name, r in rows.items():
            pipe, _, rule = name.partition(" ") if name != "strong only" else ("strong only", "", "")
            pipe = {"two-tier": "Luna → Opus", "three-tier": "Luna → Flash → Opus"}.get(pipe.split(" ")[0], "Opus only")
            rule = name.split(" ")[-1] if name != "strong only" else "—"
            saved = 1 - r["usd_per_question"] / strong_only["usd_per_question"]
            lines.append(f"| {task} | {pipe} | {rule} | {r['accuracy']:.1%} | {1000 * r['usd_per_question']:.3f} | {saved:+.0%} | "
                         f"{r['latency_s_per_question']:.2f} | {R._pct(r.get('share_reaching_mid')) if 'three' in name else '—'} | "
                         f"{R._pct(r.get('share_reaching_strong', 1.0))} |")
    lines += ["", "match: cheapest thresholds reaching always-strong accuracy − 1 point on the other fold; "
              "budget: best accuracy with at most 30% reaching the strong model.", ""]
    (out / "summary.md").write_text("\n".join(lines))
    write_json(out / "summary.json", {"weak_sources": a.weak_sources, "mid_sources": a.mid_sources, "strong": a.strong,
                                      "results": result, "api_calls": 0})
    print(json.dumps({"status": "complete", "directory": str(out), "api_calls": 0}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

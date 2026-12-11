"""Line A with pruning as early escalation (offline; no API calls, no GPU).

Pipeline (N = 2, 3, 4, 6 or 8 LLaDA trajectories, Week 5 records, 200 development questions per task):

  1. LLaDA writes N trajectories up to checkpoint block b.
  2. Jev scores the N partial drafts (fully predicted or raw presentation).
     Pool score = max or mean of the N draft scores, optionally plus agreement of the
     drafts' provisional answers (GSM8K/MATH only).
  3. If the pool score < tau_early: stop all N trajectories and send the question to Opus now.
  4. Otherwise finish the N trajectories, select an answer (highest Jev or Jev-weighted vote),
     and apply the final gate (Jev, or Jev + agreement of the finished answers): score < tau_final
     goes to Opus, otherwise LLaDA's answer is delivered.

tau_early = -inf is the same pipeline without early stopping (scripts/routing_money.py).
Question: at the same Opus bill and accuracy, how much LLaDA time does early stopping save?
Everything (b, signal, thresholds, selection, gate) is chosen on one fold and applied to the other.

    python3 scripts/pruning_strategies.py cache   # once
    python3 scripts/routing_early_stop.py         # writes artifacts/runs/routing-early-stop-*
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
import routing_pruning as RP  # noqa: E402
import routing_money as RM  # noqa: E402

TASKS = ("gsm8k", "math", "mbpp")
POOLS = (2, 3, 4, 6, 8)
SIGNALS = ("max_fp", "mean_fp", "max_raw", "mean_raw", "mean_fp+agree")
SELECTIONS = ("jev", "wvote")
FINAL_GATES = ("jev", "jev+0.5agree", "jev+1agree")
EARLY_Q, FINAL_Q = 20, 40
MONEY_SLACK = 1.05   # time objective: Opus bill may exceed the no-early-stop pipeline by at most 5% (fitting fold)


def quantile_taus(values, q):
    vals = sorted(v for v in values if math.isfinite(v))
    if not vals:
        return [-math.inf, math.inf]
    picks = {vals[min(len(vals) - 1, round(i * (len(vals) - 1) / q))] for i in range(q + 1)}
    return sorted({-math.inf, math.inf, *picks, *[math.nextafter(v, math.inf) for v in picks]})


def pool_signal(q, raw_rows, n, b, sig, task):
    per = q["cp"][b][:n]
    key = "jev_raw" if sig.endswith("raw") else "jev_fp"
    vals = [p[key] for p in per]
    base = max(vals) if sig.startswith("max") else sum(vals) / n
    if sig == "mean_fp+agree":
        ans = [P.provisional_answer(task, raw_rows[i]["checkpoints"][str(b)]["predicted_text"]) for i in range(n)]
        counts = {}
        for a in ans:
            if a is not None:
                counts[a] = counts.get(a, 0) + 1
        base += (max(counts.values()) / n) if counts else 0.0
    return base


def analyze_task(task, protocol):
    qs = P.prepare(task)
    raw = json.loads((P.CACHE / f"{task}.json").read_text())["questions"]
    strong, jev_usd, jev_s = RP.load_strong(task, protocol)
    keys = RM.answer_keys(task)
    keys_by_q = {qid: [keys.get(r["candidate_id"]) for r in rows] for qid, rows in raw.items()}
    base_gpu = sum(sum(r["gpu"] for r in q["full"][:8]) for q in qs) / len(qs)
    folds = {f: [q["fold"] != f for q in qs] for f in range(R.FOLDS)}
    target = {f: sum(strong[q["qid"]].correct for q in qs if q["fold"] != f) / sum(q["fold"] != f for q in qs)
              - protocol["accuracy_loss_tolerance"] for f in folds}
    signals = [s for s in SIGNALS if not (s.endswith("agree") and task == "mbpp")]
    S_ok = [strong[q["qid"]].correct for q in qs]
    S_usd = [strong[q["qid"]].usd for q in qs]
    fold_of = [q["fold"] for q in qs]
    n_train = {f: sum(folds[f]) for f in folds}

    def outcomes(c):
        stopped, fin, stop_gpu, full_gpu, partial, n = c["_ref"]
        outs = []
        for i, q in enumerate(qs):
            s = strong[q["qid"]]
            if stopped[i]:
                outs.append({"qid": q["qid"], "fold": q["fold"], "ok": s.correct, "escalated": True, "early": True,
                             "gpu": stop_gpu[i], "usd": partial * jev_usd + s.usd, "latency": stop_gpu[i] + jev_s + s.latency_s})
            else:
                esc = fin[i][0] < c["tau_final"]
                outs.append({"qid": q["qid"], "fold": q["fold"], "ok": s.correct if esc else fin[i][1], "escalated": esc, "early": False,
                             "gpu": full_gpu[i], "usd": (partial + n) * jev_usd + (s.usd if esc else 0.0),
                             "latency": full_gpu[i] + (jev_s if partial else 0.0) + jev_s + (s.latency_s if esc else 0.0)})
        return outs

    cands = []
    for n in POOLS:
        finals = {}
        for sel in SELECTIONS:
            dl = [RM.deliver(q["full"], keys_by_q[q["qid"]], list(range(n)), sel) for q in qs]
            for gate in FINAL_GATES:
                finals[(sel, gate)] = [(sc[gate], bool(q["full"][pick]["correct"])) for q, (pick, sc) in zip(qs, dl)]
        full_gpu = [sum(r["gpu"] for r in q["full"][:n]) for q in qs]
        stops = [(None, None)] + [(b, s) for b in qs[0]["blocks"] for s in signals]
        for b, sig in stops:
            if b is None:
                ps, stop_gpu, partial, taus_e = [math.inf] * len(qs), [0.0] * len(qs), 0, [-math.inf]
            else:
                ps = [pool_signal(q, raw[q["qid"]], n, b, sig, task) for q in qs]
                kind = "raw" if sig.endswith("raw") else "pred"
                stop_gpu = [sum(q["cp"][b][i][f"{kind}_gpu"] for i in range(n)) for q in qs]
                partial = n
                taus_e = [t for t in quantile_taus(ps, EARLY_Q) if math.isfinite(t)]
            for te in taus_e:
                stopped = [p < te for p in ps]
                for (sel, gate), fin in finals.items():
                    for tf in quantile_taus([x for x, _ in fin], FINAL_Q):
                        acc = {0: 0, 1: 0}; usd = {0: 0.0, 1: 0.0}; gpu = {0: 0.0, 1: 0.0}
                        for i in range(len(qs)):
                            f = 1 - fold_of[i]          # question i is in the fitting set of fold f
                            if stopped[i]:
                                acc[f] += S_ok[i]; usd[f] += partial * jev_usd + S_usd[i]; gpu[f] += stop_gpu[i]
                            else:
                                esc = fin[i][0] < tf
                                acc[f] += S_ok[i] if esc else fin[i][1]
                                usd[f] += (partial + n) * jev_usd + (S_usd[i] if esc else 0.0); gpu[f] += full_gpu[i]
                        tr = {f: {"accuracy": acc[f] / n_train[f], "usd_per_1k": 1000 * usd[f] / n_train[f], "gpu_s": gpu[f] / n_train[f]} for f in folds}
                        cands.append({"n": n, "block": b, "signal": sig, "tau_early": te, "selection": sel, "gate": gate,
                                      "tau_final": tf, "early_stop": b is not None, "train": tr,
                                      "_ref": (stopped, fin, stop_gpu, full_gpu, partial, n)})
    res = {"task": task, "best_of_8_gpu_s": base_gpu, "candidates": len(cands), "pools": {}}
    private = {}
    for n in POOLS:
        rows = {}
        for name, keep in (("no early stop", lambda c: not c["early_stop"]), ("early stop", lambda c: c["early_stop"])):
            for objective in ("money", "time"):
                chosen, outs = {}, {}
                for f in folds:
                    pool = [c for c in cands if c["n"] == n and keep(c) and c["train"][f]["accuracy"] + 1e-12 >= target[f]]
                    if objective == "time":
                        ref = min((c for c in cands if c["n"] == n and not c["early_stop"] and c["train"][f]["accuracy"] + 1e-12 >= target[f]),
                                  key=lambda c: (c["train"][f]["usd_per_1k"], c["train"][f]["gpu_s"]), default=None)
                        if ref is None:
                            break
                        pool = [c for c in pool if c["train"][f]["usd_per_1k"] <= ref["train"][f]["usd_per_1k"] * MONEY_SLACK + 1e-12]
                        key = lambda c: (c["train"][f]["gpu_s"], c["train"][f]["usd_per_1k"])
                    else:
                        key = lambda c: (c["train"][f]["usd_per_1k"], c["train"][f]["gpu_s"])
                    if not pool:
                        break
                    best = min(pool, key=key)
                    chosen[f] = {k: (R.tau_to_json(best[k]) if k.startswith("tau") else best[k])
                                 for k in ("block", "signal", "tau_early", "selection", "gate", "tau_final")}
                    outs.update({o["qid"]: o for o in outcomes(best) if o["fold"] == f})
                if len(chosen) < len(folds):
                    continue
                o = [outs[q["qid"]] for q in qs]
                s = RM.summ(o, base_gpu)
                s["early_stop_share"] = sum(x["early"] for x in o) / len(o)
                rows[f"{name}, {objective}"] = {"chosen": chosen, **s}
                private[f"N={n}|{name}|{objective}"] = o
        for objective in ("money", "time"):
            a, b = private.get(f"N={n}|early stop|{objective}"), private.get(f"N={n}|no early stop|money")
            if a and b:
                rows[f"early stop, {objective}"]["vs_no_early_stop"] = {
                    "gpu_s": R.bootstrap_mean([x["gpu"] - y["gpu"] for x, y in zip(a, b)], R.SEED),
                    "usd_per_1k": R.bootstrap_mean([1000 * (x["usd"] - y["usd"]) for x, y in zip(a, b)], R.SEED),
                    "accuracy_pts": R.bootstrap_mean([100 * (x["ok"] - y["ok"]) for x, y in zip(a, b)], R.SEED)}
        res["pools"][str(n)] = rows
    return res, private


def ci(d):
    lo, hi = d["bootstrap_95_percent_interval"]
    return f"{d['mean_difference']:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def markdown(metrics):
    L = ["# Line A: early escalation of hopeless pools (development, cross-fitted)", "",
         "Columns: accuracy | sent to Opus | stopped early | $ per 1,000 q (Opus + Jev; LLaDA free) | LLaDA GPU-s per question | latency. "
         "Objectives: money = within 1 point of Opus, fewest dollars; time = within 1 point of Opus and at most 5% more dollars than the no-early-stop pipeline, least LLaDA time.", ""]
    for t, m in metrics["tasks"].items():
        L += [f"## {t} (best of 8 = {m['best_of_8_gpu_s']:.1f} GPU-s)", ""]
        for n, rows in m["pools"].items():
            L += [f"### N = {n}", "", "| pipeline | acc | to Opus | stopped early | $ / 1k | GPU-s | latency | GPU-s vs no early stop | $ vs no early stop | acc vs no early stop |",
                  "|---|---:|---:|---:|---:|---:|---:|---|---|---|"]
            for tag, r in rows.items():
                v = r.get("vs_no_early_stop")
                L.append(f"| {tag} | {100*r['accuracy']:.1f}% | {100*r['escalation']:.1f}% | {100*r['early_stop_share']:.1f}% | {r['usd_per_1k']:.2f} | {r['gpu_s']:.1f} | {r['latency_s']:.1f} s | "
                         + (f"{ci(v['gpu_s'])} | {ci(v['usd_per_1k'])} | {ci(v['accuracy_pts'])} |" if v else "— | — | — |"))
            L.append("")
            for tag, r in rows.items():
                L.append(f"- {tag}: " + "; ".join(f"fold {f}: {json.dumps(c)}" for f, c in r["chosen"].items()))
            L.append("")
    return "\n".join(L)


def main():
    protocol = json.loads((ROOT / "configs/routing/routing-protocol-v1.json").read_text())
    out = new_run(ROOT / "artifacts/runs", "routing-early-stop")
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
    write_json(out / "manifest.json", {"script": "scripts/routing_early_stop.py",
                                       "inputs": "Week 5 caches and pools/labels, dev-sources-v1.json (Opus), routing-protocol-v1.json"})
    print(out)


if __name__ == "__main__":
    main()

# Offline check on the Week 5 caches (run: PYTHONPATH=src python3 scripts/pruning_check_adaptive.py; needs pruning_strategies.py cache).
# Results are summarized in the final report, section 4.4.
import json, sys, random
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from jev_dllm.experiments import routing as R
import pruning_strategies as P

def run(q, b, tau, n_hard, sig):
    c0 = q["full"][0]
    p = q["cp"][b][0][sig] if b else None
    if p is not None and p >= tau:          # easy: finish only the first trajectory
        return c0["correct"], c0["gpu"]
    rows = q["full"][:n_hard]              # hard: finish n_hard trajectories, Jev selects
    best = max(range(len(rows)), key=lambda i: (rows[i]["final_jev"], -i))
    return rows[best]["correct"], sum(r["gpu"] for r in rows)

for task in ("gsm8k", "math", "mbpp"):
    qs = P.prepare(task)
    blocks = qs[0]["blocks"]
    base = sum(sum(r["gpu"] for r in q["full"][:8]) for q in qs)
    pols = [(b, t, n, s) for b in blocks for t in [0.3,0.4,0.5,0.6,0.7,0.8,0.9] for n in range(2, 17) for s in ("jev_fp","jev_raw")]
    res = {}
    for pol in pols:
        res[pol] = [run(q, *pol) for q in qs]
    comp = {n: [run(q, None, 2, n, "jev_fp") for q in qs] for n in range(1, 17)}
    def summ(outs, mask): 
        o = [x for x, m in zip(outs, mask) if m]
        return sum(c for c, _ in o)/len(o), sum(g for _, g in o)/ (base * len(o)/len(qs))
    print(f"== {task}: complete N acc/GPU share: " + ", ".join(f"N={n} {100*summ(comp[n],[1]*len(qs))[0]:.1f}/{100*summ(comp[n],[1]*len(qs))[1]:.0f}%" for n in (1,2,3,4,6,8,16)))
    for cap in (0.25, 0.375, 0.5, 0.75, 1.0):
        chosen, outs = {}, {}
        for f in (0, 1):
            tr = [q["fold"] != f for q in qs]
            ok = [(summ(res[p], tr)[0], -summ(res[p], tr)[1], p) for p in pols if summ(res[p], tr)[1] <= cap + 1e-9]
            if not ok: break
            best = max(ok)[2]; chosen[f] = best
            for i, q in enumerate(qs):
                if q["fold"] == f: outs[i] = res[best][i]
        if len(chosen) < 2: print(f"  cap {cap:.0%}: infeasible"); continue
        o = [outs[i] for i in range(len(qs))]
        acc, g = summ(o, [1]*len(qs))
        # best complete N within cap
        cn = max([n for n in comp if summ(comp[n],[1]*len(qs))[1] <= cap + 1e-9], default=None)
        ca = summ(comp[cn],[1]*len(qs))[0] if cn else None
        d = R.bootstrap_mean([100*(float(a[0]) - float(b[0])) for a, b in zip(o, comp[cn])], R.SEED) if cn else None
        easy = sum(1 for i,q in enumerate(qs) if q["cp"][chosen[q['fold']][0]][0][chosen[q['fold']][3]] >= chosen[q['fold']][1]) / len(qs)
        print(f"  cap {cap:.0%}: adaptive {100*acc:.1f}% at {100*g:.0f}% GPU (easy share {100*easy:.0f}%) vs complete N={cn} {100*ca:.1f}% | diff {d['mean_difference']:+.1f} [{d['bootstrap_95_percent_interval'][0]:+.1f}, {d['bootstrap_95_percent_interval'][1]:+.1f}] | {chosen}")

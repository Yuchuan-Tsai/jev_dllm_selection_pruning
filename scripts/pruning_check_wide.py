# Offline check on the Week 5 caches (run: PYTHONPATH=src python3 scripts/pruning_check_wide.py; needs pruning_strategies.py cache).
# Results are summarized in the final report, section 4.4.
import json, sys, math
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from jev_dllm.experiments import routing as R
import pruning_strategies as P

def feats(r, b):
    cf, cp = r["commit_forward"][:b*32], r["commit_probability"][:b*32]
    return {"conf": sum(math.log(max(p,1e-12)) for p in cp)/len(cp), "fewfwd": -max(cf), "nfe_b": max(cf)}

for task in ("gsm8k", "math", "mbpp"):
    d = json.load(open(f"artifacts/cache/pruning-strategies/{task}.json"))["questions"]
    qids = sorted(d); fold = {q: R.fold_of(q) for q in qids}
    gpf = {}  # GPU per forward per trajectory
    base = sum(sum(r["gpu"] for r in d[q][:8]) for q in qids)
    B = d[qids[0]][0]["checkpoints"][next(iter(d[qids[0]][0]["checkpoints"]))]["total_blocks"]
    def complete(q, n):
        rs = d[q][:n]; i = max(range(n), key=lambda i: (rs[i]["final_jev"], -i))
        return rs[i]["correct"], sum(r["gpu"] for r in rs)
    def pruned(q, M, b, K, sig):
        rs = d[q][:M]
        f = [feats(r, b) for r in rs]
        order = sorted(range(M), key=lambda i: (-f[i][sig], i))
        keep = order[:K]
        g = sum(rs[i]["gpu"] * f[i]["nfe_b"] / rs[i]["nfe"] for i in order[K:]) + sum(rs[i]["gpu"] for i in keep)
        j = max(keep, key=lambda i: (rs[i]["final_jev"], -i))
        return rs[j]["correct"], g
    comp = {n: [complete(q, n) for q in qids] for n in range(1, 17)}
    pols = [(M, b, K, s) for M in (12, 16) for b in range(1, B//2 + 1) for K in range(2, M) for s in ("conf", "fewfwd")]
    res = {p: [pruned(q, *p) for q in qids] for p in pols}
    tot = lambda o, m=None: (sum(c for (c, g), q in zip(o, qids) if m is None or m(q)) / sum(1 for q in qids if m is None or m(q)),
                             sum(g for (c, g), q in zip(o, qids) if m is None or m(q)) / (base * sum(1 for q in qids if m is None or m(q)) / len(qids)))
    print(f"== {task}: complete " + ", ".join(f"N={n} {100*tot(comp[n])[0]:.1f}%/{100*tot(comp[n])[1]:.0f}%" for n in (4,6,8,10,12,16)))
    for cap in (0.75, 1.0, 1.25, 1.5):
        outs, ch = {}, {}
        for f in (0, 1):
            m = lambda q: fold[q] != f
            cands = [(tot(res[p], m)[0], -tot(res[p], m)[1], p) for p in pols if tot(res[p], m)[1] <= cap]
            best = max(cands)[2]; ch[f] = best
            for i, q in enumerate(qids):
                if fold[q] == f: outs[i] = res[best][i]
        o = [outs[i] for i in range(len(qids))]
        acc, g = tot(o)
        cn = max(n for n in comp if tot(comp[n])[1] <= g + 1e-9)
        dd = R.bootstrap_mean([100*(float(a[0]) - float(b[0])) for a, b in zip(o, comp[cn])], R.SEED)
        print(f"  cap {cap:.0%}: prune-from-wide {100*acc:.1f}% at {100*g:.0f}% vs complete N={cn} {100*tot(comp[cn])[0]:.1f}% at {100*tot(comp[cn])[1]:.0f}% | {dd['mean_difference']:+.1f} [{dd['bootstrap_95_percent_interval'][0]:+.1f}, {dd['bootstrap_95_percent_interval'][1]:+.1f}] | {ch}")

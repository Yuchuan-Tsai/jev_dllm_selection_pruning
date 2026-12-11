# Offline check on the Week 5 caches (run: PYTHONPATH=src python3 scripts/pruning_check_signal_by_block.py; needs pruning_strategies.py cache).
# Results are summarized in the final report, section 4.4.
import json, math, sys
sys.path.insert(0, "src")
from jev_dllm.experiments.routing import auroc
for task in ("gsm8k", "math", "mbpp"):
    d = json.load(open(f"artifacts/cache/pruning-strategies/{task}.json"))["questions"]
    rows = [r for q in d.values() for r in q]
    B = rows[0]["checkpoints"][next(iter(rows[0]["checkpoints"]))]["total_blocks"]
    y = [r["correct"] for r in rows]
    print(f"== {task}: {len(rows)} trajectories, {B} blocks, acc {sum(y)/len(y):.3f}")
    for b in [1, 2, 3, 4, 6, 8, 12, 16]:
        if b > B: continue
        share, conf, minp, low, nfe = [], [], [], [], []
        for r in rows:
            cf, cp = r["commit_forward"][:b*32], r["commit_probability"][:b*32]
            n = max(cf)
            share.append(n / r["nfe"]); nfe.append(-n)
            conf.append(sum(math.log(max(p,1e-12)) for p in cp)/len(cp))
            minp.append(min(cp)); low.append(-sum(p < 0.9 for p in cp))
        jev = ""
        if str(b) in rows[0]["checkpoints"]:
            sub = [r for r in rows if "jev_fp" in r["checkpoints"][str(b)]]
            jev = f"  Jev(fp) {auroc([r['checkpoints'][str(b)]['jev_fp'] for r in sub], [r['correct'] for r in sub]):.3f}"
        print(f" block {b:2d}: spent {100*sum(share)/len(share):4.1f}% | AUROC conf {auroc(conf,y):.3f} min-p {auroc(minp,y):.3f} low-count {auroc(low,y):.3f} fewer-forwards {auroc(nfe,y):.3f}{jev}")
    # within the first block, after k forwards
    for k in (4, 8, 16):
        conf, share = [], []
        for r in rows:
            cp = [p for p, f in zip(r["commit_probability"], r["commit_forward"]) if f <= k]
            conf.append(sum(math.log(max(p,1e-12)) for p in cp)/len(cp) if cp else 0.0); share.append(min(k, r["nfe"]) / r["nfe"])
        print(f" after {k:2d} forwards: spent {100*sum(share)/len(share):4.1f}% | AUROC conf {auroc(conf,y):.3f}")

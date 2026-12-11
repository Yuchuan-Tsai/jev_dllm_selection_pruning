# Offline check on the Week 5 caches (run: PYTHONPATH=src python3 scripts/pruning_check_within_vs_across.py; needs pruning_strategies.py cache).
# Results are summarized in the final report, section 4.4.
import json, sys
from pathlib import Path
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from jev_dllm.experiments.routing import auroc
from jev_dllm.experiments import routing as R
import routing_pruning as RP
import pruning_strategies as P
for task in ("gsm8k", "math", "mbpp"):
    d = json.load(open(f"artifacts/cache/pruning-strategies/{task}.json"))["questions"]
    blocks = sorted(int(b) for b in next(iter(d.values()))[0]["checkpoints"])
    out = []
    for b in blocks:
        within = []
        for q in d.values():
            rs = q[:8]; y = [r["correct"] for r in rs]
            if 0 < sum(y) < 8:
                within.append(auroc([r["checkpoints"][str(b)]["jev_fp"] for r in rs], y))
        c0 = [q[0] for q in d.values()]
        across = auroc([r["checkpoints"][str(b)]["jev_fp"] for r in c0], [r["correct"] for r in c0])
        out.append(f"b{b}: within-question {sum(within)/len(within):.3f} (n={len(within)}), across questions (c00) {across:.3f}")
    print(task, " | ".join(out))
protocol = json.loads(Path("configs/routing/routing-protocol-v1.json").read_text())
for task in ("gsm8k", "math", "mbpp"):
    qs = P.prepare(task)
    strong, ju, js = RP.load_strong(task, protocol)
    weak = {q["qid"]: [R.WeakCandidate(candidate_id=f"{q['qid']}/c00", correct=bool(q["full"][0]["correct"]),
            jev=q["full"][0]["final_jev"], gpu_s=q["full"][0]["gpu"], jev_usd=ju, jev_s=js)] for q in qs}
    data = R.TaskData(task=task, questions=sorted(weak), weak=weak, strong={RP.STRONG: strong})
    cps = R.load_checkpoints(Path("."), RP.CHECKPOINTS[task], protocol)
    m, _ = R.early_exit_task(data, cps, protocol)
    o = m["strong"][RP.STRONG]["objectives"]["match_gpu"]
    r1, r3 = o["r1_crossfit"], o["r3_crossfit"]
    a = m["strong"][RP.STRONG]["always_strong"]
    g = o["r3_minus_r1_gpu_s"]
    acc = o["r3_vs_r1_accuracy"]
    print(f"{task} time-objective: Opus {100*a['accuracy']:.1f}% {a['latency_s_per_question']:.2f}s | R1 {100*r1['accuracy']:.1f}% esc {100*r1['escalation_rate']:.0f}% gpu {r1['gpu_s_per_question']:.2f} lat {r1['latency_s_per_question']:.2f}s ${1000*r1['usd_per_question']:.2f} | R3 {100*r3['accuracy']:.1f}% esc {100*r3['escalation_rate']:.0f}% gpu {r3['gpu_s_per_question']:.2f} lat {r3['latency_s_per_question']:.2f}s ${1000*r3['usd_per_question']:.2f} exit {100*r3['exit_share']:.0f}% early {100*r3['early_escalate_share']:.0f}% | dGPU {g['mean_difference']:+.2f} [{g['bootstrap_95_percent_interval'][0]:+.2f},{g['bootstrap_95_percent_interval'][1]:+.2f}] dAcc {100*acc['accuracy_difference']:+.1f} [{100*acc['bootstrap_95_percent_interval'][0]:+.1f},{100*acc['bootstrap_95_percent_interval'][1]:+.1f}] policy {o['crossfit_choices']}")

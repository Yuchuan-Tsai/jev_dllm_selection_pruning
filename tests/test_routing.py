"""Jev-gated routing: selection, threshold arithmetic, costs, statistics, early exit and the
analyze -> freeze -> apply workflow on synthetic fixtures; offline, no API, no GPU."""
from itertools import combinations
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from jev_dllm.experiments import routing as rt

PROTOCOL = {
    "jev_price": "jev", "accuracy_loss_tolerance": 0.01, "budget_escalation_rate": 0.30,
    "price_multiples": [1, 10],
    "usd_per_million_tokens": {"jev": {"input": 1.0, "output": 0.0}, "strong": {"input": 2.0, "output": 4.0}},
    "systems": ["jev@1", "jev@2", "confidence@1", "consistency@2", "oracle@1"],
}


def cand(qid, i, ok, jev=None, conf=None, gpu=1.0, jev_usd=0.0, jev_s=0.0, key=None):
    return rt.WeakCandidate(f"{qid}/c{i:02}", ok, jev, conf, gpu, jev_usd, jev_s, key)


def task(weak_ok, jev, strong_ok, strong_usd=None, conf=None):
    """One candidate per question unless lists of lists are given."""
    qids = [f"q{i:02}" for i in range(len(weak_ok))]
    weak, strong = {}, {}
    for i, q in enumerate(qids):
        oks = weak_ok[i] if isinstance(weak_ok[i], list) else [weak_ok[i]]
        ps = jev[i] if isinstance(jev[i], list) else [jev[i]]
        weak[q] = [cand(q, j, oks[j], ps[j], None if conf is None else conf[i], jev_usd=0.1, jev_s=0.2)
                   for j in range(len(oks))]
        strong[q] = rt.StrongAnswer(strong_ok[i], 1.0 if strong_usd is None else strong_usd[i], gpu_s=2.0, latency_s=2.0)
    return rt.TaskData("gsm8k", qids, weak, {"strong": strong})


class SelectionTests(unittest.TestCase):
    def test_jev_picks_highest_with_earliest_tie_and_missing_last_and_sums_gate_cost(self):
        q = "q00"
        data = rt.TaskData("t", [q], {q: [cand(q, 0, False, .7, jev_usd=.1, jev_s=.3), cand(q, 1, True, .9, jev_usd=.2, jev_s=.1),
                                          cand(q, 2, False, .9, jev_usd=.3, jev_s=.5), cand(q, 3, True, None)]}, {})
        row = rt.weak_rows(data, "jev@4")[0]
        self.assertEqual(row["candidate_id"], "q00/c01")
        self.assertEqual(row["score"], .9)
        self.assertAlmostEqual(row["gate_usd"], .6)
        self.assertEqual(row["gate_s"], .5)          # concurrent requests: the slowest one
        self.assertEqual(row["weak_gpu_s"], 4.0)     # every generated sample is paid for

    def test_consistency_delivers_the_largest_group_and_scores_its_share(self):
        q = "q00"
        pool = [cand(q, 0, False, key="5"), cand(q, 1, True, key="7"), cand(q, 2, True, key="7"), cand(q, 3, False, key=None)]
        row = rt.weak_rows(rt.TaskData("t", [q], {q: pool}, {}), "consistency@4")[0]
        self.assertEqual((row["candidate_id"], row["score"], row["gate_usd"]), ("q00/c01", .5, 0.0))

    def test_answer_key_skips_unparseable_and_uses_normalized_math_form(self):
        self.assertEqual(rt.answer_key({"status": "parsed", "extracted": "11"}), "11")
        self.assertEqual(rt.answer_key({"status": "symbolic", "extracted": ["0.5", "1/2"]}), "1/2")
        self.assertIsNone(rt.answer_key({"status": "unparseable", "extracted": None}))
        self.assertIsNone(rt.answer_key({"status": "passed"}))


class RoutingArithmeticTests(unittest.TestCase):
    def setUp(self):
        self.data = task([True, False, True, False, True], [.9, .2, .8, .4, .6], [True, True, False, True, True],
                         strong_usd=[1, 2, 3, 4, 5])
        self.rows = rt.weak_rows(self.data, "jev@1")
        self.strong = self.data.strong["strong"]

    def test_extreme_thresholds_are_weak_only_and_strong_only(self):
        weak = rt.summarize(rt.route(self.rows, self.strong, -math.inf))
        full = rt.summarize(rt.route(self.rows, self.strong, math.inf))
        self.assertEqual((weak["accuracy"], weak["escalation_rate"]), (.6, 0))
        self.assertAlmostEqual(weak["usd_per_question"], .1)          # the Jev gate is always paid
        self.assertEqual((full["accuracy"], full["escalation_rate"]), (.8, 1))
        self.assertAlmostEqual(full["usd_per_question"], .1 + 3.0)
        self.assertEqual(rt.always_strong(self.rows, self.strong)["usd_per_question"], 3.0)  # no gate

    def test_costs_count_strong_only_when_escalated_and_stay_in_separate_units(self):
        outs = rt.route(self.rows, self.strong, .5)    # escalates q01 (.2) and q03 (.4)
        self.assertEqual([o["escalated"] for o in outs], [False, True, False, True, False])
        s = rt.summarize(outs)
        self.assertAlmostEqual(s["usd_per_question"], .1 + (2 + 4) / 5)
        self.assertAlmostEqual(s["gpu_s_per_question"], 1 + 2 * 2 / 5)
        self.assertAlmostEqual(s["latency_s_per_question"], 1 + .2 + 2 * 2 / 5)
        self.assertEqual(s["accuracy"], 1.0)

    def test_curve_is_monotone_in_escalation_and_cost(self):
        points = rt.curve(self.rows, self.strong)
        rates = [p["escalation_rate"] for p in points]
        costs = [p["usd_per_question"] for p in points]
        self.assertEqual(rates, sorted(rates))
        self.assertEqual(costs, sorted(costs))
        self.assertEqual((rates[0], rates[-1]), (0, 1))

    def test_random_expectation_equals_the_average_over_all_subsets(self):
        n = len(self.rows)
        for k in range(n + 1):
            subsets = list(combinations(range(n), k))
            acc = cost = 0.0
            for chosen in subsets:
                outs = [rt.outcome({**r, "gate_usd": 0.0}, self.strong[r["question_id"]], i in chosen)
                        for i, r in enumerate(self.rows)]
                s = rt.summarize(outs)
                acc += s["accuracy"] / len(subsets)
                cost += s["usd_per_question"] / len(subsets)
            exp = rt.random_expectation(self.rows, self.strong, k / n)
            self.assertAlmostEqual(exp["accuracy"], acc)
            self.assertAlmostEqual(exp["usd_per_question"], cost)

    def test_operating_point_rules(self):
        # always-strong accuracy .8, tolerance .01: cheapest point with accuracy >= .79
        tau = rt.choose_tau(self.rows, self.strong, "match", PROTOCOL)
        s = rt.summarize(rt.route(self.rows, self.strong, tau))
        self.assertGreaterEqual(s["accuracy"], .79)
        for t in rt.thresholds(self.rows):
            other = rt.summarize(rt.route(self.rows, self.strong, t))
            if other["accuracy"] >= .79:
                self.assertGreaterEqual(other["usd_per_question"], s["usd_per_question"] - 1e-12)
        tau = rt.choose_tau(self.rows, self.strong, "budget", PROTOCOL)
        self.assertEqual(rt.summarize(rt.route(self.rows, self.strong, tau))["escalation_rate"], .2)

    def test_match_falls_back_to_escalating_everything(self):
        data = task([False, False], [.1, .2], [True, True])
        rows = rt.weak_rows(data, "jev@1")
        self.assertEqual(rt.choose_tau(rows, data.strong["strong"], "match", PROTOCOL), math.inf)

    def test_crossfit_scores_every_question_once_and_is_deterministic(self):
        data = task([i % 3 == 0 for i in range(40)], [i / 40 for i in range(40)], [True] * 40)
        rows = rt.weak_rows(data, "jev@1")
        a = rt.crossfit(rows, data.strong["strong"], "budget", PROTOCOL)
        b = rt.crossfit(rows, data.strong["strong"], "budget", PROTOCOL)
        self.assertEqual([o["question_id"] for o in a["outcomes"]], data.questions)
        self.assertEqual(a["outcomes"], b["outcomes"])
        self.assertEqual(set(a["fold_taus"]), {"0", "1"})

    def test_bootstrap_is_seeded_and_brackets_the_mean(self):
        values = [1, 0, 0, 1, 1, -1, 0, 1]
        a, b = rt.bootstrap_mean(values, 7), rt.bootstrap_mean(values, 7)
        self.assertEqual(a, b)
        lo, hi = a["bootstrap_95_percent_interval"]
        self.assertLessEqual(lo, a["mean_difference"])
        self.assertGreaterEqual(hi, a["mean_difference"])

    def test_price_sensitivity_breakeven_costs_exactly_the_same(self):
        outs = rt.route(self.rows, self.strong, .5)
        ps = rt.price_sensitivity(outs, self.rows, self.strong, [1, 10])
        m = ps["breakeven_strong_price_multiple"]
        gate, esc, full = ps["gate_usd_per_question"], ps["escalated_strong_usd_per_question"], ps["always_strong_usd_per_question"]
        self.assertAlmostEqual((gate + m * esc) / (m * full), 1.0)
        self.assertAlmostEqual(ps["usd_ratio_by_strong_price_multiple"]["10"], (gate + 10 * esc) / (10 * full))

    def test_paired_comparisons_cover_strong_random_and_reference(self):
        data = task([True, False, True, False], [.9, .1, .8, .2], [False, True, False, True], conf=[.1, .9, .2, .8])
        rows = rt.weak_rows(data, "jev@1")
        ref = rt.weak_rows(data, "confidence@1")
        outs = rt.route(rows, data.strong["strong"], .5)
        cmp = rt.compare_point(rows, outs, data.strong["strong"], ref)
        self.assertEqual(cmp["vs_always_strong"]["accuracy_difference"], .5)
        self.assertEqual(cmp["vs_reference_same_count"]["wins"], 4)   # confidence escalates the wrong two
        self.assertGreater(cmp["vs_random_same_rate"]["mean_difference"], 0)


class EarlyExitTests(unittest.TestCase):
    def setUp(self):
        self.data = task([True, False, True], [.9, .2, .3], [True, True, False], strong_usd=[1, 1, 1])
        self.rows = rt.weak_rows(self.data, "jev@1")
        self.strong = self.data.strong["strong"]
        self.cps = {"q00": {4: rt.Checkpoint(4, True, .95, .4, .05)},
                    "q01": {4: rt.Checkpoint(4, False, .05, .4, .05)},
                    "q02": {4: rt.Checkpoint(4, True, .5, .4, .05)}}

    def test_each_question_takes_one_stage_with_its_own_costs(self):
        outs = rt.early_exit(self.rows, self.strong, self.cps, 4, tau_exit=.9, tau_early=.1, tau_final=.5)
        self.assertEqual([o["stage"] for o in outs], ["exit", "early_escalate", "final"])
        exit_, early, final = outs
        self.assertEqual((exit_["ok"], exit_["usd"], exit_["gpu_s"]), (True, .05, .4))
        self.assertEqual((early["ok"], early["gpu_s"]), (True, .4 + 2.0))
        self.assertAlmostEqual(early["usd"], .05 + 1)
        self.assertTrue(final["escalated"])           # final p=.3 < .5
        self.assertAlmostEqual(final["usd"], .05 + .1 + 1)   # checkpoint Jev + final Jev + strong
        self.assertEqual(final["gpu_s"], 1 + 2.0)

    def test_disabled_checkpoint_equals_plain_routing_plus_its_jev_cost(self):
        outs = rt.early_exit(self.rows, self.strong, self.cps, 4, math.inf, -math.inf, .5)
        plain = rt.route(self.rows, self.strong, .5)
        self.assertEqual([o["ok"] for o in outs], [o["ok"] for o in plain])
        self.assertAlmostEqual(rt.summarize(outs)["usd_per_question"], rt.summarize(plain)["usd_per_question"] + .05)
        with self.assertRaises(ValueError):
            rt.early_exit(self.rows, self.strong, self.cps, 4, .2, .5, .5)

    def test_sweep_and_pareto(self):
        points = rt.early_exit_sweep(self.rows, self.strong, self.cps, 4, .5, [.1, .5, .9])
        front = rt.pareto(points)
        self.assertTrue(front)
        costs = [p["usd_per_question"] for p in front]
        accs = [p["accuracy"] for p in front]
        self.assertEqual(costs, sorted(costs))
        self.assertEqual(accs, sorted(accs))
        self.assertEqual(len(set(accs)), len(accs))


class EarlyExitSelectionTests(unittest.TestCase):
    def setUp(self):
        n = 20
        weak_ok = [i % 2 == 0 for i in range(n)]
        self.data = task(weak_ok, [.9 if ok else .2 for ok in weak_ok], [True] * n, strong_usd=[1] * n)
        self.rows = rt.weak_rows(self.data, "jev@1")
        self.strong = self.data.strong["strong"]
        # checkpoint scores separate the questions; drafts are right exactly where the final answer is
        self.cps = {r["question_id"]: {2: rt.Checkpoint(2, r["weak_ok"], .95 if r["weak_ok"] else .05, .3, .1)}
                    for r in self.rows}

    def test_policies_never_put_early_above_exit(self):
        pols = list(rt.policies([2, 4], (.3, .6)))
        self.assertTrue(all(p[2] <= p[1] for p in pols))
        self.assertIn((2, math.inf, -math.inf, math.inf), pols)   # checkpoint off, escalate all at the end
        self.assertEqual(len(pols), len(set(pols)))

    def test_choice_meets_the_tolerance_and_beats_plain_routing_on_gpu_here(self):
        pol = rt.r3_choose(self.rows, self.strong, self.cps, [2], "match_gpu", PROTOCOL, (.5,))
        r3 = rt.stage_summary(rt.early_exit(self.rows, self.strong, self.cps, *pol))
        tau = rt.r1_choose(self.rows, self.strong, "match_gpu", PROTOCOL)
        r1 = rt.summarize(rt.route(self.rows, self.strong, tau))
        self.assertGreaterEqual(r3["accuracy"], 1 - PROTOCOL["accuracy_loss_tolerance"])
        self.assertLess(r3["gpu_s_per_question"], r1["gpu_s_per_question"])
        self.assertEqual((r3["exit_share"], r3["early_escalate_share"]), (.5, .5))

    def test_task_report_rejects_missing_checkpoints_and_reports_stages(self):
        metrics, private = rt.early_exit_task(self.data, self.cps, PROTOCOL)
        o = metrics["strong"]["strong"]["objectives"]["match_usd"]
        self.assertEqual(o["r3_crossfit"]["questions"], 20)
        self.assertEqual(len(private["strong|match_usd|r3"]), 20)
        self.assertEqual(metrics["checkpoints"]["2"]["auroc_jev_now_vs_final_correct"], 1.0)
        del self.cps["q00"]
        with self.assertRaisesRegex(ValueError, "lack checkpoints"):
            rt.early_exit_task(self.data, self.cps, PROTOCOL)

    def test_ungraded_exit_counts_as_wrong(self):
        cps = {q: {2: rt.Checkpoint(2, None, .99, .3)} for q in self.data.questions}
        outs = rt.early_exit(self.rows, self.strong, cps, 2, .5, -math.inf, .5)
        self.assertEqual(rt.stage_summary(outs)["ungraded_exits"], 20)
        self.assertEqual(rt.summarize(outs)["accuracy"], 0)


class CheckpointPrepTests(unittest.TestCase):
    def test_partial_plan_scores_map_through_accepted_attempts(self):
        from jev_dllm.experiments import routing_checkpoints as rc
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "plan"
            (plan / "responses").mkdir(parents=True)
            (plan / "plan.json").write_text(json.dumps({"kind": "partial", "metadata": {"pool": "x/pool"}}))
            reqs, atts = [], []
            for i, pres in enumerate(["raw_masks", "fully_predicted"]):
                rid = f"q/c00/b2/{pres}"
                reqs.append({"id": rid, "candidate_id": "q/c00", "checkpoint": 2, "presentation": pres})
                atts += [{"id": rid, "request_sha256": f"s{i}", "event": "started"},
                         {"id": rid, "request_sha256": f"s{i}", "event": "accepted"}]
                (plan / "responses" / f"f{i}.json").write_text(json.dumps({"request_sha256": f"s{i}", "result": {
                    "eventual_correct_probability": .1 + i, "usage": {"input_tokens": 5, "output_tokens": 1}}}))
            write_jsonl(plan / "requests.jsonl", reqs)
            write_jsonl(plan / "attempts.jsonl", atts)
            _, scores = rc.jev_scores(plan, "fully_predicted")
            self.assertEqual(scores[("q/c00", 2)]["eventual_correct_probability"], 1.1)

    def test_mbpp_drafts_inherit_the_final_label_only_when_identical(self):
        from jev_dllm.experiments import routing_checkpoints as rc
        drafts = [{"key": "a/b4", "question_id": "q", "candidate_id": "a", "text": "def f(): pass  "},
                  {"key": "b/b4", "question_id": "q", "candidate_id": "b", "text": "partial"}]
        graded = rc.grade_drafts(ROOT, "mbpp", drafts, {"a": "def f(): pass", "b": "done"}, {"a": True, "b": True}, None)
        self.assertEqual(graded, {"a/b4": (True, "identical_to_final"), "b/b4": (None, "ungraded")})


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


class WorkflowTests(unittest.TestCase):
    """Analyze -> freeze -> apply on a fixture written in the repository's run formats."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in rt.CODE_FILES:
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, self.root / name)
        r = self.root
        qids = [f"gsm8k/train/{i:05}" for i in range(12)]
        cands, costs, labels, reqs, results, scands, scosts, slabels = [], [], [], [], [], [], [], []
        call = 0
        for qi, q in enumerate(qids):
            for j in range(2):
                cid = f"{q}/c{j:02}"
                ok = (qi + j) % 3 != 0
                text = "x" * (40 + 8 * qi + 40 * j)
                cands.append({"question_id": q, "candidate_id": cid, "text": text, "confidence": .5 + .01 * qi})
                costs.append({"candidate_id": cid, "generation_gpu_seconds": 10.0})
                labels.append({"candidate_id": cid, "correct": ok, "status": "parsed", "extracted": str(qi % 4 if ok else 99)})
                reqs.append({"call_index": call, "kind": "pointwise", "question_id": q, "candidate_id": cid,
                             "body": {"state": {"candidate": {"candidate_id": cid, "text": text}}}})
                results.append({"call_index": call, "kind": "pointwise", "question_id": q, "candidate_id": cid,
                                "correct_probability": (.85 if ok else .25) + .001 * qi,
                                "usage": {"input_tokens": 100 + len(text) // 4, "output_tokens": 36}, "request_seconds": .2})
                call += 1
                scands.append({"question_id": q, "candidate_id": cid, "text": "y" * 80})
                scosts.append({"candidate_id": cid, "generation_gpu_seconds": 5.0})
                slabels.append({"candidate_id": cid, "correct": qi != 5})
        write_jsonl(r / "artifacts/downloads/lab/pool/candidates.jsonl", cands)
        write_jsonl(r / "artifacts/downloads/lab/pool/costs.jsonl", costs)
        write_jsonl(r / "artifacts/runs/labels/evaluation_private/labels.jsonl", labels)
        write_jsonl(r / "artifacts/runs/jevplan/requests.jsonl", reqs)
        write_jsonl(r / "artifacts/runs/jevplan/live/results.jsonl", results)
        write_jsonl(r / "artifacts/runs/strong/candidates.jsonl", scands)
        write_jsonl(r / "artifacts/runs/strong/costs.jsonl", scosts)
        write_jsonl(r / "artifacts/runs/strong-labels/evaluation_private/labels.jsonl", slabels)
        (r / "data/processed").mkdir(parents=True)
        (r / "data/processed/q.json").write_text(json.dumps([{"question_id": q, "prompt": "p" * 20} for q in qids]))
        (r / "prompts").mkdir()
        (r / "prompts/gen.txt").write_text("Solve: {question}")
        spec = {"weak": {"pool": "artifacts/downloads/lab/pool", "labels": "artifacts/runs/labels",
                         "jev": "artifacts/runs/jevplan/live"},
                "strong": {"strong-a": {"format": "local_pool", "price": "strong", "pool": "artifacts/runs/strong",
                                        "labels": "artifacts/runs/strong-labels", "questions": "data/processed/q.json",
                                        "prompt": "prompts/gen.txt"}}}
        (r / "configs/routing").mkdir(parents=True)
        (r / rt.PROTOCOL).write_text(json.dumps(PROTOCOL))
        (r / rt.DEV_SOURCES).write_text(json.dumps({"split": "development", "tasks": {"gsm8k": spec}}))
        (r / "configs/routing/heldout.json").write_text(json.dumps(
            {"split": "heldout", "tasks": {"gsm8k500": {**spec, "development_task": "gsm8k"}}}))

    def test_tokens_per_char_recovers_the_fixture_slope(self):
        self.assertAlmostEqual(rt.tokens_per_char(self.root / "artifacts/runs/jevplan/live"), .25, places=1)

    def test_analyze_freeze_apply_round_trip(self):
        out = rt.analyze(self.root)
        manifest = json.loads((out / "manifest.json").read_text())
        metrics = json.loads((out / "metrics.json").read_text())
        self.assertEqual((manifest["status"], manifest["api_calls"]), ("complete", 0))
        self.assertIn("artifacts/runs/labels/evaluation_private/labels.jsonl", manifest["inputs_sha256"])
        block = metrics["tasks"]["gsm8k"]["strong"]["strong-a"]
        self.assertEqual(set(block["systems"]), {"jev@1", "jev@2", "confidence@1", "consistency@2", "oracle@1"})
        self.assertTrue((out / "summary.md").read_text().startswith("# Routing analysis"))
        self.assertTrue((out / "evaluation_private/outcomes.jsonl").stat().st_size > 0)

        record = rt.freeze(self.root, out)
        body = rt.check_freeze(self.root)
        self.assertFalse(body["held_out_used_for_choice"])
        with self.assertRaisesRegex(ValueError, "exists"):
            rt.freeze(self.root, out)

        applied = rt.apply(self.root, "configs/routing/heldout.json")
        am = json.loads((applied / "metrics.json").read_text())
        dev_op = block["systems"]["jev@1"]["operating_points"]["match"]
        ho_op = am["tasks"]["gsm8k500"]["strong"]["strong-a"]["jev@1"]["operating_points"]["match"]
        self.assertEqual(ho_op["tau"], dev_op["tau_full_development"])
        self.assertAlmostEqual(ho_op["accuracy"], dev_op["in_sample"]["accuracy"])  # same data, same tau

        (self.root / rt.CODE_FILES[0]).write_text((self.root / rt.CODE_FILES[0]).read_text() + "\n# edit\n")
        with self.assertRaisesRegex(ValueError, "code changed"):
            rt.check_freeze(self.root, record)

    def test_analyze_refuses_non_development_sources(self):
        with self.assertRaisesRegex(ValueError, "development"):
            rt.analyze(self.root, "configs/routing/heldout.json")


class RepositoryConfigTests(unittest.TestCase):
    def test_protocol_prices_and_systems_are_well_formed(self):
        protocol = json.loads((ROOT / rt.PROTOCOL).read_text())
        sources = json.loads((ROOT / rt.DEV_SOURCES).read_text())
        self.assertEqual(sources["split"], "development")
        for spec in sources["tasks"].values():
            for strong in spec["strong"].values():
                self.assertIn(strong["price"], protocol["usd_per_million_tokens"])
        self.assertIn(protocol["jev_price"], protocol["usd_per_million_tokens"])
        for system in protocol["systems"]:
            rt.parse_system(system)
        self.assertEqual(set(sources["tasks"]), set(rt.HELDOUT_TO_DEV.values()))


if __name__ == "__main__":
    unittest.main()

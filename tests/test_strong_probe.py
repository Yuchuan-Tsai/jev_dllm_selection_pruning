"""Strong-model probe: question subset, prompts, request bodies, response normalization, the
hard budget and the resumable runner, with fake API clients; offline, no API key, no network."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from jev_dllm.experiments import routing as rt, strong_probe as sp


class _Obj:
    def __init__(self, data):
        self.data = data

    def model_dump(self, mode=None):
        return self.data


class FakeOpenAI:
    """chat.completions.create -> fixed usage; raises for prompts containing FAIL."""

    def __init__(self, out_tokens=100, finish="stop"):
        self.calls, self.out_tokens, self.finish = [], out_tokens, finish
        self.chat = self
        self.completions = self
        self.lock = threading.Lock()

    def create(self, **body):
        with self.lock:
            self.calls.append(body)
        if "FAIL" in body["messages"][0]["content"]:
            raise RuntimeError("server error")
        return _Obj({"model": body["model"], "choices": [{"message": {"content": "answer \\boxed{3}"},
                                                          "finish_reason": self.finish}],
                     "usage": {"prompt_tokens": 50, "completion_tokens": self.out_tokens,
                               "completion_tokens_details": {"reasoning_tokens": self.out_tokens - 10}}})


class FakeAnthropic:
    def __init__(self):
        self.calls = []
        self.messages = self

    def stream(self, **body):
        self.calls.append(body)
        outer = self

        class _Stream:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def get_final_message(self):
                return _Obj({"model": body["model"], "stop_reason": "end_turn",
                             "content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": "\\boxed{3}"}],
                             "usage": {"input_tokens": 40, "output_tokens": 200}})
        return _Stream()


CONFIG = {
    "schema_version": 1, "name": "probe-test", "questions_per_task": 2, "selection_salt": "s",
    "budget_usd": 1.0,
    "tasks": {"gsm8k": {"questions": "data/processed/g.json", "prompt": "prompts/m.txt", "slot": "{question}",
                        "max_output_tokens": 1000}},
    "default_models": ["opus", "astra", "ds"],
    "models": {"opus": {"provider": "anthropic", "model": "claude-sonnet-5-5", "thinking": "off", "price": "p"},
               "astra": {"provider": "openai", "model": "gpt-6.2-astra", "reasoning_effort": "none", "price": "p"},
               "ds": {"provider": "deepseek", "model": "deepseek-v4-pro", "thinking": "disabled", "price": "p"},
               "opus_low": {"provider": "anthropic", "model": "claude-opus-5-5", "thinking": "adaptive",
                            "effort": "low", "price": "p"}},
}
PROTOCOL = {"jev_price": "j", "usd_per_million_tokens": {"j": {"input": 0.0, "output": 0.0},
                                                         "p": {"input": 1.0, "output": 10.0}}}


class PureFunctionTests(unittest.TestCase):
    def test_subset_is_deterministic_and_salted(self):
        ids = [f"q{i}" for i in range(50)]
        a = sp.select_questions(ids, 5, "x")
        self.assertEqual(a, sp.select_questions(list(reversed(ids)), 5, "x"))
        self.assertEqual(len(set(a)), 5)
        self.assertNotEqual(a, sp.select_questions(ids, 5, "y"))

    def test_render_matches_week5_hosted_prompt_text(self):
        math = (ROOT / "prompts/generation_math.txt").read_text()
        got = sp.render(math, "{question}", "What is 2+2?")
        self.assertEqual(got, "Solve the problem below. Explain your reasoning and finish with one numeric final "
                              "answer inside \\boxed{...}.\n\nWhat is 2+2?\n")
        with self.assertRaises(ValueError):
            sp.render("no slot", "{question}", "x")

    def test_request_bodies_have_no_sampling_parameters(self):
        for spec in CONFIG["models"].values():
            body = sp.request_body(spec, "hi", 1000)
            self.assertFalse({"temperature", "top_p", "top_k", "seed"} & set(body))
        a = sp.request_body(CONFIG["models"]["opus"], "hi", 1000)
        self.assertEqual((a["thinking"], a["max_tokens"]), ({"type": "between_tools"}, 1000))
        self.assertNotIn("output_config", a)
        low = sp.request_body(CONFIG["models"]["opus_low"], "hi", 1000)
        self.assertEqual((low["thinking"], low["output_config"]), ({"type": "adaptive"}, {"effort": "low"}))
        o = sp.request_body(CONFIG["models"]["astra"], "hi", 1000)
        self.assertEqual((o["reasoning_effort"], o["max_completion_tokens"], o["store"]), ("none", 1000, False))
        d = sp.request_body(CONFIG["models"]["ds"], "hi", 1000)
        self.assertEqual(d["extra_body"], {"thinking": {"type": "disabled"}})

    def test_normalize_anthropic_counts_cache_tokens_and_drops_thinking_text(self):
        n = sp.normalize("anthropic", {"stop_reason": "max_tokens", "content": [
            {"type": "thinking", "thinking": "secret"}, {"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
            "usage": {"input_tokens": 5, "cache_read_input_tokens": 3, "output_tokens": 9}})
        self.assertEqual((n["text"], n["input_tokens"], n["output_tokens"], n["truncated"], n["completed"]),
                         ("ab", 8, 9, True, False))

    def test_normalize_openai_style(self):
        n = sp.normalize("openai", {"choices": [{"message": {"content": "x"}, "finish_reason": "length"}],
                                    "usage": {"prompt_tokens": 4, "completion_tokens": 7,
                                              "completion_tokens_details": {"reasoning_tokens": 6}}})
        self.assertEqual((n["text"], n["input_tokens"], n["output_tokens"], n["reasoning_tokens"], n["truncated"]),
                         ("x", 4, 7, 6, True))

    def test_budget_reserves_worst_case(self):
        b = sp.Budget(1.0)
        self.assertTrue(b.reserve(0.6))
        self.assertFalse(b.reserve(0.6))
        b.settle(0.6, 0.1)
        self.assertTrue(b.reserve(0.6))
        self.assertAlmostEqual(b.spent, 0.1)

    def test_worst_case_bounds_any_real_bill(self):
        price = {"input": 1.0, "output": 10.0}
        content = "x" * 400
        worst = sp.worst_case_usd(content, 1000, price)
        self.assertGreaterEqual(worst, rt.usd(400, 1000, price))


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        (self.root / "configs/routing").mkdir(parents=True)
        (self.root / "data/processed").mkdir(parents=True)
        (self.root / "prompts").mkdir()
        (self.root / "configs/routing/probe.json").write_text(json.dumps(CONFIG))
        (self.root / "configs/routing/protocol.json").write_text(json.dumps(PROTOCOL))
        (self.root / "prompts/m.txt").write_text("Solve:\n\n{question}\n")
        qs = [{"question_id": f"g/{i}", "dataset": "gsm8k", "split": "dev", "prompt": f"q{i}"} for i in range(6)]
        (self.root / "data/processed/g.json").write_text(json.dumps(qs))
        self.clients = {"anthropic": FakeAnthropic(), "openai": FakeOpenAI(), "deepseek": FakeOpenAI(out_tokens=300)}

    def tearDown(self):
        shutil.rmtree(self.root)

    def plan(self, **kw):
        return sp.plan(self.root, config_path="configs/routing/probe.json", protocol_path="configs/routing/protocol.json", **kw)

    def test_plan_is_offline_and_pins_inputs(self):
        out = self.plan()
        body = json.loads((out / "plan.json").read_text())
        self.assertEqual(body["requests"], 6)  # 2 questions x 3 default models
        self.assertTrue(all(r["max_tokens"] == 1000 for r in rt.read_jsonl(out / "requests.jsonl")))
        self.assertEqual(body["api_calls"], 0)
        self.assertIn("prompts/m.txt", body["input_sha256"])
        with self.assertRaises(ValueError):
            self.plan(models=["nope"])

    def test_limit_resume_and_records(self):
        out = self.plan()
        r1 = sp.run(self.root, out, limit=1, clients=self.clients)
        self.assertEqual((r1["attempted"], r1["answered"], r1["errors"]), (3, 3, 0))
        r2 = sp.run(self.root, out, clients=self.clients)
        self.assertEqual((r2["attempted"], r2["answered"]), (3, 6))  # only the unanswered ones are sent
        rows = rt.read_jsonl(out / "responses.jsonl")
        opus = next(r for r in rows if r["model"] == "opus")
        self.assertEqual((opus["text"], opus["input_tokens"], opus["output_tokens"]), ("\\boxed{3}", 40, 200))
        self.assertAlmostEqual(opus["usd"], rt.usd(40, 200, PROTOCOL["usd_per_million_tokens"]["p"]))
        self.assertTrue(all((out / "raw" / f"{r['raw_sha256']}.json").exists() for r in rows))
        self.assertEqual(len(self.clients["anthropic"].calls), 2)
        self.assertNotIn("api_key", json.dumps(rows))

    def test_budget_stops_before_sending(self):
        out = self.plan()
        # Worst case per request: (len(prompt)+64) * 1/1e6 + 1000 * 10/1e6, about $0.0101; the first
        # answer bills $0.00204, so no second worst case fits under $0.012.
        result = sp.run(self.root, out, budget_usd=0.012, workers=1, clients=self.clients)
        self.assertEqual(result["answered"], 1)
        self.assertEqual(result["skipped_for_budget"], 5)
        self.assertLessEqual(result["spent_usd"], 0.012)
        self.assertTrue(list(out.glob("budget-stop-*.json")))

    def test_errors_are_recorded_and_retried_next_time(self):
        (self.root / "data/processed/g.json").write_text(json.dumps(
            [{"question_id": f"g/{i}", "dataset": "gsm8k", "split": "dev", "prompt": "FAIL"} for i in range(6)]))
        out = self.plan(models=["astra"])
        r = sp.run(self.root, out, clients=self.clients)
        self.assertEqual((r["errors"], r["answered"]), (2, 0))
        self.assertEqual(len(rt.read_jsonl(out / "errors.jsonl")), 2)
        sp.run(self.root, out, clients=self.clients)
        self.assertEqual(len(rt.read_jsonl(out / "errors.jsonl")), 4)

    def test_missing_keys_fail_before_any_call(self):
        out = self.plan()
        saved = {k: __import__("os").environ.pop(k, None) for k in sp.KEY_ENV.values()}
        try:
            with self.assertRaisesRegex(ValueError, "ANTHROPIC_API_KEY"):
                sp.run(self.root, out)
        finally:
            for k, v in saved.items():
                if v is not None:
                    __import__("os").environ[k] = v

    def test_changed_requests_are_refused(self):
        out = self.plan()
        with (out / "requests.jsonl").open("a") as s:
            s.write("{}\n")
        with self.assertRaisesRegex(ValueError, "changed"):
            sp.run(self.root, out, clients=self.clients)


class RepositoryConfigTests(unittest.TestCase):
    def test_default_models_answer_without_thinking(self):
        config = json.loads((ROOT / sp.CONFIG).read_text())
        for m in config["default_models"]:
            if m == "claude-opus-5-5":  # the API rejects thinking off on Opus 5.5; lowest effort instead
                self.assertEqual(sp.request_body(config["models"][m], "hi", 100)["output_config"], {"effort": "low"})
                continue
            body = sp.request_body(config["models"][m], "hi", 100)
            off = (body.get("thinking") == {"type": "between_tools"} or body.get("reasoning_effort") in ("none", "low")
                   or body.get("extra_body") == {"thinking": {"type": "disabled"}})
            self.assertTrue(off, m)
        self.assertEqual({t: v["max_output_tokens"] for t, v in config["tasks"].items()},
                         {"gsm8k": 2048, "math": 4096, "mbpp": 2048})  # Week 5 hosted caps

    def test_probe_config_prices_prompts_and_questions(self):
        config = json.loads((ROOT / sp.CONFIG).read_text())
        protocol = json.loads((ROOT / rt.PROTOCOL).read_text())
        self.assertTrue(set(config["default_models"]) <= set(config["models"]))
        for spec in config["models"].values():
            self.assertIn(spec["price"], protocol["usd_per_million_tokens"])
            self.assertIn(spec["provider"], sp.KEY_ENV)
        for spec in config["tasks"].values():
            self.assertEqual((ROOT / spec["prompt"]).read_text().count(spec["slot"]), 1)
            self.assertTrue((ROOT / spec["questions"]).exists())


if __name__ == "__main__":
    unittest.main()

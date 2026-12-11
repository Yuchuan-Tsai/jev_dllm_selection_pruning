"""Held-out support: multi-answer weak model with pinned sampling, held-out config, Jev rescoring."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jev_dllm.experiments import jev_score, strong_probe as P


class HeldoutTests(unittest.TestCase):
    def test_luna_body_repeats_week5_settings(self):
        cfg = json.loads((ROOT / "configs/routing/heldout-v1.json").read_text())
        body = P.request_body(cfg["models"]["gpt-6-luna"], "hi", 2048, seed=123)
        self.assertEqual(body["temperature"], 0.7)
        self.assertEqual(body["top_p"], 0.8)
        self.assertEqual(body["seed"], 123)
        self.assertEqual(body["reasoning_effort"], "none")
        self.assertEqual(body["service_tier"], "default")
        self.assertFalse(body["store"])
        strong = P.request_body(cfg["models"]["claude-opus-5-5"], "hi", 2048, seed=123)
        self.assertNotIn("seed", strong)
        self.assertNotIn("temperature", strong)

    def test_heldout_plan_covers_every_question(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            for rel in ("configs/routing/heldout-v1.json", "configs/routing/routing-protocol-v1.json",
                        "data/processed/gsm8k-heldout.json", "data/processed/math500-heldout.json",
                        "data/processed/humaneval-heldout.json", "prompts/generation_math.txt",
                        "prompts/generation_code.txt"):
                (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(ROOT / rel, tmp / rel)
            out = P.plan(tmp, None, "configs/routing/heldout-v1.json", "configs/routing/routing-protocol-v1.json")
            body = json.loads((out / "plan.json").read_text())
            rows = [json.loads(l) for l in (out / "requests.jsonl").read_text().splitlines()]
            self.assertEqual(body["split"], "heldout")
            self.assertEqual({t: len(q) for t, q in body["questions"].items()},
                             {"gsm8k500": 500, "math500": 500, "humaneval": 164})
            luna = [r for r in rows if r["model"] == "gpt-6-luna"]
            self.assertEqual(len(luna), 4 * 1164)
            self.assertEqual(len({r["seed"] for r in luna}), len(luna))
            self.assertEqual(len([r for r in rows if r["model"] == "claude-opus-5-5"]), 1164)
            self.assertTrue(all("seed" not in r for r in rows if r["model"] != "gpt-6-luna"))
            self.assertEqual(body["api_calls"], 0)
        finally:
            shutil.rmtree(tmp)

    def test_jev_rescore_uses_week5_template(self):
        tmpl = jev_score.template(ROOT, "mbpp")
        self.assertEqual(tmpl["model"], "jev-1.13.0")
        self.assertEqual(set(tmpl["questions"]), {"correct", "consistent"})
        self.assertNotEqual(jev_score.template(ROOT, "gsm8k")["questions"], tmpl["questions"])
        self.assertEqual(jev_score.template(ROOT, "gsm8k"), jev_score.template(ROOT, "math"))

    def test_jev_plan_and_resumable_run(self):
        pool = Path(tempfile.mkdtemp(dir=ROOT / "artifacts/runs", prefix="test-pool-"))
        made = []
        try:
            q = json.loads((ROOT / "data/processed/humaneval-heldout.json").read_text())
            q = q["questions"] if isinstance(q, dict) else q
            with (pool / "candidates.jsonl").open("w") as s:
                for i in range(2):
                    for j in range(2):
                        s.write(json.dumps({"question_id": q[i]["question_id"], "candidate_id": f"{q[i]['question_id']}/c{j:02d}",
                                            "seed": 1, "text": "def f(): pass", "completed": True, "truncated": False}) + "\n")
            out = jev_score.plan(ROOT, pool, "data/processed/humaneval-heldout.json", "mbpp")
            made.append(out)
            reqs = [json.loads(l) for l in (out / "requests.jsonl").read_text().splitlines()]
            self.assertEqual(len(reqs), 4)
            self.assertEqual(reqs[0]["request"]["questions"], jev_score.template(ROOT, "mbpp")["questions"])
            self.assertEqual(reqs[0]["request"]["state"]["question"], q[0]["prompt"])
            calls = []
            def fake(req):
                calls.append(req)
                if len(calls) == 2:
                    raise RuntimeError("network")
                return {"candidate_id": req["state"]["candidate"]["candidate_id"], "correct_probability": 0.9,
                        "consistent_probability": 0.8, "model": "jev-1.13.0",
                        "usage": {"input_tokens": 900, "output_tokens": 30}, "request_seconds": 0.1,
                        "api_cost_usd": None, "raw_response": {"ok": True}}
            first = jev_score.run(ROOT, out, workers=1, post=fake)
            self.assertEqual((first["scored"], first["errors"]), (3, 1))
            second = jev_score.run(ROOT, out, workers=1, post=fake)
            self.assertEqual((second["attempted"], second["scored"], second["errors"]), (1, 4, 0))
            from jev_dllm.experiments import routing as R
            self.assertEqual(len(R.jev_results(out)), 4)
        finally:
            shutil.rmtree(pool)
            for d in made:
                shutil.rmtree(d)


if __name__ == "__main__":
    unittest.main()

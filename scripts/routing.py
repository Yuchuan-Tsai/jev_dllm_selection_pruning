#!/usr/bin/env python3
"""Offline Jev-gated routing: analyze development data, freeze thresholds, apply them to held-out data.

Only probe-run (hard dollar budget) and jev-run send paid API requests; every other command reads saved runs.
"""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jev_dllm.experiments import jev_score, routing, routing_checkpoints, strong_probe


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    commands = parser.add_subparsers(dest="action", required=True)
    cmd = commands.add_parser("analyze", help="development curves, cross-fitted operating points, comparisons")
    cmd.add_argument("--sources", default=routing.DEV_SOURCES)
    cmd.add_argument("--protocol", default=routing.PROTOCOL)
    cmd.add_argument("--task", action="append", help="limit to these tasks (repeatable)")
    cmd = commands.add_parser("freeze", help="write the versioned threshold record from an analysis run")
    cmd.add_argument("--analysis-dir", type=Path, required=True)
    cmd.add_argument("--record", default=routing.FREEZE_RECORD)
    cmd.add_argument("--system", action="append", help=f"systems to freeze (default {routing.PRIMARY_SYSTEM})")
    cmd = commands.add_parser("check", help="confirm the freeze record still matches code and protocol")
    cmd.add_argument("--record", default=routing.FREEZE_RECORD)
    cmd = commands.add_parser("checkpoints", help="normalize Week 5 checkpoints for R3 and grade the drafts offline")
    cmd.add_argument("--task", required=True, choices=["gsm8k", "math", "mbpp"])
    cmd.add_argument("--pool", type=Path, required=True)
    cmd.add_argument("--jev-plan", type=Path, required=True, help="Week 5 partial-draft Jev plan directory")
    cmd.add_argument("--labels", type=Path, required=True, help="final-answer label run for the same pool")
    cmd.add_argument("--presentation", default="fully_predicted", choices=routing_checkpoints.PRESENTATIONS)
    cmd.add_argument("--math-python", type=Path)
    cmd = commands.add_parser("audit-labels", help="GSM8K formatting-audit labels for one model (Week 5 audit)")
    cmd.add_argument("--audit", type=Path, required=True)
    cmd.add_argument("--model", required=True)
    cmd.add_argument("--labels", type=Path, required=True, help="the model's original label run")
    cmd = commands.add_parser("early-exit", help="R3 early-exit policies vs plain routing on development data")
    cmd.add_argument("--checkpoints", action="append", required=True, metavar="TASK=RUN_DIR")
    cmd.add_argument("--sources", default=routing.DEV_SOURCES)
    cmd.add_argument("--protocol", default=routing.PROTOCOL)
    cmd = commands.add_parser("apply", help="evaluate frozen thresholds on held-out sources")
    cmd.add_argument("--sources", required=True)
    cmd.add_argument("--record", default=routing.FREEZE_RECORD)
    cmd = commands.add_parser("probe-plan", help="fix the strong-model probe questions and prompts (no API calls)")
    cmd.add_argument("--model", action="append", help="probe model key (repeatable; default from the probe config)")
    cmd.add_argument("--per-task", type=int, help="questions per task (default from the probe config)")
    cmd.add_argument("--config", default=strong_probe.CONFIG)
    cmd = commands.add_parser("probe-run", help="send unanswered probe requests (PAID API calls, hard budget)")
    cmd.add_argument("--run-dir", type=Path, required=True)
    cmd.add_argument("--limit", type=int, help="at most this many questions per model and task")
    cmd.add_argument("--model", action="append", help="only these probe models")
    cmd.add_argument("--budget-usd", type=float, help="total list-price cap for the run (default from the plan)")
    cmd.add_argument("--workers", type=int, default=4)
    cmd = commands.add_parser("probe-label", help="grade probe answers offline and write the summary")
    cmd.add_argument("--run-dir", type=Path, required=True)
    cmd.add_argument("--math-python", type=Path)
    cmd.add_argument("--task", action="append", help="only these tasks (keys of the run's config)")
    cmd = commands.add_parser("jev-plan", help="Jev requests for a new answer pool, Week 5 template (no API calls)")
    cmd.add_argument("--pool", type=Path, required=True, help="pool directory with candidates.jsonl")
    cmd.add_argument("--questions", required=True, help="processed questions file of the pool")
    cmd.add_argument("--dev-task", required=True, choices=sorted(jev_score.TEMPLATES))
    cmd = commands.add_parser("jev-run", help="send unscored Jev requests (PAID API calls; resumable)")
    cmd.add_argument("--plan-dir", type=Path, required=True)
    cmd.add_argument("--workers", type=int, default=8)
    cmd.add_argument("--limit", type=int)
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        if args.action == "analyze":
            out = routing.analyze(root, args.sources, args.protocol, args.task)
            result = {"status": "complete", "analysis_directory": str(out),
                      "summary": str(out / "summary.md"), "api_calls": 0}
        elif args.action == "freeze":
            systems = tuple(args.system or (routing.PRIMARY_SYSTEM,))
            path = routing.freeze(root, (root / args.analysis_dir).resolve(), args.record, systems)
            result = {"status": "frozen", "record": str(path), "systems": list(systems)}
        elif args.action == "check":
            body = routing.check_freeze(root, args.record)
            result = {"status": "passed", "thresholds": body["thresholds"]}
        elif args.action == "checkpoints":
            out = routing_checkpoints.prepare(root, args.task, (root / args.pool).resolve(), (root / args.jev_plan).resolve(),
                                              (root / args.labels).resolve(), args.presentation,
                                              math_python=None if args.math_python is None else (root / args.math_python))
            manifest = json.loads((out / "manifest.json").read_text())
            result = {"status": "complete", "checkpoint_directory": str(out), "by_block": manifest["by_block"], "api_calls": 0}
        elif args.action == "audit-labels":
            out = routing_checkpoints.audited_labels(root, (root / args.audit).resolve(), args.model, (root / args.labels).resolve())
            result = {"status": "complete", "labels_directory": str(out),
                      "changed_grades": json.loads((out / "manifest.json").read_text())["changed_grades"]}
        elif args.action == "early-exit":
            runs = {}
            for item in args.checkpoints:
                task, _, run = item.partition("=")
                runs[task] = Path(run)
            out = routing.early_exit_analyze(root, runs, args.sources, args.protocol)
            result = {"status": "complete", "early_exit_directory": str(out), "summary": str(out / "summary.md"), "api_calls": 0}
        elif args.action == "probe-plan":
            out = strong_probe.plan(root, args.model, args.config, per_task=args.per_task)
            body = json.loads((out / "plan.json").read_text())
            result = {"status": "planned", "run_directory": str(out), "requests": body["requests"],
                      "models": list(body["models"]), "budget_usd": body["budget_usd"], "api_calls": 0}
        elif args.action == "probe-run":
            result = {"status": "complete", **strong_probe.run(root, (root / args.run_dir).resolve(), args.limit,
                                                               args.workers, args.budget_usd, args.model)}
        elif args.action == "probe-label":
            run_dir = (root / args.run_dir).resolve()
            labeled = strong_probe.label(root, run_dir, None if args.math_python is None else (root / args.math_python),
                                         args.task)
            result = {"status": "complete", "labeled": labeled, "summary": str(run_dir / "summary.md"), "api_calls": 0}
        elif args.action == "jev-plan":
            out = jev_score.plan(root, (root / args.pool).resolve(), args.questions, args.dev_task)
            body = json.loads((out / "plan.json").read_text())
            result = {"status": "planned", "plan_directory": str(out), "requests": body["requests"], "api_calls": 0}
        elif args.action == "jev-run":
            result = {"status": "complete", **jev_score.run(root, (root / args.plan_dir).resolve(), args.workers, args.limit)}
        else:
            out = routing.apply(root, args.sources, args.record)
            result = {"status": "complete", "apply_directory": str(out), "api_calls": 0}
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

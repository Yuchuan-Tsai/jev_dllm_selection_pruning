# Jev × dLLM

This project tests whether TypeSafe Jev can improve answers from a fixed LLaDA-8B-Instruct generator by choosing among completed samples. The server generates answers; the local computer prepares public-only Jev requests and privately evaluates the chosen IDs. Jev runs through the hosted TypeSafe API. It does not modify the selected answer.

```text
Public questions -> LLaDA / Fast-dLLM on a GPU -> saved candidate pools
                                                  |
                         first / random / majority / Jev selectors
                                                  |
                            private benchmark evaluation on the Mac
```

Eight candidates per question is `N=8`. Questions, candidate order and sampling seeds are recorded. The commands in this repository perform completed-answer selection.

All commands use the root `Makefile`: run `make help` for the overview, or
`make benchmarks-help`, `make humaneval-help` and `make math500-help` for task commands.
Recovery targets include the task name so HumanEval and MATH500 cannot shadow
one another. No `make -f` option is needed.

## Version compatibility

New runs use the `gsm8k500-freeze-v8.json` and `generation-lock-v8.json`
implementation records. v3 added an opt-in A800 substitute for the pinned A100
(see below); v4, v5 and v6 add the Week 2, Week 3 and Week 4 selector-check Make targets; v7 adds the separate Qwen policy workflow; v8 reuses the PyTorch runtime supplied by the selected A800 image. Sampling settings, source
revisions, prompts, seeds and scoring rules are unchanged since v2.
The original records remain intact as historical metadata; old archives and Jev
plans must be analyzed or resumed using the code revision recorded when they
were created. Do not refresh their checksums to make them pass under this version.
Week 1 results were produced by the v2 implementation at commit `85341c4`;
the previous public implementation is at commit `872ecad`.

Held-out generation profiles pin `NVIDIA A100-SXM4-80GB`. On an A800 (SXM4-80GB
or 80GB PCIe), export `JEV_HARDWARE_SUBSTITUTE` with the exact device name
reported by `nvidia-smi --query-gpu=name --format=csv,noheader`; any other GPU
is refused. Archives record the actual GPU, so the substitution stays visible.
Use separate server directories for different versions, and upload the complete
matching version with `make remote-upload` before using task-specific transfers.

## Setup and local checks

Python 3.11+ is required for the dependency-free local core. The GPU environment uses the separately pinned Linux/Python 3.11 requirements. HumanEval code execution uses an isolated, pinned Docker image. Optional MATH500 scoring uses a separate Python 3.12 CPU environment with a wheel-hash lock.

```sh
make setup
make doctor check test smoke
make week1-data
make fetch-fast-inputs
```

Data preparation uses pinned public sources and writes ignored local files. Keep private references and API credentials on the local computer. For SSH transfers, copy `configs/server/example.json` to ignored `configs/server/local.json` and supply your SSH alias, server project directory and local results directory. The remote checkout must have its GPU environment and cached model prepared before generation; `make help` lists setup commands. GPU/model setup is explicit and can download large packages or weights. Do not run it on the Mac.

## Benchmarks and generation

| Dataset | Current coverage | Workflow |
| --- | --- | --- |
| GSM8K | 20 development + 500 held-out questions | Generation, numeric scoring, baseline and Jev selection |
| MATH500 | 500 questions | Answer collection, raw-answer Jev selection and frozen offline mathematical-equivalence scoring |
| HumanEval | 164 programming tasks | Answer collection, isolated strict/extracted-code evaluation, Jev selection |
| ProcessBench | 50 GSM8K + 50 MATH examples | Separate first-error diagnostic; not answer generation |

Public inference inputs live in `data/processed/`; reference answers and hidden tests live in `data/private/`. Neither is tracked. Source revisions, hashes and selected IDs are tracked in `data/manifests/`. Do not treat a diagnostic subset as the full benchmark.

On the local computer, after configuring SSH:

```sh
make remote-plan
make remote-upload week2-upload
make benchmarks-check benchmarks-upload
```

On the server, enter its project directory, set `JEV_SHARED_HUB_CACHE` to the existing model cache and inspect GPU availability. Supply one available A100 index to the chosen command:

```sh
nvidia-smi
make gpu-gsm8k500 GPU_ID=5
# Alternative tasks; choose an available GPU for each concurrent job:
make start-humaneval GPU_ID=0
make start-math500 GPU_ID=5
```

The `start-*` targets create separate tmux sessions and refuse a duplicate session name. Foreground alternatives are `gpu-humaneval` and `gpu-math500`. Generation creates a new uniquely named run each time. These example GPU indices are not allocations. The current BF16 profiles require native BF16 hardware; V100 needs a separately reviewed precision protocol.

On the local computer, copy outputs and verify a terminal run before analysis:

```sh
make results-pull
read -r RUN_ID  # Paste the exact completed run directory name, then Enter.
make results-verify RUN_ID="$RUN_ID"
```

Use `make results-watch` for periodic copying. Copying does not delete server data. `make results-clean RUN_ID="$RUN_ID"` is an explicit deletion of one verified terminal server run; it never cleans the shared model cache.

## Resume interrupted collection

Use `make collection-recovery-plan` for a MATH500 or HumanEval collection stopped
by Ctrl+C. After copying and verifying the interrupted run as above, prepare and
upload its recovery plan locally:

```sh
make collection-recovery-plan RUN_DIR="artifacts/downloads/lab/$RUN_ID"
make collection-recovery-upload RECOVERY_PLAN="artifacts/collection-recovery-plans/$RUN_ID.json"
```

Then, in a server tmux session with the existing model cache configured:

```sh
make gpu-collection-resume GPU_ID=5 RECOVERY_PLAN="artifacts/collection-recovery-plans/$RUN_ID.json"
```

Set `RUN_ID` on both computers to the same exact interrupted directory name and
choose a currently available GPU. The plan verifies checksums, saved record order,
seeds and costs. Recovery copies every saved candidate into a new directory and
generates only missing IDs; the original directory stays intact. The unfinished
candidate restarts from its original seed. It does not restore token or cache
state, and GPU bitwise equivalence is not asserted. Each execution segment keeps
its own timing. No paid Jev requests occur. After another interruption, copy and
verify the **new** run and prepare its own plan; duplicate recovery launches from
the same source are blocked. Do not delete the launch claim to bypass this check.

After recovery finishes, copy and verify the new run, then use `collection-recovery-audit`
with its local `RUN_DIR` to check the retained prefix and provenance. The ordinary
`gpu-math500`/`gpu-humaneval` targets still start new collections from zero. GSM8K
uses `gsm8k500-recovery-plan`, `gsm8k500-recovery-upload` and `gpu-gsm8k500-resume`; see `make gsm8k500-recovery-help`.

## MATH500 Jev selection

Use the complete, verified MATH500 archive, including a verified recovered pool
when applicable. Run these commands on the local computer:

```sh
# Set RUN_ID to the exact complete archive directory name.
RUN_DIR="artifacts/downloads/lab/$RUN_ID"
PLAN_DIR="artifacts/runs/math500-jev-plan-$RUN_ID"
make math500-jev-prepare RUN_DIR="$RUN_DIR" PLAN_DIR="$PLAN_DIR"
make math500-jev-check PLAN_DIR="$PLAN_DIR"
# This command sends 500 PAID requests using TYPESAFE_API_KEY from the ignored .env:
make math500-jev-live PLAN_DIR="$PLAN_DIR" APPROVED_CALLS=500
make math500-jev-audit PLAN_DIR="$PLAN_DIR"
```

Each request contains one public question and its eight original answers in
seeded shuffled order. All IDs and raw text remain unchanged, including empty or
truncated answers. No extraction, filtering or repair occurs. References and
correctness labels stay local. Preparation/checking are offline; only `live`
contacts TypeSafe. A repeated preparation at the same destination rechecks and
reuses the unchanged plan. A repeated paid launch is blocked, including through
a new plan directory for the same batch. Errors retain evidence and stop without
automatic retries; inspect the failure before attempting a continuation.

The final audit verifies the raw responses and selected original IDs, saves
`selected-answers.jsonl`, and reports token usage and request time. It does not
calculate mathematical correctness: accuracy and dollar cost remain unknown.
Use the separate offline MATH500 scorer below for correctness comparisons; the existing GSM8K numeric scorer is not a substitute.

For a MATH500 Choice/probability mismatch after a valid saved prefix, `make math500-jev-continuation-prepare` prepares a one-retry amendment:

```sh
make math500-jev-continuation-prepare SOURCE_PLAN="$SOURCE_PLAN"
# Set PLAN_DIR to the new continuation directory printed above.
make math500-jev-continuation-check PLAN_DIR="$PLAN_DIR"
# APPROVED_CALLS must equal additional_paid_calls in the checked plan.
make math500-jev-continuation-live PLAN_DIR="$PLAN_DIR" APPROVED_CALLS="$APPROVED_CALLS"
make math500-jev-continuation-audit PLAN_DIR="$PLAN_DIR"
```

This explicitly retries the rejected request once, then processes only unattempted
questions. It preserves the original batch and accepted-response bytes and counts
the rejected attempt in token/time totals. It does not relax response validation;
any new failure stops the continuation. The original live command and its claim
remain unchanged. This amendment does not establish mathematical correctness.

If that continuation also stops on a Choice/probability mismatch, prepare a
further explicit continuation from the **most recent failed plan**:

```bash
make math500-jev-resume-prepare SOURCE_PLAN="$SOURCE_PLAN"
# Set PLAN_DIR to the new directory printed above.
make math500-jev-resume-check PLAN_DIR="$PLAN_DIR"
# Set APPROVED_CALLS to the exact additional_paid_calls value after reviewing it.
make math500-jev-resume-live PLAN_DIR="$PLAN_DIR" APPROVED_CALLS="$APPROVED_CALLS"
make math500-jev-resume-audit PLAN_DIR="$PLAN_DIR"
```

This extension validates every earlier segment, copies all accepted selections
unchanged and sends only the rejected question followed by the unattempted
suffix. Each new failure stops execution and requires a separately prepared,
explicitly approved plan. It preserves the original strict response validator,
prevents duplicate launches and includes all rejected responses in usage totals.
Interrupted requests with no validated response need separate investigation.
The final audit checks selection integrity and usage; mathematical correctness
remains a separate evaluation.

## MATH500 offline scoring

The optional CPU scorer uses pinned Math-Verify, latex2sympy2_extended and SymPy.
It validates independent positive/negative, format and voting fixtures before
freezing the policy, code, runtime, reference hash and exact source evidence.
The current entry point accepts a completed `math500-jev-resume` plan and audits
its full continuation ancestry. Other selection layouts need an explicit adapter;
they are not silently treated as equivalent.

```sh
# Requires an existing Python 3.12 interpreter; override its path if necessary.
make math500-scoring-setup MATH_BOOTSTRAP_PYTHON=python3.12
make math500-validate
# Set VALIDATION_RUN to the validation directory printed above.
# RUN_DIR is the verified generation archive; JEV_PLAN is the completed resume plan.
make math500-scoring-prepare \
    RUN_DIR="$RUN_DIR" JEV_PLAN="$JEV_PLAN" VALIDATION_RUN="$VALIDATION_RUN"
# Set SCORING_PLAN to the new scoring-plan directory printed above.
make math500-scoring-check SCORING_PLAN="$SCORING_PLAN"
make math500-evaluate SCORING_PLAN="$SCORING_PLAN"
```

These commands make no Jev requests and do not load generator weights. Setup
installs small CPU dependencies. Evaluation retains all original candidates,
compares first/random/majority/Jev on the same pool and keeps private labels in
`evaluation_private/`. Majority voting groups equivalent extracted answers
without references; the largest group wins, with ties resolved by original
candidate order. Invalid answers do not vote. Voting on code is not implemented.

The scorer is an automated answer check, with documented numeric, unit and
formatting conventions. It is frozen after collection/selection and before the
first mathematical correctness analysis; it does not retrospectively preregister
the whole study. Never edit a scored policy to improve held-out outcomes.
Version any later reanalysis separately. Independent fixtures and a pinned
runtime establish the exercised behavior, not flawless grading of arbitrary math.

## HumanEval extraction and Jev

Raw responses are preserved. Strict evaluation executes full saved source. The separately versioned extraction reanalysis accepts plain Python or the exact contents of one complete Python code fence. It does not repair code. Ambiguous/unclosed blocks remain failures in the denominator. This is a custom full-source test harness, not a claim of the unmodified official completion harness or EvalPlus.

```sh
make humaneval-image
make humaneval-validate
# Set RUN_DIR to your verified local generation archive:
make humaneval-score RUN_DIR="$RUN_DIR"
# Set STRICT_RUN to the completed evaluation printed above:
make humaneval-reanalyze RUN_DIR="$RUN_DIR" STRICT_RUN="$STRICT_RUN"
```

The following selection workflow reuses those answers and their saved extracted-code test results. It requires no GPU or new code execution. Put `TYPESAFE_API_KEY=your_key` in the ignored `.env` file, or set that environment variable. The file is read as data, never executed or printed.

```sh
make humaneval-jev-prepare RUN_DIR="$RUN_DIR"
# Set PLAN_DIR to the directory printed by preparation.
# Executing the next command sends 164 PAID TypeSafe requests:
make humaneval-jev-live PLAN_DIR="$PLAN_DIR" APPROVED_CALLS=164
# Set SCORE_RUN to the completed extracted-code evaluation for this same archive:
make humaneval-jev-evaluate PLAN_DIR="$PLAN_DIR" SCORE_RUN="$SCORE_RUN"
```

Each Jev request contains one public question and all eight answers in seeded shuffled order. Extractable answers use the exact code substring; extraction failures retain their original response. Hidden tests, canonical solutions and correctness labels never enter the requests. Private evaluation maps Jev's choice back to the original candidate ID and compares it with first-sample, seeded-random and oracle results. Scores after extraction are labeled reanalysis.

The live command stops on any error, retains partial evidence and prevents replaying the same batch—even through a newly prepared plan. Do not delete its claim to force a retry. A failed/uncertain billed request needs a reviewed continuation rather than rerunning the entire batch. Token usage and latency are recorded; unknown dollar cost stays null.

For a held-out run under the frozen Week 4 selector, use the pointwise adapter below after the
verified HumanEval archive has been scored and extraction reanalysis is complete. It submits one
Jev request per candidate (1,312 total), then selects the highest `correct` probability per task;
ties follow original pool order. The older `humaneval-jev-*` commands are listwise and do not
implement this frozen selector.

```sh
.venv/bin/python scripts/humaneval_pointwise.py prepare --archive "$RUN_DIR"
# Set PLAN_DIR to the printed plan path; this check is offline.
.venv/bin/python scripts/humaneval_pointwise.py check --plan-dir "$PLAN_DIR"
# This command sends 1,312 paid Jev requests.
.venv/bin/python scripts/humaneval_pointwise.py live --plan-dir "$PLAN_DIR" --approved-calls 1312 --env-file .env
.venv/bin/python scripts/humaneval_pointwise.py evaluate --plan-dir "$PLAN_DIR" --score-run "$EXTRACTION_RUN"
```

For a HumanEval batch stopped specifically by a Choice/probability mismatch,
use `make humaneval-jev-continuation-prepare`. The original
batch and its frozen files stay unchanged. It supports one explicitly approved
retry of the rejected request followed by the unattempted questions:

```sh
make humaneval-jev-continuation-prepare SOURCE_PLAN="$SOURCE_PLAN"
# Set PLAN_DIR to the printed continuation-plan directory.
make humaneval-jev-continuation-check PLAN_DIR="$PLAN_DIR"
# APPROVED_CALLS must equal additional_paid_calls in that checked plan.
make humaneval-jev-continuation-live PLAN_DIR="$PLAN_DIR" APPROVED_CALLS="$APPROVED_CALLS"
make humaneval-jev-continuation-evaluate PLAN_DIR="$PLAN_DIR" SCORE_RUN="$SCORE_RUN"
```

Executing the live command authorizes that exact additional paid batch. It keeps
the accepted prefix unchanged, resends no previously accepted question, permits
no further automatic retries and blocks duplicate launches across plans for the
same failed batch. The amended evaluation records the rejected request, total
attempts, token usage and latency separately from answer accuracy. It is not
reported as an uninterrupted no-retry run. Full-batch accuracy is unavailable
until the continuation is complete.

GSM8K has separate `gsm8k500-dry-run`, `gsm8k500-judge` and `gsm8k500-evaluate` targets. Use `RUN_DIR` for the verified archive and `SELECTIONS` for the saved Jev selections. Never reuse one task's scoring rule or judge prompt for another task.

## Week 2 development pools and Jev interfaces

Week 2 builds the shared development pools that the later weeks select from.
Held-out data is never touched. `make week2-help` lists every command.

- **Development sets** (`make week2-data`): 200 questions per task, chosen by a
  seeded hash of source IDs from the pinned sources in `configs/week02/dev-sources.json`:
  - GSM8K train, excluding the 20 Week 1 pilot questions;
  - PRM800K's MATH train split;
  - sanitized MBPP, rewritten into HumanEval-style prompts.

  Preparation refuses any prompt that overlaps a held-out or diagnostic set.
  IDs and source hashes are tracked in `data/manifests/week02-dev.json`; texts,
  answers and tests stay in ignored `data/`.
- **Pools** (`configs/week02/pool-*.json`): each task's Week 1 profile with N=16.
  Candidate `i` keeps the seed `trajectory_seed(master_seed, question_id, i)`,
  so candidates 0–7 match Week 1. `trajectories.jsonl` adds two things per candidate:
  - each token's commit probability;
  - drafts at 25/50/75% block progress, both the masked state and an argmax-filled draft.

  Recording draws no random numbers. `make test-week2-runtime` checks this on a
  tiny CPU model, and `gpu-week2-equivalence` checks it against a Week 1 run on
  real hardware. Pools sharing a GPU inflate wall and GPU seconds but not NFE;
  set `JEV_RUN_NOTE` so the manifest records this.
- **Labels**: each task reuses its Week 1 scorer:
  - GSM8K: `gsm8k_units_v3`;
  - MATH: the frozen Math-Verify policy, which needs `make math500-scoring-setup`;
  - MBPP: HumanEval extraction in offline Docker, after checking every reference solution.

  Labels stay in `evaluation_private/`.
- **Jev interfaces** (paid; nothing is sent without an exact approval):
  - listwise: one Choice request per subset size;
  - pointwise: one request per candidate, with separate `correct` and `consistent` targets.

  Requests carry only the public question and candidate text. A claim file
  blocks a second launch, and errors stop without retries.

Subset N is always the first N candidates in pool order, for labels and Jev alike.

```sh
# Local
make week2-data week2-check
make remote-upload week2-upload
# Server
export JEV_SHARED_HUB_CACHE=<model cache> GPU_ID=0
make gpu-week2-equivalence REFERENCE=artifacts/runs/<fast-llada-dev run>   # optional
make start-week2-pool TASK=gsm8k     # likewise math, mbpp; RESUME_FROM=<run> after an interruption
# Local, after results-pull and results-verify
make week2-labels RUN_DIR=artifacts/downloads/lab/<w2pool run>
python3 scripts/week2.py summary --label-dirs <w2labels-gsm8k run> <w2labels-math run> <w2labels-mbpp run>
make week2-jev-prepare RUN_DIR=artifacts/downloads/lab/<w2pool run> JEV_FIRST=200
make week2-jev-check PLAN_DIR=<plan>
make week2-jev-live PLAN_DIR=<plan> APPROVED_CALLS=<planned total>
# A stopped live run: send only the remaining calls (accepted results are kept)
python3 scripts/week2.py jev-continue-check --plan-dir <plan>
python3 scripts/week2.py jev-continue --plan-dir <plan> --approved-calls <additional calls>
```

## Week 3 selector comparison

Week 3 compares selectors on the Week 2 pools at N=2/4/8/16, graded against
the private Week 2 labels. All ties go to pool order. `make week3-help` lists every command.

| Selector | Source | Runs where |
| --- | --- | --- |
| first, seeded random, majority (GSM8K, MATH) | candidate text; MATH groups from Math-Verify | local |
| dLLM confidence (mean / min / mean-log commit probability) | Week 2 trajectory records | local |
| Jev listwise, Jev pointwise, Jev-weighted voting | a completed Week 2 Jev plan on the full pool | local; paid API |
| Qwen2.5-7B-Instruct judge (P(Yes) to "is this correct?") | `w3judge-*` runs | server GPU |
| Qwen2.5-Math-PRM-7B (minimum step score) | `w3prm-*` runs on GSM8K and MATH | server GPU |

How the open-weight judges are pinned:
- models: by Hugging Face revision, in `configs/week03/open-judges.json`;
- prompts: by SHA-256;
- the PRM's minimum-step rule: fixed before any scores were seen.

They run in a separate `.venv-judges` (`requirements/week3-judges.in`), leaving
the generation environment untouched. Together they need about 30 GB of disk
beside the 16 GB generator.

```sh
# Server
make judges-setup    # slow PyTorch index: cp -a .venv-gpu .venv-judges, pip install -r requirements/week3-judges.in, make judges-check
export JEV_SHARED_HUB_CACHE=<model cache> GPU_ID=0
make judges-fetch KIND=judge && make judges-fetch KIND=prm
make gpu-week3-judge KIND=judge TASK=gsm8k LIMIT=2   # smoke test
make gpu-week3-judges-all                            # ~3-4 GPU hours on an A800
# Local
make results-pull                                    # then results-verify RUN_ID=<each w3judge/w3prm run>
make week3-analyze TASK=gsm8k W3_JEV_PLAN=<completed Jev plan>   # likewise math, mbpp
```

`week3-analyze` accepts only verified full-pool judge runs and a Jev run that
covers every question. Selectors without a source are skipped and listed.
`metrics.json` reports, per N:
- accuracy, with paired bootstrap intervals;
- gap closed;
- pool versus selector failures.

It also reports within-question AUROC, calibration for Jev `correct` and the
Qwen judge's P(Yes), and costs. `summary.md` gives the same results as tables.

## Week 4 frozen final selector (Decision Point A)

The development results chose **Jev pointwise**:
- the candidate with the highest `correct` probability is selected;
- ties go to pool order, and missing scores rank last;
- `consistent` is not used.

The held-out sets played no part in this choice.

`configs/week04/selector-freeze-v1.json` pins:
- the rule;
- the Jev model and protocol;
- the prompt for each held-out benchmark;
- the SHA-256 of every prompt and implementation file;
- the three Week 3 analyses the choice rests on.

```sh
make week4-selector-check   # offline; no labels or API calls
```

The check refuses any changed file, or a record that disagrees with the code.
Where the cited `w3analysis-*` runs exist locally, it also confirms that Jev
pointwise is still the most accurate selector at N=16. Run it before any
held-out selection. To change the selector, write a new versioned record.

## Week 4 stronger policy model

Professor Zhang suggested checking whether Jev still helps when it chooses
among answers from a stronger generator. The development-only setup uses
**Qwen3-14B** at pinned Hugging Face revision `40c0698`, in BF16 on one A100 or
A800. It uses the same 200 Week 2 development questions per task, 16 candidates
per question, task scoring policies and frozen Jev pointwise rule. The model
uses its reasoning mode with the model-card sampling values (temperature 0.6,
top-p 0.95, top-k 20); maximum output lengths are pinned per task in
`configs/week04/qwen3-14b-policy.json`.

The Qwen policy is autoregressive, so its runs do not have LLaDA diffusion
confidence or partial-draft checkpoints. Generation time and peak memory are
recorded; NFE is left unknown. This isolates the question “does Jev help choose
among stronger-model answers?” from the separate partial-draft pruning study.

On the server, upload the project, install the separate environment, and cache
the model. The install and model download are explicit because they need network
access and roughly 28 GB of BF16 model weights plus runtime space:

```sh
make remote-upload
make week4-qwen-setup SERVER_PYTHON=/root/miniconda3/bin/python3.12
make week4-qwen-check
make week4-qwen-fetch GPU_ID=0
make gpu-week4-qwen-pool TASK=gsm8k GPU_ID=0 LIMIT=2  # small runtime pilot
make gpu-week4-qwen-pool TASK=gsm8k GPU_ID=0          # full development pool
# If generation stops, resume from its incomplete run directory:
make gpu-week4-qwen-pool TASK=gsm8k GPU_ID=0 RESUME_FROM=artifacts/runs/<failed-run>
```

Repeat generation for `math` and `mbpp`. After copying and verifying each pool
on the local machine, prepare Jev requests against that exact Qwen pool, review
the plan, and run the existing approved paid-call workflow:

```sh
make results-pull
make results-verify RUN_ID=<exact-run-directory>
make week4-qwen-jev-prepare TASK=gsm8k POOL_DIR=artifacts/downloads/lab/<run> JEV_FIRST=200
make week2-jev-check PLAN_DIR=<printed-plan-directory>
make week2-jev-live PLAN_DIR=<printed-plan-directory> APPROVED_CALLS=<planned-total>
make week4-qwen-analyze TASK=gsm8k POOL_DIR=artifacts/downloads/lab/<run> JEV_PLAN=<plan-directory>
```

The analysis compares Jev pointwise, first answer, and seeded random selection
at N=2/4/8/16 on the same Qwen-generated pool. MATH scoring needs the isolated
Math-Verify environment; MBPP scoring uses the existing offline Docker scorer.
This experiment uses development questions only and does not alter the frozen
held-out selector or claim results until the Qwen pools, Jev selections and
private scoring have actually been completed.

## Week 4 partial-draft pruning pilot

The first pruning pilot uses the archived **LLaDA GSM8K** development pool,
because its saved trajectories include intermediate diffusion states. At block
2, Jev ranks the 16 visible draft prefixes for each of the first 20 questions;
the replay keeps the highest-probability 8. Its first pass reuses the full
answers that were already generated to measure whether a correct answer remains
in the retained set and to estimate avoidable NFE/GPU time from the saved
checkpoint and full-run costs. This costs 20 Jev calls, but needs no GPU.

This is a retrospective replay, not a live stop-and-resume measurement: the
original generation had already finished. The retained-pool oracle is an upper
bound on eventual answer accuracy. A later GPU run is needed to measure actual
continuation cost and resumed-answer quality. No accuracy-loss threshold is
fixed by this pilot; choose it after reviewing the exploratory result.

```sh
# One-time local CPU environment; the tokenizer is small and no GPU is used.
make week4-pruning-setup
# Add ALLOW_TOKENIZER_DOWNLOAD=1 if the LLaDA tokenizer is not cached locally.
make week4-pruning-prepare ALLOW_TOKENIZER_DOWNLOAD=1
make week4-pruning-check PRUNING_PLAN_DIR=artifacts/runs/<printed-plan-directory>
# Review the plan (20 paid Jev Choice requests) before sending anything:
make week4-pruning-live PRUNING_PLAN_DIR=artifacts/runs/<printed-plan-directory> APPROVED_CALLS=20
make week4-pruning-analyze PRUNING_PLAN_DIR=artifacts/runs/<printed-plan-directory>
```

To change pilot size, checkpoint or retained count, pass `PRUNING_FIRST`,
`PRUNING_CHECKPOINT` (2, 4 or 6), or `PRUNING_KEEP` (2–15). The offline
prepare/check steps make no Jev calls. The explicit live command is the only
step that sends paid requests.

### MATH checkpoint comparison

The Week 2 MATH development pool has saved partial drafts at completed blocks
4, 8 and 12 (32 token positions per block). Use the same 200 questions and
retain 8 of 16 candidates at every checkpoint. Existing Math-Verify development
labels are reused; this does not use the held-out MATH500 test questions or need
a GPU. Each checkpoint requires 200 Jev Choice requests, 600 total. Prepare and
check every plan first, then run each explicitly approved paid batch:

```sh
make week4-pruning-setup
make week4-pruning-prepare PRUNING_TASK=math PRUNING_FIRST=200 PRUNING_CHECKPOINT=4 PRUNING_KEEP=8
make week4-pruning-prepare PRUNING_TASK=math PRUNING_FIRST=200 PRUNING_CHECKPOINT=8 PRUNING_KEEP=8
make week4-pruning-prepare PRUNING_TASK=math PRUNING_FIRST=200 PRUNING_CHECKPOINT=12 PRUNING_KEEP=8
# For each printed plan path:
make week4-pruning-check PRUNING_PLAN_DIR=<plan-directory>
make week4-pruning-live PRUNING_PLAN_DIR=<plan-directory> APPROVED_CALLS=200
make week4-pruning-analyze PRUNING_PLAN_DIR=<plan-directory>
# After all three analyses:
make week4-pruning-compare PRUNING_ANALYSIS_DIRS="<analysis-4> <analysis-8> <analysis-12>"
```

The comparison report separates retained-pool oracle accuracy from top-ranked
answer accuracy. Compute savings are replay estimates based on old full runs,
not measured live pause/resume savings.

To extend the completed GSM8K checkpoint-2 replay to the later saved checkpoints
4 and 6, run both new 200-call plans and compare them with the existing checkpoint
2 analysis. The existing checkpoint-2 replay is reused; it is not billed again.

```sh
make week4-pruning-prepare PRUNING_TASK=gsm8k PRUNING_FIRST=200 PRUNING_CHECKPOINT=4 PRUNING_KEEP=8
PLAN4=$(ls -td artifacts/runs/week4-pruning-gsm8k-plan-* | head -1)
make week4-pruning-prepare PRUNING_TASK=gsm8k PRUNING_FIRST=200 PRUNING_CHECKPOINT=6 PRUNING_KEEP=8
PLAN6=$(ls -td artifacts/runs/week4-pruning-gsm8k-plan-* | head -1)

make week4-pruning-check PRUNING_PLAN_DIR="$PLAN4"
make week4-pruning-check PRUNING_PLAN_DIR="$PLAN6"
make week4-pruning-live PRUNING_PLAN_DIR="$PLAN4" APPROVED_CALLS=200
make week4-pruning-analyze PRUNING_PLAN_DIR="$PLAN4"
ANALYSIS4=$(ls -td artifacts/runs/week4-pruning-gsm8k-analysis-* | head -1)
make week4-pruning-live PRUNING_PLAN_DIR="$PLAN6" APPROVED_CALLS=200
make week4-pruning-analyze PRUNING_PLAN_DIR="$PLAN6"
ANALYSIS6=$(ls -td artifacts/runs/week4-pruning-gsm8k-analysis-* | head -1)

make week4-pruning-compare PRUNING_ANALYSIS_DIRS="artifacts/runs/week4-pruning-gsm8k-analysis-20261108T055424Z-e3057cd8 $ANALYSIS4 $ANALYSIS6"
```

## Routing (weak LLaDA -> Jev gate -> strong model)

Offline replay of a router that returns LLaDA's answer when Jev's correctness score is at least a threshold
and otherwise asks a strong model (R1), with Jev selection among k LLaDA answers (R2) and the Week 5
checkpoint early exit (R3). Costs stay in separate units: `usd` is the token bill (Jev plus strong-model API
list prices from `configs/routing/routing-protocol-v1.json`; LLaDA runs on our GPU and is not billed),
`gpu_s` is GPU seconds and `latency` is serial seconds. Thresholds are cross-fitted on two hash folds.
`make routing-help` lists the targets.

Inputs are saved runs listed in `configs/routing/dev-sources-v1.json`. The Week 5 hosted extension and
checkpoint data come from the private Hugging Face dataset `jd497/jev-dllm-experiments`; download
(`hf download jd497/jev-dllm-experiments --repo-type dataset --local-dir artifacts/downloads/hf-jd497`), check
`SHA256SUMS`, and extract each archive under `artifacts/downloads/hf-jd497-extracted/<archive name>/`.

```bash
make routing-test PYTHON=python3
make routing-analyze PYTHON=python3                      # R1/R2 curves, operating points, summary.md
make routing-checkpoints PYTHON=python3 TASK=gsm8k POOL=... JEV_PLAN=... LABELS=...   # once per task
make routing-early-exit PYTHON=python3 CHECKPOINTS="gsm8k=DIR math=DIR mbpp=DIR"
make routing-freeze PYTHON=python3 ANALYSIS_DIR=...      # writes routing-freeze-v1.json, never overwrites
make routing-check PYTHON=python3
```

### Strong-model probe (paid)

`routing-probe-run` is the only step that calls an API. It sends one answer per question for a fixed
subset of the development questions (20 per task by default, chosen by hash) in plain answer mode, as in
the Week 5 hosted extension: thinking off (DeepSeek `thinking: disabled`, OpenAI `reasoning_effort` at its minimum (`none`; GPT-6.2 only accepts `low` and up, so `low`),
Claude Sonnet `thinking: between_tools`), the same prompt text and the same output caps (2048 / 4096 / 2048
tokens). Claude Opus 5.5 cannot turn thinking off (the API rejects it), so it runs at the lowest effort.
Before every request the worst case (prompt plus the output cap at list price) is reserved, so recorded
spend stays under the budget (default $5 in `configs/routing/strong-probe-v1.json`). Runs resume: rerunning sends only unanswered requests. Keys are
read from the environment and never written; raw responses are kept under `raw/` for audit.

```bash
make routing-probe-setup PYTHON=python3                  # .venv-probe with the anthropic and openai SDKs
export ANTHROPIC_API_KEY=... OPENAI_API_KEY=... DEEPSEEK_API_KEY=...   # set in your own shell
make routing-probe-plan PYTHON=python3                   # default: deepseek-v4-pro-peak, gpt-6.2-astra, gpt-6.2-sol, claude-sonnet-5-5, claude-opus-5-5
RUN=$(ls -td artifacts/runs/strong-probe-* | head -1)
make routing-probe-run RUN_DIR="$RUN" PROBE_LIMIT=1      # one question per model and task: check real spend first
make routing-probe-run RUN_DIR="$RUN"                    # the rest, still under the budget
make routing-probe-label PYTHON=python3 RUN_DIR="$RUN"   # MATH needs MATH_PYTHON; MBPP needs Docker running
```

`summary.md` shows each probe model's accuracy, tokens, cost and latency per task next to LLaDA, the Jev
gate and the strong models already measured on the same questions. The graded answers are written as
`hosted_pool` directories under `$RUN/pools/<model>/<task>/` (labels in `evaluation_private/`).

### Wrap-up analyses (offline; no API calls, no GPU)

These scripts replay saved records (Week 5 LLaDA trajectories with checkpoints, Jev scores, strong-model answers) and
write `artifacts/runs/<name>-<timestamp>/` with `summary.md`. Thresholds are cross-fitted on two hash folds; intervals are
paired bootstrap (2,000 resamples, seed 20261008).

```bash
python3 scripts/pruning_strategies.py cache        # build the Week 5 cache (needed by the scripts below)
python3 scripts/pruning_strategies.py reproduce    # must match the Week 5 grid
python3 scripts/pruning_strategies.py analyze      # stronger pruning strategies vs complete sampling at matched budget
python3 scripts/pruning_figure.py --run artifacts/runs/pruning-strategies-...   # needs matplotlib
python3 scripts/routing_pruning.py                 # R4 (pruning + selection + routing) and R3 on one source
python3 scripts/routing_money.py                   # line A for money: free LLaDA samples, vote, agreement-aware gate
python3 scripts/routing_early_stop.py              # R5: stop hopeless questions at a checkpoint and escalate
python3 scripts/pruning_check_signal_by_block.py   # supporting checks (all negative), see the final report
python3 scripts/pruning_check_within_vs_across.py
python3 scripts/pruning_check_wide.py
python3 scripts/pruning_check_adaptive.py
```

`scripts/routing.py`, `src/jev_dllm/experiments/routing.py` and `routing_checkpoints.py` are pinned by the freeze
records in `configs/routing/`; `make routing-check` fails if they change.

## Repository and local files

- `src/jev_dllm/`: generators, public request adapters, selectors, private evaluation and operations.
- `Makefile`: the single command entry point for setup, generation, selection, scoring and recovery.
- `scripts/`: Python entry points called by the Makefile.
- `configs/`, `prompts/`, `requirements/`, `data/manifests/`: reproducible experiment settings and provenance.
- `tests/`: isolation, integrity, parser and workflow checks; mock requests incur no API charges.
- `docs/`, the research PDF, `reports/`, `artifacts/`, datasets and credentials: local only, ignored by Git.

Unused future interfaces and detailed module notes also stay local. Frozen profiles and scored implementations must retain their recorded hashes. A new experiment or scoring policy needs a separate version. Preserved comments in historical configurations are experiment metadata, not additional runnable project components. Core smoke tests do not establish model quality. Each completed analysis retains its scoring policy and protocol deviations; later research milestones need their own experiments.

This public snapshot includes experiment implementations and reproducibility inputs. Generated answers, evaluation results, research reports, model weights and credentials are excluded. Inspect tracked files with `git ls-files` and staged changes with `git diff --cached --stat` before publishing changes. Ignore rules do not remove files from earlier Git history.

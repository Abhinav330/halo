# Handoff for the teammate's AI agent

Written 3 Dec 2026 for a Claude Code (or other AI) session that is new to this project. Read it once, top to
bottom. After that, [STATUS.md](STATUS.md) says where things stand and [DECISION_LOG.md](DECISION_LOG.md) says
why (it is long: grep it, don't read it whole). If this file and STATUS.md disagree, STATUS.md is newer.

## 1. The mission in one paragraph

Halo competition, track `ft-gpt-oss`. We post-train **gpt-oss-20b** so that, given a plain-text description of an
AI system and a list of EU AI Act requirement IDs, it writes a **JSON gap report**: one finding per requirement,
each with a status (`met`, `gap`, `insufficient_information`, `not_applicable`, or the fixed `not_assessable`), an
exact quote from the description as evidence, a rationale, and a remediation. The shape is fixed by
[Datasets/gap_report.schema.json](Datasets/gap_report.schema.json). First complete push **11 Dec**, final push **12 Dec**; the hard cutoff
is **Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC; 1:29 PM IST)**. If SFT is not finished by **7 Dec**, we drop GRPO.

## 2. The pipeline and where we are

| # | Step | State on 3 Dec |
|---|---|---|
| 1 | Dataset A, the rulebook | Done, frozen v2.0.0, public on HF |
| 2 | Examiner (how we score a report) | Built; LLM judge chosen and run once; human eval dropped (4 Dec) |
| 3 | Dataset B, the case library | Done, frozen v1.0.0, public on HF |
| 4 | Baselines on the test split | Done for 7 models (section 5, items 5 and 6) |
| 5 | Dataset C, teacher traces | Two strategies, `build.py --strategy plain|clear`. Final: `clear`, up to 3 wrong statuses and no real gap called met, 580 train / 93 eval / 95 test rows, repo `charlie-halo/halo-eu-ai-act-gap-dataset-sft` (SFT loads config `sft`) (plain built, not used). Uploaded; SFT done 5 Dec, best `checkpoint-75` (STATUS.md row 6) |
| 6 | SFT (LoRA, stock Halo on HF Jobs, early stop in `Train/SFT/train_sft.py`) | Done 5 Dec: v2 `checkpoint-75` scores 0.649 (base 0.286) with the summary recounted in serving (`run_eval.py --recount_summary`, both models); 0.077 without it. Eval-split sampling sweep chose temperature 0.3, effort low; on test with it: 0.857 (base 0.422) (STATUS.md row 6, DECISION_LOG 5 Dec) |
| 7 | GRPO, reward = Examiner section 1 | Optional, not started |
| 8 | Final eval and submission | Submission model chosen 6 Dec (user): v5 Charlie = v5c checkpoint-300; logged only, manifest not yet changed |

## 3. The data, as a mental model

**Dataset A, the rulebook** (`Datasets/Dataset_A/Dataset_A.json`). 315 requirements from the EU AI Act for
high-risk systems, each with a stable ID such as `AIA-13-3-b`. 40 of them are not obligations of a provider or
deployer (authority tasks, scope notes), so their status is always `not_assessable`. **The IDs are frozen**:
changing one means relabelling Dataset B. HF: `charlie-halo/eu-ai-act-rulebook`, tag `v2.0.0`.

**Dataset B, the cases** (`Datasets/Dataset_B/data/{train,eval,test}.jsonl`, 812 / 102 / 102, split by system).
Each record is one AI system. Key fields:
- `ids`: the 20 to 33 requirements this case asks about (in rulebook order).
- `brief`: what the writer model was told to do per requirement: `covered`, `shortfall` or `silent`.
- `gold`: the correct status per ID. It comes **from rules, not from a model**: covered → `met`,
  shortfall → `gap`, silent → `insufficient_information`; plus `not_applicable` (out of scope for this system)
  and `not_assessable` (the 40 fixed ones).
- `kind`: `normal`, `clean`, or a trap: `trap_biometric`, `trap_planned` (the text describes plans, not facts),
  `trap_subtle`.
- `description`: the text the model reads. DeepSeek-V4-Pro-0813 wrote these on Nebius.

HF: `charlie-halo/halo-eu-ai-act-gap-cases`, tag `v1.0.0`. **Never train or tune on `test`.** Known label noise is
in DECISION_LOG §11.

**Dataset C** does not exist yet. Plan: the teacher model **DeepSeek-V4.1-Flash-1017** (on Nebius) writes a short analysis
and a gap report for each train case; we keep the ones that pass our checks and use them for SFT. Section 5a says what we
tried and what is still open.

## 4. The Examiner: how a report is scored

All in `Examiner/`. One command runs everything: `run_eval.py` (it calls the model, saves outputs, scores them).

**Section 1, `examiner.py`** (free, pure code; it will also be the GRPO reward).
- A report is **valid** only if it is JSON, matches the schema, lists exactly the case's IDs in rulebook order,
  and its `summary` counts match the findings. An invalid report scores 0.
- Score = 0.8 × status + 0.2 × rules. Status credit: right = 1; gap ↔ insufficient_information = 0.5;
  met → insufficient_information = 0.25; **false assurance** (saying `met` when the gold is gap or
  insufficient_information) = −0.5. Findings are weighted by inverse gold frequency.
- Rules: evidence must be an exact quote of at least 4 words; one quote may back at most 3 findings.
- Not scored: the `not_assessable` IDs, `AIA-AVIII-A-3` everywhere, and `AIA-49-4` in 4 noisy train cases.

**Section 2, `judge.py`** (paid). An LLM judge reads each finding whose status is already right and says
pass or fail: do the evidence, rationale and remediation match what the requirement actually says?
- `--control` also feeds it findings with rationale and evidence rotated between requirements. A good judge
  fails nearly all of them (`control_fail_rate`).
- `right_for_right_reason` = findings that are status-correct **and** passed ÷ all scored findings.
- Verdicts are cached and keyed by model and `PROMPT_SHA`, a hash of the whole `judge.py` file. **Any edit to
  `judge.py`, even a comment, makes old verdicts stale**, so the judge re-runs.

Other tools: `dedup.py` (train vs eval/test overlap: 0 exact), `audit.py` (blind sheet for 10 test cases, waiting
for labels).

## 5. What we decided on 3 Dec, and why

1. **Teacher = DeepSeek-V4.1-Flash-1017** (the user's call: cheap, and as good as the bigger models).
2. **7-model comparison** on 10 test cases each, all on Nebius, to pick a judge and see which models can do the
   task at all:

   | Model | Score | Valid | Macro-F1 | False assurance | $ per 1k reports |
   |---|---|---|---|---|---|
   | DeepSeek-V4.1-Flash-1017 | 0.821 | 1.0 | 0.74 | 0.16 | 12.9 |
   | Kimi-K3.1-Pro | 0.776 | 0.9 | 0.86 | 0.18 | 49.3 |
   | Qwen3.8-27B | 0.745 | 1.0 | 0.77 | 0.23 | 30.7 |
   | GLM-5.2 | 0.587 | 0.7 | 0.86 | 0.14 | 58.9 |
   | gpt-oss-120b | 0.149 | 0.3 | 0.49 | 0.52 | 2.7 |
   | Qwen3-30B-A3B | 0 | 0.0 | – | – | 1.4 |
   | Nemotron-3.5-Lightning | 0 | 0.0 | – | – | 4.1 |

   Why the low ones fail: gpt-oss-120b and Qwen3-30B write `summary` counts that do not match their findings;
   Nemotron writes its thinking into the answer and hits the 16k token limit; GLM hit the limit on 3 of 10.
3. **Judge = DeepSeek-V4.1-Flash-1017 on Nebius**: best score and cheap. Pinned settings: temperature 0,
   `reasoning_effort` "low", `max_tokens` 16000. Judge prompt hash now `5707427e5186`. Pilot on 2 cases:
   pass rate 0.81, control fail rate 0.91, 0 errors. We dropped Claude Sonnet on OpenRouter (the old default in
   DECISION_LOG §12; that section is superseded).
4. **gpt-oss-120b on the full test split** (102 cases), the first real baseline:
   - Section 1: score **0.273** (95% CI 0.21–0.34), valid **0.44**, macro-F1 0.65, false assurance 0.32.
   - Invalid reasons: summary count mismatch 49, wrong findings 4, schema 3, not JSON 1.
   - Weakest kind: `trap_planned` (0.10). Best: `clean` (0.49).
   - Judge: 45 valid reports, 688 findings, pass rate 0.82, right_for_right_reason 0.255, control fail 0.92.
   - **What it means for training:** the biggest, easiest win is teaching the model to write `summary` counts that
     match its findings. After that: planned-use traps, and telling gap from insufficient_information.

5. **Full baselines, 5 models, all 102 test cases, with judge and `--control`:**

   | Model (102 test cases, all real calls) | Score (95% CI) | Valid | Macro-F1 | False assurance | Judge pass | Right for right reason | Gen cost |
   |---|---|---|---|---|---|---|---|
   | DeepSeek-V4.1-Flash-1017 (teacher) | 0.789 (0.75–0.83) | 0.95 | 0.79 | 0.17 | 0.93 | 0.74 | $1.25 |
   | Qwen3.8-27B | 0.707 (0.65–0.76) | 0.90 | 0.81 | 0.22 | 0.92 | 0.70 | $2.99 |
   | gpt-oss-120b | 0.273 (0.21–0.34) | 0.44 | 0.65 | 0.32 | 0.82 | 0.26 | $0.27 |
   | **gpt-oss-20b (our base model, OpenRouter)** | **0.068 (0.04–0.11)** | **0.15** | 0.49 | 0.55 | 0.60 | 0.05 | – |
   | Nemotron-3.5-Lightning | 0 | 0.00 | – | – | – | – | $0.42 |

   - **gpt-oss-20b is where we start, and it is weak:** only 15 of 102 reports are valid. Why the other 87 fail:
     summary counts wrong 40; schema 30 (mostly the `remediation` field left out, some empty `findings`, a few
     made-up statuses such as `not_resolved`); not JSON 11 (5 refusals like "I'm sorry, but I can't comply",
     1 "No output.", 5 broken JSON); wrong requirement list 6. It also says `met` too easily (false assurance 0.55) and
     almost never uses `insufficient_information` (F1 0.12).
   - **So SFT on teacher traces must first teach the format:** every field, the exact ID list, matching
     summary counts, and no refusals. That alone moves reports from score 0 to scored. Then the statuses.
   - The teacher DeepSeek is the best model, so it is the right teacher; its weakest kind is `trap_subtle`
     (0.61). Qwen3.8-27B is second but 2.4× the cost.
   - Nemotron is unusable: it writes its thinking into the answer and hits 16k tokens on 101 of 102.

6. **Three more runs on the same 102 test cases** (report only, by the teammate): DeepSeek with the `detailed` teacher prompt 0.768,
   Inkling-2-Small 0.720, GLM-5.3-Flash 0.453. On 11 Dec, through OpenRouter: Qwen4-Max 0.839, Qwen4-35B-A3B 0.742, Mistral-Large-4.0 0.401. All rows: `Benchmarking/EXPERIMENTS.md`.

Full tables, failure details and dropped options: DECISION_LOG, the sections dated 3 Dec 2026.

## 5a. Dataset C: what the teammate tried, and where to go now

The full account is **DECISION_LOG §13**. The short one:

**What we want:** examples with short, correct reasoning, because the 20b thinks about 585 tokens on its own and DeepSeek about 6,700.

| Tried | Result | Now |
|---|---|---|
| `detailed` prompt: private thinking, then a short written analysis, then the JSON | 1,060 tokens of clean reasoning; test score 0.768 against 0.789, inside the noise | Keep the format |
| Lower temperature, top_p, effort, thinking limits | Nothing gives short and complete thinking | Dropped |
| Show DeepSeek the gold and ask it to fix its lines | Fixed 3 of 19, disputed 16 | Dropped |
| Swap wrong lines for right ones, from GLM or a second DeepSeek answer | Small gain, lines can clash; DeepSeek repeats its mistakes | Dropped |
| `clear` prompt: a check before each status | Shortfalls called `met` 10 to 1, usable examples 6 to 11 of 20; but **it failed our own test**: right lines 335 against 338 | Best candidate, not proven |

**What is still wrong:** on systems with a documented Article 6(3) "not high-risk" claim, DeepSeek rejects the claim and grades
everything, while our gold says `not_applicable`. 50 train, 4 eval and 2 test cases. `clear` passed none of the 4 it saw.

**Decided 4 Dec:** both plans stay, chosen by `build.py --strategy`: `plain` (the lead's: plain prompt, raw reasoning) and `clear` (this plan: `clear63` = `clear` + the Article 6(3) rule, trains on the analysis; pilot of 100 next, STATUS.md).

**Direction we proposed:**
1. Stop prompt experiments. Do a tiny SFT run with the 28 examples that already pass, to prove the training path.
2. Add one Article 6(3) rule to `clear` and make the first 100 real examples. Continue to 812 only if the limits in §13 hold.
3. Choose on eval, report on test once.

**Before any SFT run, read DECISION_LOG §14.** Halo's shipped gpt-oss recipes use `gpt-oss-multiturn.jinja`, which replaces our analysis
with an empty section and raises no error. Use `gpt-oss-harmony.jinja` with `force_chat_template: true`, the analysis in a `thinking`
field, `assistant_message_template: assistant<|channel|>analysis` (with the cookbook's `<|start|>assistant`, Halo 1.3.0's
completion-only masking drops the whole analysis; DECISION_LOG 5 Dec), `low` effort per row and `max_length: 12288`.

**Waiting for the lead:** train on the short analysis? use the gold to filter train examples? 2 or 3 wrong statuses allowed? counts written
by code in the product? Also: read the Nebius and DeepSeek terms on training with outputs, and look at the doubtful labels in §13.

## 6. How to run things

Run from `competition/`. Keys are read from the repo-root `.env` (`NEBIUS_API_KEY`, `OPENROUTER_API_KEY`, ...).

```bash
uv run python Examiner/run_eval.py --name <folder> --base_url <url>/v1 --model <id> --api_key_env NEBIUS_API_KEY --limit 5
uv run python Examiner/run_eval.py --name <folder> --base_url <url>/v1 --model <id> --api_key_env NEBIUS_API_KEY --judge --control
uv run python Examiner/run_eval.py --name <folder> --score_only      # rescore saved outputs, free
uv run python Examiner/judge.py --run Benchmarking/<folder> --dry-run   # print one judge prompt, free
uv run python Examiner/run_eval.py ... --teacher_prompt clear        # add a Dataset C prompt, score only its JSON part
uv run python Datasets/Dataset_C/pick.py --self-test                 # free; pick.py, --clear and --confirm are paid the first time
uv run python Benchmarking/experiments.py                            # rewrite EXPERIMENTS.md from the saved replies, free
```

- Nebius: `https://api.tokenfactory.nebius.com/v1`. OpenRouter: `https://openrouter.ai/api/v1`.
  **gpt-oss-20b is not on Nebius**, so its baseline goes through OpenRouter.
- Defaults: reasoning_effort low, temperature 1.0, max_tokens 16000, 16 workers.
- Runs **resume**: re-running the same `--name` only calls the model for cases not yet saved.
- Results land in `Benchmarking/<name>/`: `outputs.jsonl`, `meta.json`, `summary.json` (section 1 under `code`,
  judge under `judge`), `judge.jsonl`, `judge.json`. `Benchmarking/` is committed. Run `experiments.py` after each new run.
- More commands (fresh set, MMLU): [Examiner/README.md](Examiner/README.md).
- **SFT** (paid, 2x H200 on HF Jobs, stock Halo image + our early-stop wrapper): commands in (the job runs `run_sft.sh`; our BF16 base `charlie-halo/gpt-oss-20b-BF16`, which every merge uses, is saved by a separate cpu-xl job, `export_base.py`, command in Eval/README.md)
  [Train/SFT/README.md](Train/SFT/README.md). Every checkpoint is pushed to one Hub repo; nothing stays on the job's disk.
- **Benchmark the SFT model** (paid, 2 HF Jobs: merge on cpu-xl, vLLM generate on h200): commands in
  [Eval/README.md](Eval/README.md). Outputs go to `<SFT repo>/evaluation/<name>/`; download them to
  `Benchmarking/<name>/` and run `--score_only` there.
- **AIReg-Bench** (public EU AI Act compliance benchmark, 120 items, 3 legal experts): `Eval/aireg_bench.py`;
  ours via `eval_job.py generate --cases aireg`. Commands in [Eval/README.md](Eval/README.md), data in
  `Datasets/AIReg-Bench/`, results in `Benchmarking/AIReg-Bench/results.md`.
  Outcome: base kappa 0.711; ours 3/120 parsed, and no sampling setting fixes it (dry run in
  `Benchmarking/AIReg-Bench/dry-run/`, 0/12 parsed in all 4 settings). LoRA scaling toward the base tried (5 Dec, `Eval/eval_job.py --scale`): eval split 0.797 / 0.510 / 0.0 at S = 0.75 / 0.5 / 0.25 vs 0.871; none qualified, S = 1 kept. A known limitation. Next (5 Dec): SFT v3 = `clear` + 600/50 general rows of the base model's own answers from `andyrdt/gpt-oss-20b-rollouts` (`Datasets/Dataset_G/general.py`, built locally), router-only modules_to_save, lr 5e-5 (`Train/SFT/gptoss-20b-lora-h200-v3.yaml`); dataset published and smoke passed; full run `6b141499` done (best checkpoint-150, eval_loss 0.6015); merged; eval split 0.860 vs v2 0.871 (valid 100/102): v3 does not replace v2, v2 stays the submission model; v3 AIReg-Bench 117/120 parsed, 0 loops, kappa 0.626 (v2 3/120, base 0.711 OpenRouter, 0.744 on our own vLLM serving; AIReg uses the pre-Omnibus 2024 text, differing from ours in substance only on Art 10, and scores a holistic 1-5 per article, not our gap report; v3 is worse on all 5 articles, so the drop is not the law version, DECISION_LOG 5 Dec) v3 AIReg drop diagnosed (5 Dec): v3 carries our task's thinking template (Article 6 classification first, strict 'not stated = gap') into AIReg's prompt; low effort was 79% task rows; general rows had no legal content. Fix ideas for a v4 in DECISION_LOG. v4 data builder written (5 Dec, `Datasets/Dataset_G/v4.py`): 762 legal prompts (LegalBench, LEXam, eu-ai-act-structured) answered by the base through OpenRouter ; generated ($0.14), 595 of 762 kept, published as `charlie-halo/halo-eu-ai-act-gap-dataset-sft-mix-v4` v1.0.0 (train 1,515 / eval 153 / test 95); training config `Train/SFT/gptoss-20b-lora-h200-v4.yaml` written (v3's config, only data changed; commands in Train/SFT/README.md "SFT v4"); smoke `6b1443cd` passed; full run `6b14453a` done, best checkpoint-180 (eval_loss 0.573); merged, eval split 0.880 (v2 0.871); test 0.855 (v2 0.857); AIReg-Bench kappa 0.787 on 116/120 when `**Compliance:**` bold is stripped (official parser 0.770 on 74/120; base 0.744, v3 0.624). v2 vs v4 submission choice open; MMLU (Halo exam_qa, Halo defaults, 6 Dec): base 0.840, v4 0.760 (-8.0, worse on 56/57 subjects, maths/science worst), DECISION_LOG 6 Dec. See Train/SFT/README.md "SFT v3" and DECISION_LOG.

## 7. Rules you must follow

- **Paid runs** (Nebius, OpenRouter, Modal): give the user the command; run it only if they say so.
- **Keys** live only in `.env`. Never print, log or commit them.
- **Commit or push** only when the user says so, and only to `origin` (branch `work`). Never push to the public
  fork or upload to Hugging Face without the user's word in the same conversation.
- **Frozen:** Dataset A IDs, Dataset B, the schema. Don't regenerate or relabel without the user's decision.
  Seed 3333 is used; seed 4444 is reserved for the fresh held-out set.
- **Never add fields** to `submission.yaml`.
- `topics_human_reviewed.json` was **written by Claude and reviewed by a human**. Never call it human-written.
- Halo's App skips files over **10 MB**; keep committed files below that.
- **Log** every step, decision and dropped option in DECISION_LOG.md; keep STATUS.md current.
- **Agent trajectories** (added 9 Dec): before any of your Claude Code sessions go public, follow
  [trajectories/README.md](trajectories/README.md) in order: check Anthropic's terms (summary there), scrub with
  `trajectories/scrub_trajectories.py`, scan with gitleaks, and upload only with the user's word. Never use the
  transcripts as training data: the terms forbid training models that compete with Anthropic.
- **`submission` branch** (added 9 Dec): the code we hand in is branch `submission` (one commit on base_commit db5cca3f,
  under 100 MB; see DECISION_LOG.md, 9 Dec). Keep working on `work` and never commit or push to `submission` or the
  public fork yourself. The user copies finished changes from `work` onto `submission` and pushes `submission` last,
  because the judges compare the fork with the newest code in the private repo. Never commit files over 10 MB, and keep
  big run outputs out of `submission` (list them in `Benchmarking/NOT_IN_THIS_BRANCH.md`).

## 8. Known risks and open items

- DeepSeek models wrote the test texts, are the teacher, and are the judge. The judge may favour reports that
  sound like DeepSeek. The human eval that was to check this was dropped (4 Dec) to
  leave time for GRPO, so this risk is unchecked; say so in the writeup.
- OpenRouter routes to different providers, so gpt-oss-20b results can vary run to run.
- Label noise in Dataset B (DECISION_LOG §11); the blind audit is not labelled yet.
- Nothing has been trained yet: we do not know if Halo, HF Jobs and our data format work together, or what a run costs.
- The judges run our eval command with 3 seeds and test on fresh items. Seed option added 6 Dec (`run_eval.py --seed`, `eval_job.py --seed 0 1 2`); our own 3-seed numbers are not measured yet (paid). Mix v7 (maths at high effort only) is built locally, not trained; it now needs the hard-extra rows from `Datasets/Dataset_G/hard_extra.py` (90 questions in 9 subjects, 3 multipart; answers capped at 30000 tokens so rows stay under 32768; generated 6 Dec: 71 rows; v7 rebuilt with them, train 2216, published as mix-v7 v1.0.0; v7 Alpha trained, best checkpoint-280: test 0.881, eval 0.872, MMLU-val 0.835, MMLU test 0.795, AIReg 0.820 on 111/120; does not beat v5 Charlie) (DECISION_LOG 6 Dec). **FINAL (user, 6 Dec): submission model is v5 Charlie (v5c checkpoint-300); no more training.** Its 3-seed numbers are still unmeasured.
- Our filter may keep mostly easy cases. Compare the kinds of kept and dropped cases after the first 100 examples.
- Kept examples can still have up to 2 wrong statuses, so the 20b learns some mistakes.
- The 20b gets the normal prompt, without the teacher's extra rules. It has to learn them from the examples.
- The gold takes the provider's word on Article 6(3). A lawyer may not; say so in the writeup.
- The terms of Nebius and DeepSeek on training with outputs are not read yet.
- Distilled small models can loop more than their teacher, so test the sampling temperature of the trained 20b on eval.
- Never commit files over 10 MB (Halo rule): Dataset C data lives on HF, `dsC-*` run outputs stay local
  (both git-ignored, untracked since 4 Dec; older commits still hold them).
- Not done yet: fresh held-out set (seed 4444), MMLU on the
  base model, Dataset C.

## 9. Where to look

| Question | File |
|---|---|
| Where are we now? | [STATUS.md](STATUS.md) |
| Why did we choose X? | [DECISION_LOG.md](DECISION_LOG.md) (grep) |
| Setup, layout | [README.md](README.md) |
| Examiner commands | [Examiner/README.md](Examiner/README.md) |
| Report format | [Datasets/gap_report.schema.json](Datasets/gap_report.schema.json) |
| Run results | `Benchmarking/<model>/summary.json` |
| Every run with its settings, prompts and cost | [Benchmarking/EXPERIMENTS.md](Benchmarking/EXPERIMENTS.md) |
| How to build Dataset C, what failed | DECISION_LOG §13 |
| SFT settings for gpt-oss, the template trap | DECISION_LOG §14 |
| Rules for Claude here | [.claude/CLAUDE.md](.claude/CLAUDE.md) |

- 6 Dec, MMLU-val (Halo exam_qa, 1,531): base 0.896, v4 0.785, v4@0.75 0.809 (task eval 0.817), v4@0.5 task eval 0.062 (broken); v2 not measured (loops). WiSE-FT scaling is not the fix; next: v5 anti-forgetting retrain (DECISION_LOG 6 Dec).
- 6 Dec, v5 built (DECISION_LOG 6 Dec): Dataset_G/v5.py, general rows 900/50 at 20/60/20 effort incl. NuminaMath-CoT + WildChat-1M rollout shards; configs Train/SFT/gptoss-20b-lora-h200-v5a.yaml (attention LoRA, lr 5e-5) and -v5b.yaml (attention+experts, lr 2e-5), router frozen. Next: MMLU parquets for the overlap check, v5.py mix, push (approval), two SFT runs.
- 6 Dec, v5 results (DECISION_LOG 6 Dec): dataset mix-v5 v1.0.0 published; task eval v5a 0.758 / v5b 0.828 (v4 0.880); MMLU-val v5a 0.848 / v5b 0.837 (base 0.896, v4 0.785). Neither qualifies (MMLU not within 1 point, task worse); test split and benchmarks not run. v2 stays the submission model; next step is the user's call.
- 6 Dec, SFT v5c (v4's config on mix-v5 data, DECISION_LOG 6 Dec): checkpoint-300 task eval 0.875 (v4 0.880, within CI), MMLU-val 0.847 (v4 0.785, base 0.896); checkpoint-180 0.865 / 0.852. Best trade-off so far; test split not run yet (user's call).
- 6 Dec, v5c checkpoint-300 test split 0.891 (v4 0.855, v2 0.857), valid 100%, false assurance 0.115; best test score so far. Next: MMLU test + AIReg-Bench (user's call), then submission choice.
- 6 Dec, v5c checkpoint-300 benchmarks (report only): MMLU test 0.794 (base 0.840, v4 0.760); AIReg-Bench kappa 0.761 lenient / 0.755 official (v4 0.787, base 0.744). Submission choice v2 vs v5c is the user's call.
- 6 Dec, Kimi-extra (kimi_extra.py): 136 synthetic rows for 10 weak MMLU-val subjects (3/6/5 low/medium/high each), all answers checked against a key, gpt-oss-style rewritten thinking, MMLU exact/8-word/fuzzy overlap check (4 dropped). Not yet in a mix.
- 6 Dec, **submission model = v5 Charlie (v5c checkpoint-300)**, user decision, logged only (`submission.yaml` unchanged). Runs are presented in the NATO alphabet (v5a Alpha, v5b Bravo, v5c Charlie, Delta, Echo...). Write-up: name and HF-tag every model and dataset, reproducible code only for v5 Charlie, told as found issue, diagnosis, experiments, gap, fix; base idea the Deliberative Alignment paper, problem AI governance. v6 evals continue as an experiment. DECISION_LOG 6 Dec.
- 6 Dec, v6 checkpoint-260 (report only): test 0.891 (valid 100%, false assurance 0.088; ties v5 Charlie 0.891), MMLU test 0.670 (v5 Charlie 0.794, base 0.840), AIReg-Bench kappa 0.724 lenient on 120/120 / 0.712 official on 82/120 (v5 Charlie 0.761, base 0.744). v6 is worse than v5 Charlie on general ability and AIReg with no task gain: the Kimi-written rows hurt; v5 Charlie stays the submission model. Chart `Benchmarking/plots/9_model_comparison.png` (labels use the NATO names); EXPERIMENTS.md regenerated.
- **DECIDED (user, 6 Dec): checkpoint selection from now on = the lowest eval_loss checkpoint only.** No more merging and evaluating 2-3 checkpoints per run: merge, evaluate and benchmark only the best-eval_loss checkpoint. Reason (user): so far that checkpoint performed best (v6: checkpoint-260 had the lowest eval_loss and the best task and MMLU-val scores). Dropped: the multi-checkpoint task-eval + MMLU-val selection sweep. MMLU-val is still run on the chosen checkpoint as a check.
- 6 Dec, **why v6 Alpha got worse (diagnosis):** not harder or longer thinking. On MMLU-val the answer length is unchanged (248 -> 236 tokens on target subjects, 164 -> 169 on others); the loss is broad forgetting (46 of 57 subjects down, untargeted subjects -14.9 points vs targeted -11.6; 288 right->wrong vs 66 wrong->right). The Kimi rows are off-distribution: Kimi answered at effort low (median 53 thinking tokens) and a rewrite that saw the answer key padded them to the medium/high budget, so they are 2-4x shorter than real gpt-oss traces (high 338 vs 1,327 median tokens), confident with no checking, with tiny bold answers (45-85 tokens vs 560-1,050). High-loss text, big weight updates. Next: v6 Bravo (same 140 questions, gpt-oss-20b's own correct answers, `Datasets/Dataset_G/gptoss_extra.py`). DECISION_LOG 6 Dec.
- 6 Dec, **v6 Bravo dataset ready (not published):** mix v6b = mix v5 + 134 rows whose answers and thinking are gpt-oss-120b's own (temperature 1.0, judged correct by 120b, then strict-checked by Kimi at effort high: all keys and final answers confirmed, 2 rows with a false claim dropped; questions still Kimi-written), no Kimi text. `Datasets/Dataset_G/v6b.py`, local `data/mix_v6b/` (train 2,178 / eval 173 / test 95). Median thinking 14/159/1,488 tokens by effort, cost ~$0.05. Next (user's word): publish, SFT, evaluate the lowest-eval_loss checkpoint only. DECISION_LOG 6 Dec.
- 6 Dec, **v6 Bravo done (report only, not the submission):** mix v6b published (`charlie-halo/halo-eu-ai-act-gap-dataset-sft-mix-v6b` v1.0.0); SFT `charlie-halo/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v6b`, lowest eval_loss checkpoint-260 (0.6218), the only one merged and evaluated. Test 0.875, eval 0.865, MMLU-val 0.834, MMLU test 0.785, AIReg kappa 0.780 lenient. Fixes v6 Alpha's forgetting (MMLU-val 0.702 -> 0.834) but stays just under v5 Charlie on task and MMLU; v5 Charlie remains the submission model. Chart `Benchmarking/plots/9_model_comparison.png`.

- 6 Dec: submission.yaml filled for v5 Charlie (all fields except writeup/post/url/video/trajectories). Open: repeats=1 (needs 3-seed runs), untracked artifact/config/code paths need committing, SUBMISSION.md not yet synced.
- 6 Dec: 3-seed test runs done (seeds 0/1/2, our vLLM, 1x H200): base mean 0.411, v5 Charlie mean 0.887; submission.yaml now repeats 3 with these means. Open: commit + push the 6 run folders and manifest; SUBMISSION.md not yet synced; writeup/post empty.
6 Dec: writeup Space built locally in competition/writeup_space/ (static index.html + README.md), checked in the browser (light, dark, mobile). Redesigned the same day at the user's request as a product page on top + paper below (no arXiv branding); rechecked light, dark, mobile. Open: user's word to create the public Space, then put its URL in submission.yaml writeup; X post; SUBMISSION.md sync; commit + push.
6 Dec: writeup redesigned a third time at the user's request: story-led, no paper style, improvement first in the hero, 9-chapter index, 17 charts + hero bar race, each with tooltip and table; rechecked desktop dark, mobile light, tooltips. Open: user's word to create the public Space, then its URL in submission.yaml writeup; X post; SUBMISSION.md sync; commit + push.
6 Dec: writeup rewritten at the user's request as a first-person blog (problem, Deliberative Alignment solution, step-by-step story with commands, YAML and all 17 charts; no em/en dashes). Checked in the preview (desktop, mobile, dark, console). Not published; waits for the user's word.
6 Dec: writeup Space published: https://huggingface.co/spaces/charlie-halo/charlie-eu-ai-act-gap-auditor (commit 9f5461d8, verified live); submission.yaml writeup filled. Open: X post, SUBMISSION.md body, trajectories, final_review true, commit + push to origin and the public fork (branch work, not on public yet).
6 Dec: live model demo Space dropped (not required); partner.url stays empty. DECISION_LOG 6 Dec.
6 Dec: SUBMISSION.md fully written and matched to submission.yaml (branch work). Open: X post, trajectories, final_review true, commit + push.
6 Dec: all changes committed (24dbcbc1) and pushed to origin work; origin main fast-forwarded to work. Not on the public fork yet. Open: X post, trajectories, final_review true, push to public.
6 Dec: Space links fixed (external links open in a new tab; HF/GitHub refuse iframes) and hero renamed v5 Charlie; Space commit d12353e1, verified live. Git commit pending.
7 Dec: HF model and dataset cards rewritten and live (scores in model-index, v5c card says serve merged/checkpoint-300). Open: X post link, trajectories, final_review true, commit Space fix + logs, push to public fork.

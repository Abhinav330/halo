# Where the project stands

Last updated: 4 Dec 2026 (Dataset C has two strategies, `build.py --strategy plain|clear`; plain built from `dsC-train-1/2`, misses the gate; clear pilot passed the gate (63% kept, 6(3) 7/7, gaps met 3.5%), full run next; human eval dropped; teacher eval-split run judged). Read this first after a `git pull`. The full history, with every decision and every
option we dropped, is in [DECISION_LOG.md](DECISION_LOG.md). Setup and commands are in [README.md](README.md).

**Goal:** post-train gpt-oss-20b (track `ft-gpt-oss`) to read a description of an AI system and write a JSON EU AI
Act gap report (`met` / `gap` / `insufficient_information` / `not_applicable`, exact quotes as evidence).
Schema: [Datasets/gap_report.schema.json](Datasets/gap_report.schema.json).
Dates: first complete push **11 Dec**, final push **12 Dec**; hard cutoff **Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC; 1:29 PM IST)**. GRPO is dropped if SFT is not done by 7 Dec.

## Pipeline

| Step | State | Where |
|---|---|---|
| 1. Dataset A, the rulebook | **Done, frozen v2.0.0**, public on HF | `Datasets/Dataset_A/` |
| 2. Examiner (section 1 code, section 2 LLM judge) | **Built**, self-tests pass; judge = DeepSeek-V4.1-Flash-1017 on Nebius, run once; human eval dropped 4 Dec (time goes to GRPO) | `Examiner/` |
| 3. Dataset B, the case library | **Done, frozen v1.0.0**: 1,016 cases split 812/102/102, public on HF | `Datasets/Dataset_B/data/`, HF |
| 4. Baselines on the frozen test set | **Done** for 7 models, full test split with judge. gpt-oss-20b 0.068 (valid 0.15); teacher DeepSeek 0.789; teacher on the eval split 0.756, judge pass 93.4% (4 Dec, these rows are the early-stopping set) | `Benchmarking/`, `Benchmarking/EXPERIMENTS.md` |
| 5. Dataset C, teacher traces (DeepSeek-V4.1-Flash-1017 on Nebius) | **Plain built, clear not built.** `build.py --strategy plain` -> `data/plain/`: 290 train rows (36% kept, misses the gate), 97 test. `--strategy clear` (`clear63`): pilot of 100 passed the gate (63 kept); full run next (user, paid) | `Datasets/Dataset_C/` |
| 6. SFT (LoRA only, 2x H200 on HF Jobs) | Retrain needed. Run `6b131b7a…` (best `checkpoint-75`, eval_loss 0.2136) scored 0.0 (base 0.068): Halo's completion-only masking never trained the analysis, so the model skips reasoning. A template-copy fix failed its smoke test (`6b132783`, 169k tokens unchanged: Halo 1.3.0 has no segment closer). Fixed instead with `assistant_message_template: assistant<|channel|>analysis` ; smoke `6b132c10` passed (251,862 unmasked tokens at step 5, was 169k); full run `6b132ed9` done (best checkpoint-75, eval_loss 0.3105, early stop at step 90) in the new repo `charlie-halo/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v2` (the old repo keeps the broken run; a mis-targeted job `6b132e62` overwrote its checkpoint-5, last clean commit `2027625d`), merged and generated (102/102, every row has reasoning); scored 0.077 (base 0.068), valid only 8.8%: 71 of 102 reports have summary counts that do not match their findings; user chose to recompute the summary in serving (`run_eval.py --recount_summary`, applied to both models): 0.649 (base 0.286), valid 78.4%. Sampling sweep on the eval split done: temperature 1 is worst (0.70, 85% valid); every setting at 0.6 or below scores 0.84-0.875 (ties); effort barely matters. Recommended temperature 0.3, effort low (0.871, 100% valid). Second eval sweep (temperature 0/0.1/0.2, low) done: all temperatures 0-0.3 tie (0.851-0.871); temperature 0 is not deterministic (rerun matches 26 of 102 outputs). Recommendation stands: temperature 0.3, effort low. Final test run (temperature 0.3, low): ours 0.857 (valid 98%), base 0.422 (valid 72.5%). Next: a seed option for run_eval.py and 3 runs per side (result.repeats >= 3), then submission.yaml `eval_command` / `result`. Repo deleted and recreated public 5 Dec; retrain with `run_sft.sh` ; our BF16 base `charlie-halo/gpt-oss-20b-BF16` comes from a separate CPU job, `export_base.py`, then merge + eval per `Eval/README.md`. DECISION_LOG 5 Dec entries | `Train/SFT/` |
| 6b. SFT v4 data | Builder written 5 Dec (`Datasets/Dataset_G/v4.py`): **Published** `charlie-halo/halo-eu-ai-act-gap-dataset-sft-mix-v4` v1.0.0: train 1,515 (task 580, legal 565, general 370), eval 153, test 95; 595 of 762 legal answers kept; v4 config `Train/SFT/gptoss-20b-lora-h200-v4.yaml` written, smoke passed (`6b1443cd`, 151k unmasked tokens at step 5); full run `6b14453a` done (best checkpoint-180, eval_loss 0.573, early stop step 225); merged; eval split 0.880 (v2 0.871, v3 0.860), valid 99%, false assurance 0.081; test 0.855 (v2 0.857, tie; false assurance 0.096 vs 0.134); AIReg-Bench kappa 0.787 on 116/120 with `**` stripped (official parser 0.770 on 74/120; base 0.744, v3 0.624); submission choice v2 vs v4 open; MMLU (Halo exam_qa, Halo defaults, 6 Dec): base 0.840, v4 0.760 (-8.0, worse on 56/57 subjects, maths/science worst), DECISION_LOG 6 Dec | `Datasets/Dataset_G/` |
| 7. GRPO (optional) | Not started | `Train/RL/` |
| 8. Final evaluation and submission | Submission model (user, 6 Dec, logged only, `submission.yaml` not yet changed): **v5 Charlie** = v5c checkpoint-300 (test 0.891, MMLU 0.794, AIReg 0.761); runs are named in the NATO alphabet (Alpha, Bravo, Charlie...); write-up: HF repo tags for every model and dataset, reproducible code for v5 Charlie only, story from the Deliberative Alignment paper to AI governance (DECISION_LOG 6 Dec). Manifest partly filled 4 Dec (tracks, data, builds_on, limits); big files git-ignored and untracked from the tip of `work`, history unchanged (DECISION_LOG, rules check) | `submission.yaml`, `SUBMISSION.md` |

## What exists

**Examiner** (`Examiner/`, commands in `Examiner/README.md`, design in DECISION_LOG §12)
- `run_eval.py`: the one command. Generates outputs from any OpenAI-compatible endpoint, then scores them.
- Section 1, `examiner.py` (free, the future GRPO reward): validity, cost-weighted status (false assurance −0.5),
  evidence rules, by-kind breakdown, 95% CI.
- Section 2, `judge.py` (paid): LLM judge, pass/fail per status-correct finding against the policy text;
  `--control` checks the judge.
- `dedup.py`: train vs eval/test, 0 exact, max similarity 0.029. `audit.py`: blind human sheet written to
  `Examiner/audit/` (10 test cases), waiting for labels.

**Dataset C preparation** (`Datasets/Dataset_C/`, full story in DECISION_LOG §13). Train cases only.
- `prompt_test.py`: all teacher prompts. Best so far: `clear` (= `detailed` plus a check before each status). DeepSeek writes a
  short analysis (about 1,060 tokens, the 20b's future reasoning), then `===REPORT===`, then the JSON.
- `pick.py`: rules for keeping an example, and the tests of `detailed` against `clear` on 2 x 20 train cases.
- `tune.py` (API settings) and `correct.py` (repairing lines with the gold): finished experiments, both dropped.
- `Benchmarking/experiments.py` writes `EXPERIMENTS.md`, the log of every run: settings, prompt text, scores, tokens, cost.

**Dataset A** (`Datasets/Dataset_A/`)
- `Dataset_A.json`: 315 requirements (275 assessable), each with a stable ID such as `AIA-13-3-b`. IDs are frozen:
  changing one means relabelling Dataset B.
- `dataset_builder.py`: rebuilds it from the saved snapshot. `--check` must pass.
- `HF_dataset_create.py`: publishes it. Live at <https://huggingface.co/datasets/charlie-halo/eu-ai-act-rulebook>,
  tag `v2.0.0`.

**Dataset B** (`Datasets/Dataset_B/`)
- `data/train.jsonl`, `data/eval.jsonl`, `data/test.jsonl`: the split, 812 / 102 / 102 (by system, per case
  kind, seed 3333). The same bytes are on Hugging Face:
  <https://huggingface.co/datasets/charlie-halo/halo-eu-ai-act-gap-cases>, tag `v1.0.0`
  (`load_dataset("charlie-halo/halo-eu-ai-act-gap-cases", revision="v1.0.0")`). **Never train or tune on `test`.**
- `dataset_b.jsonl` (the unsplit frozen file) is git-ignored: it is 11.9 MB and Halo's App skips files over 10 MB.
  Only the lead's machine has it. 1,016 cases, one AI system each, seed 3333. Each case names 20–33 requirement IDs and has a
  gold status for each. The gold comes from rules, not from a model. DeepSeek-V4-Pro-0813 wrote the texts.
  1,024 were planned; 8 failed and were dropped.
- `make_cases.py`: plans the cases, writes them through Nebius or OpenRouter (`--api`, paid), and checks them.
  Do not re-run seed 3333: the dataset is frozen. Seed 4444 is for the fresh held-out set.
- `topics_human_reviewed.json`: the one-line topic the writer got for each requirement. Written by Claude (AI) and
  reviewed by a human; the review is finished (3 Dec 2026). Do not call them human-written.
- `HF_dataset_create.py`: writes the split to `data/` (step 1), then `--push` uploads those files (step 2).
  It published `v1.0.0`. The published records leave out
  `generator.usage` (API token counts).
- Gold statuses: not_applicable 9,570, met 6,255, gap 3,966, insufficient_information 3,576, not_assessable 3,397.
- Known label noise and the relabel after the audit: DECISION_LOG §11.

## Decided, not done yet (next steps, in order)

**Now (5 Dec): retrain SFT** with `Train/SFT/run_sft.sh` (trains, re-uploads TensorBoard logs); in parallel a cpu-xl job runs `export_base.py` to save our BF16 base to `charlie-halo/gpt-oss-20b-BF16` into the recreated public repo. Then `Eval/README.md`: `merge` (cpu-xl) onto our BF16 base, `generate` (h200, vLLM), download `evaluation/sft-<best checkpoint>/` to `Benchmarking/`, `run_eval.py --score_only`, update EXPERIMENTS.md.

**Dataset C has two strategies** (DECISION_LOG "Dataset C: both strategies, chosen by `--strategy`"). Output goes to `Datasets/Dataset_C/data/<strategy>/`.
- `py Datasets/Dataset_C/build.py --strategy plain`: the user's idea, plain student prompt, DeepSeek's raw reasoning as thinking. Reads `dsC-train-*` and `deepseek-V41-Flash-1017-eval`. **Built 4 Dec:** 290 of 812 train cases kept, 97 of 102 test; gate missed (kept 36%, Art. 6(3) 9/50, real gaps called met 13.3%).
- `py Datasets/Dataset_C/build.py --strategy clear`: the teammate's idea, steps below.
- **4 Dec, final:** Dataset C = `clear`, up to 3 wrong statuses and no real gap called met, after three retries: 580 train / 93 eval / 95 test (Dataset B's split names; HF config `sft` = train + validation for Halo); gate kept 71.4% pass, 6(3) 46/50 pass, gaps called met in training rows 0. Plain (408) is built but not used. Next: upload to `charlie-halo/halo-eu-ai-act-gap-dataset-sft` (`HF_dataset_create.py --strategy clear --push`) and train.
- (done) After the paid runs: plain built (408 train, 97 test; gate fails). Clear: `dsC-c63-retry-1` saved 1 of 367; re-run it (resumes) before `build.py --strategy clear` (a rebuild first breaks the resume). Clear before retry: 445 kept, 6(3) 47/50.
- (done) Earlier: all paid runs first. Plain: finish `dsC-train-2`, then `dsC-train-3` (no `--max_tokens`, 16000 default). Clear: steps 4 and the retry below. About $34 in all. Then the free builds.
- Upload either with `HF_dataset_create.py --strategy <plain|clear>` (dry run; `--push` only with the user's go-ahead).

**Strategy `clear`, the teammate's plan:**
The teacher gets the student prompt plus the `clear63` lines (`clear` + the Article 6(3) rule) and writes a short analysis, `===REPORT===`, then the JSON.
The row trains on the analysis as thinking, with the student's own prompt. Common part of the paid commands: `py Examiner/run_eval.py --base_url https://api.tokenfactory.nebius.com/v1 --model deepseek-ai/DeepSeek-V4.1-Flash-1017 --api_key_env NEBIUS_API_KEY --teacher_prompt clear63 --max_tokens 32000`.
1. **Done 4 Dec.** Paid, user, pilot (about $1.40): `... --name dsC-c63-train --cases Datasets/Dataset_B/data/train.jsonl --limit 100`.
2. **Skipped** (gate already passed; one retry after step 4 covers these cases). Free: `build.py --strategy clear`. It writes `data/clear/retry_cases.jsonl`. Paid: `... --name dsC-c63-retry-1 --cases Datasets/Dataset_C/data/clear/retry_cases.jsonl`. Free: `build.py --strategy clear` again; it prints the gate.
3. **Passed on the pilot: kept 63%, Art. 6(3) 7/7, real gaps met 3.5%.** Gate (teammate, fixed before the run): at least 60% kept, at least half of the Art. 6(3) cases kept, at most 5% of real gaps called met.
   Miss: fix one clear cause at most, then use the best prompt we have.
4. Paid, user (about $14 with retries): `dsC-c63-train` again without `--limit` (resumes), `build.py --strategy clear`, then `--name dsC-c63-retry-1` on the new `data/clear/retry_cases.jsonl`, then `build.py --strategy clear` again. Eval split: `--name dsC-c63-eval --cases Datasets/Dataset_B/data/eval.jsonl`.
5. Free: `build.py --strategy clear`, `length_check.py Benchmarking/dsC-c63-train Benchmarking/dsC-c63-eval` (rows must stay under `max_length` 32768; 12288 would do for clear alone).
6. With the user's go-ahead: `Datasets/Dataset_C/HF_dataset_create.py --strategy clear --push`, then put the repo id into the SFT YAML.

- **AIReg-Bench** (public benchmark, done 5 Dec): base gpt-oss-20b kappa 0.711 (9th of 11); ours parses 3/120 (loops / lost answer format). A 12-item dry run at temperature 0.3/1.0 with and without repetition penalty parsed 0 in every setting (temperature 1.0 stops loops but gives empty or garbled answers): forgetting, not sampling. SFT v3 prepared 5 Dec: `clear` + 600/50 general rows of the base model's own answers at mixed effort, taken from `andyrdt/gpt-oss-20b-rollouts` (`Datasets/Dataset_G/general.py`, built and mixed locally, dry run: train 1,180, eval 143, test 95), router-only modules_to_save, lr 5e-5 (own YAML `Train/SFT/gptoss-20b-lora-h200-v3.yaml`); dataset published, smoke passed, full run job `6b141499` done 5 Dec (best checkpoint-150, eval_loss 0.6015, early stop at 180), merged; eval split 0.860 vs v2 0.871 (valid 100/102), so v3 does not replace v2 by the pre-set rule; v2 stays. v3 AIReg-Bench (report only): 117/120 parsed, 0 loops, kappa 0.626 (v2 3/120, base 0.711 OpenRouter, 0.744 on our own vLLM serving; AIReg uses the pre-Omnibus 2024 text, differing from ours in substance only on Art 10, and scores a holistic 1-5 per article, not our gap report; v3 is worse on all 5 articles, so the drop is not the law version, DECISION_LOG 5 Dec) v3 AIReg drop diagnosed (5 Dec): v3 carries our task's thinking template (Article 6 classification first, strict 'not stated = gap') into AIReg's prompt; low effort was 79% task rows; general rows had no legal content. Fix ideas for a v4 in DECISION_LOG, not run. (commands in Train/SFT/README.md "SFT v3"). The earlier `plain` v3 plan is dropped. LoRA scaling tried 5 Dec (`eval_job.py --scale`): eval split S=0.75 0.797, S=0.5 0.510, S=0.25 0.0 vs 0.871 unscaled; none within 0.02, so S=1 kept by the pre-set rule; a known limitation. Details: DECISION_LOG.md, Benchmarking/AIReg-Bench/.
- For the judges: seed option done 6 Dec (`run_eval.py --seed`, `eval_job.py --seed 0 1 2`); next, with the user's go, 3-seed test runs on v5 Charlie and the base (paid). Still to do: the fresh set. Mix v7 (maths at high effort only) built locally 6 Dec, not published or trained; it now also takes the hard-extra rows (`hard_extra.py`: 10 very hard high-effort questions each for econometrics, EE, PR, college maths, chemistry, physics, plus 10 multipart each for EE, security studies, virology; high effort, max_tokens 30000 so rows stay under 32768), generated 6 Dec: 71 rows; mix v7 rebuilt, train 2216, published 6 Dec; v7 Alpha trained (best checkpoint-280) and benchmarked: test 0.881, eval 0.872, MMLU-val 0.835, MMLU test 0.795, AIReg 0.820 on 111/120; better than v6 Bravo, not better than v5 Charlie. **FINAL (user, 6 Dec): v5 Charlie (v5c checkpoint-300) is the submission model; training is over** (DECISION_LOG).

**Planned before:**

1. Fill the blind audit sheet. Generate the fresh set (pilot 4
   first) and run `dedup.py` on it. Run MMLU on the base model.
2. Teacher traces (Dataset C) on the train split, then SFT on HF Jobs.

## Team and rules

- The team lead (@Abhinav330) does the work from 3 Dec; the teammate reviews that nothing is missed.
- Work on branch `work` in `Abhinav330/halo-private`; push only to `origin`. The final code goes to the public fork
  (`git push public work`) only when the lead says so.
- Datasets go to **public** HF dataset repos under the `charlie-halo` organization, with a `v<semver>` tag. Models go to HF. Code goes
  only to GitHub.
- API keys live only in the repo-root `.env` (git-ignored). Never commit or print them.
- Never add fields to `competition/submission.yaml`.
- Add every decision, and the options we dropped, to `DECISION_LOG.md`, and update this file when a step changes.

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
- 6 Dec: writeup Space published: https://huggingface.co/spaces/charlie-halo/charlie-eu-ai-act-gap-auditor (commit 9f5461d8, verified live); submission.yaml writeup filled. Open: X post, SUBMISSION.md body, trajectories, final_review true, commit + push to origin and the public fork (branch work, not on public yet).
- 6 Dec: live model demo Space dropped (not required); partner.url stays empty.
- 6 Dec: SUBMISSION.md fully written and matched to submission.yaml (branch work). Open: X post, trajectories, final_review true, commit + push.
- 6 Dec: all changes committed (24dbcbc1) and pushed to origin work; origin main fast-forwarded to work. Not on the public fork yet. Open: X post, trajectories, final_review true, push to public.
- 6 Dec: Space links fixed (external links open in a new tab; HF/GitHub refuse iframes) and hero renamed v5 Charlie; Space commit d12353e1, verified live. Git commit pending.
- 7 Dec: all 13 SFT model cards, the BF16 card and the 9 dataset cards rewritten with scores, usage and links; uploaded and verified on the Hub. Git commit of Space fix + logs still pending.
- 10 Dec: writeup Space redesigned (light by default, dark toggle, 3 interactions). `check_numbers.py` guards the numbers, and 19 viewports were checked. Committed and pushed to origin work. Open: upload to the HF Space, sync to `submission`, a human check of the MANUAL number rows.

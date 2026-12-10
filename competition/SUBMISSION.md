# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): not applicable, post-training track
- Reference row (optimization tracks): not applicable, post-training track
- Best-use tracks: nebius, openrouter
- Team lead: @Abhinav330
- Branch of the public fork that holds the final code: submission
- Writeup: https://huggingface.co/spaces/charlie-halo/charlie-eu-ai-act-gap-auditor
- Hugging Face organization ([charlie-halo](https://huggingface.co/charlie-halo)): until 10 Dec every repo was on the team lead's personal account, roger33303. To give our teammate access and keep the project in one place, we created the charlie-halo organization on 10 Dec and moved all 25 Halo repos there (14 models, 10 datasets, the writeup Space) with their names unchanged. Old roger33303 links redirect to the new ones; run records written before the move still name roger33303.

## What changed and why

We post-trained gpt-oss-20b into Charlie, an EU AI Act gap auditor. Given the documentation of an AI system, it reasons
through Regulation (EU) 2024/1689 in its analysis channel, weighs whether the system is high-risk under Article 6, then
returns a strict JSON gap report that rules on every requirement. The method follows the SFT stage of Deliberative
Alignment: the model learns to reason over the law itself before it answers. It is LoRA SFT on stock Halo 1.3.0 (no Halo
changes; everything is under `competition/`) on 2x H200, with eval-loss early stopping, on the 2,044 rows of mix v5:
gap reports distilled from DeepSeek-V4.1-Flash and filtered against gold labels, legal reasoning rows answered by
gpt-oss-20b itself and kept only when correct, and 900 of the base model's own general answers so it keeps its other
skills. Nine SFT runs (v2 to v7 Alpha) each fixed the failure the last one exposed; v5 Charlie (checkpoint-300) won on the
selection splits.

- Checkpoint: [charlie-halo/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v5c](https://huggingface.co/charlie-halo/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v5c) (merged model in `merged/checkpoint-300`)
- Recipe: `competition/Train/SFT/gptoss-20b-lora-h200-v5c.yaml`
- Training data: [charlie-halo/halo-eu-ai-act-gap-dataset-sft-mix-v5](https://huggingface.co/datasets/charlie-halo/halo-eu-ai-act-gap-dataset-sft-mix-v5), built by `competition/Datasets/Dataset_G/v5.py`
- Data generated with: Nebius Token Factory (deepseek-ai/DeepSeek-V4.1-Flash-1017 for the gap reports,
  deepseek-ai/DeepSeek-V4-Pro-0813 for every case description) and OpenRouter (openai/gpt-oss-20b)

## Result

EU AI Act gap-assessment task score (Examiner section 1: valid JSON, per-requirement status, report rules; deterministic,
no LLM judge), from 0 to 1: **0.411 for the base model, 0.887 for Charlie**, the mean of 3 repeats per side.

Conditions: test split of [charlie-halo/halo-eu-ai-act-gap-cases](https://huggingface.co/datasets/charlie-halo/halo-eu-ai-act-gap-cases)
(102 cases, never trained on; see Limits for how its scores were seen during model selection). Base is charlie-halo/gpt-oss-20b-BF16 (our BF16 export of openai/gpt-oss-20b),
against v5 Charlie (checkpoint-300, merged). Each is served by vLLM 0.32.0 on 1x H200 with the same settings:
temperature 0.3, reasoning_effort low, max_tokens 16000, `--recount_summary`, request seeds 0, 1 and 2 (HF jobs
6b1589c4 and 6b1589cb, one per side, same image and data). Per seed, base 0.389 / 0.429 / 0.415 and Charlie
0.891 / 0.894 / 0.876. The SFT trainer seed is 42.

`--recount_summary` is a fixed serving step, the same for both sides: it sets each report's `summary` to the status
counts of its own findings (`recount_summary()` in `competition/Examiner/run_eval.py`), keeps the raw reply as
`raw_output`, and the Examiner checks everything else unchanged. Without it, most reports of both models miscount their
own summary and fail validation, so the raw scores are close: base 0.141, Charlie 0.152. Every one of Charlie's
invalid raw reports on seed 0 (85 of 85) fails only that summary check, by a median of 2 counts; its statuses are
right. Scoring each requirement's status against gold on the raw replies, with no validity check and no recount
(`competition/Benchmarking/status_accuracy.py`, 3 seeds), gives base 0.622 and Charlie 0.914.

### Why we use `--recount_summary`

Support told us the flag is judged case by case, so here is our reasoning, from first principles.

**What it changes, measured** on all 612 test replies (6 runs, `competition/Benchmarking/recount_check.py`, no calls):
it changed no key other than `summary` in any reply and lowered no score. Every report it made valid had failed only
the summary check: 153 for the base, 253 for Charlie. It rescues nothing else: 78 base reports and 1 Charlie report that
fail for real reasons stay invalid. Charlie's raw failures were almost all this one: 253 of its 254 invalid reports,
off by a median of 2 counts (the base: 3).

1. **Construct validity.** The task is judging the status of each EU AI Act requirement. The report's `summary` is only
   a tally of those judgements. Counting is arithmetic, and language models do it unreliably: they read tokens, not
   numbers. Without the step, one miscount voids a report whose judgements are all right, so the score mostly measures
   counting instead of auditing.
2. **Separation of concerns.** Deterministic aggregation belongs in code, as in any production system built around a
   model. What we score is the system (model plus one fixed code step), and we call it that.
3. **No leakage.** The step reads only the model's own findings, never the gold labels or another model. It changes
   no judgement, and the raw reply is kept as `raw_output`.
4. **Controlled comparison.** Both arms get the identical step. It lifts the base more in relative terms: task score
   0.141 to 0.411 for the base, 0.152 to 0.887 for Charlie.
5. **Sensitivity analysis.** Every result is also reported without the step. Per-requirement status accuracy on raw
   replies (0.622 to 0.914) ignores the summary entirely and shows the same improvement, so the gain doesn't come from
   the recount.
6. **Reproducible.** Raw replies are published next to the recounted ones, and `run_eval.py --recount_from` re-applies
   the step to any saved run with no calls.
7. **Timing, stated plainly.** We adopted the step on 5 Dec, after the first SFT model (v2) was scored on the test split
   without it: 71 of its 93 invalid reports failed the summary check. It has been fixed ever since, before Charlie
   was trained, and was used for every eval sweep and every reported run (DECISION_LOG.md, 5 Dec).

The cost is reported too: Charlie's raw valid rate (0.170) is below the base's (0.245), because fine-tuning made its own
counting worse.

| Point | Base | Charlie |
|---|---|---|
| Task score, test split (102 cases) | 0.411 | 0.887 |
| Valid report rate, test split, with `--recount_summary` | 0.745 | 0.997 |
| Task score, test split, raw replies without `--recount_summary` | 0.141 | 0.152 |
| Valid report rate, test split, raw replies without `--recount_summary` | 0.245 | 0.170 |
| Per-requirement status accuracy, test split, raw replies, no validity check and no recount | 0.622 | 0.914 |
| MMLU validation accuracy (Halo exam_qa) | 0.896 | 0.847 |
| MMLU test accuracy (Halo exam_qa, 14,042 questions) | 0.840 | 0.794 |
| AIReg-Bench kappa against human ratings (lenient parse, 120 items) | 0.744 | 0.761 |

## How to reproduce

Serve `merged/checkpoint-300` of the checkpoint repo with the stock vLLM 0.32.0 image
(`vllm/vllm-openai:v0.32.0`, digest `sha256:befccf0e7e4089aa23926bb6f887a85c0d46c2a99e6de5c5ffdf5cb7957c5b34`) on 1x H200,
with exactly this launch line (no parser or chat-template flags; it is the one `competition/Eval/eval_job.py` runs):

```bash
vllm serve <local copy of merged/checkpoint-300> --served-model-name charlie --port 8000 --max-model-len 32768
```

Then run (the eval reads its cases from `competition/Datasets/Dataset_B/data/test.jsonl` in this checkout):

```bash
(python3 -c 'import jsonschema' 2>/dev/null || python3 -m pip install jsonschema==4.26.0) && python3 competition/Examiner/run_eval.py --name charlie-test-s0 --base_url http://localhost:8000/v1 --model charlie --temperature 0.3 --reasoning_effort low --recount_summary --seed 0
```

For the baseline, serve charlie-halo/gpt-oss-20b-BF16 the same way and run the same command with its served name. Use seeds
0, 1 and 2 for the 3 repeats. It needs 1 GPU; we measured on an H200, where it takes about 4 minutes. This is `finetune.eval_command`.

To retrain (2x H200 on HF Jobs, stock Halo image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, recipe
`competition/Train/SFT/gptoss-20b-lora-h200-v5c.yaml`, trainer seed 42). The last argument of `run_sft.sh` is the Hub repo
the checkpoints go to: put your own there. Our one modification is `competition/Train/SFT/train_sft.py`, a wrapper that
runs Halo's stock `scripts/training/sft.py` and adds eval-loss early stopping (patience 3 evals) without editing Halo.
Checkpoints are saved and evaluated every 20 steps; we merged them with `competition/Eval/eval_job.py merge` and picked
checkpoint-300 by task score on the eval split (lowest eval loss was checkpoint-240).

Inside the Halo image, from a clean checkout of this repo, the training itself is `run.command` in `submission.yaml`
(Hub pushes and logging off, so it needs no token; 2x H200, about 22 minutes, of which 1,245 s are training; early
stopping ends it at step 300, and `outputs/gpt-oss-20b-lora/checkpoint-300` is the adapter we submit):

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --nproc_per_node 2 competition/Train/SFT/train_sft.py competition/Train/SFT/gptoss-20b-lora-h200-v5c.yaml --push_to_hub=false --report_to=none
```

The HF Jobs command we actually ran (`finetune.command`) wraps the same line and pushes every checkpoint to the Hub:

```bash
hf jobs run --detach --name gptoss20b-sft-v5c --flavor h200x2 --timeout 4h --secrets HF_TOKEN -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e SFT_CONFIG=gptoss-20b-lora-h200-v5c.yaml -v ./competition/Train/SFT:/configs:ro public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- bash /configs/run_sft.sh charlie-halo/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v5c
```

Fresh items of the same kind come from our generator, `competition/Datasets/Dataset_B/make_cases.py`. Everything but the
description text is fixed by the seed (ours was 3333), so pick another seed; it calls deepseek-ai/DeepSeek-V4-Pro-0813 on
Nebius Token Factory (`NEBIUS_API_KEY` in `.env`; `--api openrouter` also works), one call per case at about 8k tokens:

```bash
python3 -m pip install rich==15.0.0 && python3 competition/Datasets/Dataset_B/make_cases.py --seed 4444 --systems 100 --out fresh.jsonl
python3 competition/Examiner/run_eval.py --cases fresh.jsonl --name charlie-fresh-s0 --base_url http://localhost:8000/v1 --model charlie --temperature 0.3 --reasoning_effort low --recount_summary --seed 0
```

Every decision, dropped option and job id is in `competition/DECISION_LOG.md`; every run is in
`competition/Benchmarking/EXPERIMENTS.md`.

## What it builds on

- [openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) (Apache-2.0), the base model.
- [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (MIT, rev `08c8657f02291e11b6f6b63e0e16014f8e748518`), the teacher.
- [deepseek-ai/DeepSeek-V4-Pro-0813](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813) (MIT) on Nebius Token Factory, the writer of every Dataset B case description (all 1,016 cases, so the eval and test splits too).
- Claude (Anthropic) wrote the plain-words requirement topics in `competition/Datasets/Dataset_B/topics_human_reviewed.json` from the requirement text; a human reviewed them line by line.
- [andyrdt/gpt-oss-20b-rollouts](https://huggingface.co/datasets/andyrdt/gpt-oss-20b-rollouts) (MIT, rev `b99dc32`), base-model answers used as general rows (prompts from ultrachat, oasst1, gsm8k, mbpp, NuminaMath-CoT, WildChat-1M under their own licenses).
- [nguha/legalbench](https://huggingface.co/datasets/nguha/legalbench) (CC BY 4.0 and MIT tasks only, rev `daec8237410aa23e3faf4bc41ad8b3a7e1696826`), legal prompts.
- [LEXam-Benchmark/LEXam](https://huggingface.co/datasets/LEXam-Benchmark/LEXam) (CC BY 4.0, rev `31e57ae395f92ed7284a4c28d278c55da892b898`), legal prompts.
- [safelegalaidata/eu-ai-act-structured](https://huggingface.co/datasets/safelegalaidata/eu-ai-act-structured) (CC BY 4.0, rev `496758fdecd8b30c37f397027cc801f85136548c`), AI Act questions.
- Regulation (EU) 2024/1689 text via the [AI Act Explorer](https://artificialintelligenceact.eu/ai-act-explorer/), reused under Commission Decision 2011/833/EU.
- Guan et al. 2024, [Deliberative Alignment](https://arxiv.org/abs/2412.16339), the SFT-stage idea.

## Limits

Cases and gold labels are synthetic and the labels are not legal advice. The teacher model and its prompt were chosen with
scores on our own test split, so the teacher's test score is somewhat optimistic. The student never trains on that split,
but the test split was scored for six finalists (v2, v4, v5 Charlie, v6 Alpha, v6 Bravo, v7 Alpha) and we switched the
submission from v2 to Charlie after seeing Charlie's test score, so 0.887 is somewhat optimistic too. The score depends on
the `--recount_summary` serving step: on raw replies Charlie scores 0.152 against the base's 0.141. General knowledge drops: MMLU test 0.840 to 0.794, worst on maths and formal logic (high-school mathematics 0.99 to
0.69). False assurance (a real gap called met) is 0.120 on the test split (base 0.354). MMLU and AIReg-Bench numbers are
single runs. Checkpoint-300 was picked by eval-split task score, not by lowest eval loss (checkpoint-240). Within each run,
checkpoints were chosen on the eval split and MMLU validation; AIReg-Bench was report only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Abhinav330, 2026-12-02
- Rules read and accepted by: @KrishnamRaja-Hub, 2026-12-02

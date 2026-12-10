# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss (model openai/gpt-oss-20b); best-use tracks: nebius, openrouter
- Team lead: @Abhinav330; teammate: @KrishnamRaja-Hub
- Branch of the public fork that holds the final code: submission
- Writeup: https://huggingface.co/spaces/charlie-halo/charlie-eu-ai-act-gap-auditor (models and datasets in the
  [charlie-halo](https://huggingface.co/charlie-halo) organization; old roger33303 links redirect)

## What changed and why

We post-trained gpt-oss-20b into Charlie, an EU AI Act gap auditor: given an AI system's documentation, it reasons
through Regulation (EU) 2024/1689 and returns a strict JSON gap report that rules on every requirement. The method is the
SFT stage of Deliberative Alignment: LoRA SFT on stock Halo 1.3.0 (no Halo changes) on 2x H200 with eval-loss early
stopping, on [mix v5](https://huggingface.co/datasets/charlie-halo/halo-eu-ai-act-gap-dataset-sft-mix-v5): teacher
reports filtered against gold labels, checked legal rows, and the base model's own general answers to keep its skills.
Submitted: [checkpoint-300](https://huggingface.co/charlie-halo/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v5c), chosen on
the eval split and MMLU validation (why not the lowest-loss checkpoint-240: manifest `notes`).

## Result

Task score (Examiner section 1, deterministic, 0 to 1): **0.411 for the base model, 0.887 for Charlie**, mean of 3 seeds,
on the 102-case test split of [halo-eu-ai-act-gap-cases](https://huggingface.co/datasets/charlie-halo/halo-eu-ai-act-gap-cases)
(never trained on); vLLM 0.32.0, 1x H200, temperature 0.3, reasoning_effort low, `--recount_summary`. The recount is one
fixed step for both models: it sets each summary to the counts of the report's own findings and changes nothing else
(`Benchmarking/recount_check.py`; full rationale in `notes`). Status accuracy on raw replies ignores the summary and
shows the same gain. No off-the-shelf model we ran on this split beats Charlie; the closest is Qwen4-Max through OpenRouter
at 0.839 (all rows: `Benchmarking/EXPERIMENTS.md`).

| Point | Base | Charlie |
|---|---|---|
| Task score, with `--recount_summary` | 0.411 | 0.887 |
| Valid report rate, with `--recount_summary` | 0.745 | 0.997 |
| Task score, raw replies | 0.141 | 0.152 |
| Per-requirement status accuracy, raw replies, no validity check | 0.622 | 0.914 |
| Task score, 100 fresh cases, with `--recount_summary` | 0.449 | 0.863 |
| Per-requirement status accuracy, 100 fresh cases, raw replies | 0.630 | 0.902 |
| MMLU test accuracy (Halo exam_qa) | 0.840 | 0.794 |
| AIReg-Bench kappa vs human ratings | 0.744 | 0.761 |

## How to reproduce

Eval: serve `merged/checkpoint-300` (base: charlie-halo/gpt-oss-20b-BF16) with `vllm/vllm-openai:v0.32.0` as
`vllm serve <path> --served-model-name charlie --port 8000 --max-model-len 32768`, then run for seeds 0, 1, 2:

```bash
(python3 -c 'import jsonschema' 2>/dev/null || python3 -m pip install jsonschema==4.26.0) && python3 competition/Examiner/run_eval.py --name charlie-test-s0 --base_url http://localhost:8000/v1 --model charlie --temperature 0.3 --reasoning_effort low --recount_summary --seed 0
```

Training (`run.command`, stock Halo image, clean checkout, 2x H200, about 22 minutes, no token, writes only to
`/tmp/charlie-sft`):

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --nproc_per_node 2 competition/Train/SFT/train_sft.py competition/Train/SFT/gptoss-20b-lora-h200-v5c.yaml --push_to_hub=false --report_to=none --output_dir=/tmp/charlie-sft
```

For fresh items, run `Datasets/Dataset_B/make_cases.py` with a seed other than 3333 and pass `--cases` to `run_eval.py`.
Decisions: `competition/DECISION_LOG.md`.

## What it builds on

gpt-oss-20b, DeepSeek-V4.1-Flash-1017 (teacher), DeepSeek-V4-Pro-0813 (case writer), andyrdt/gpt-oss-20b-rollouts,
LegalBench, LEXam, safelegalaidata/eu-ai-act-structured, the AI Act text, Deliberative Alignment (Guan et al. 2024).
Licences in `builds_on`.

## Limits

Cases and gold labels are synthetic, not legal advice. Test scores were seen during development (teacher prompt,
finalists, the final switch), so 0.887 is somewhat optimistic; 100 fresh cases generated after every choice give 0.863.
Raw replies barely move the task score (0.141 to 0.152). MMLU drops (0.840 to 0.794); MMLU and AIReg-Bench are single runs.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Abhinav330, 2026-12-02
- Rules read and accepted by: @KrishnamRaja-Hub, 2026-12-02

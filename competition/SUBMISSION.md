# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss (model openai/gpt-oss-20b); best-use tracks: nebius, openrouter
- Team lead: @Abhinav330; teammate: @KrishnamRaja-Hub
- Branch of the public fork that holds the final code: submission
- Writeup: https://huggingface.co/spaces/charlie-halo/charlie-eu-ai-act-gap-auditor
- All models, datasets and the writeup are in the [charlie-halo](https://huggingface.co/charlie-halo) Hugging Face
  organization. Until 10 Dec they were on the team lead's account, roger33303; we moved them so both teammates can work
  on them. Old links redirect, and run records written before the move still name roger33303.

## What changed and why

We post-trained gpt-oss-20b into Charlie, an EU AI Act gap auditor. Given an AI system's documentation, it reasons
through Regulation (EU) 2024/1689, decides whether the system is high-risk, and returns a strict JSON gap report that
rules on every requirement. The method is the SFT stage of Deliberative Alignment. It's LoRA SFT on stock Halo 1.3.0 (no
Halo changes; everything is under `competition/`) on 2x H200, with eval-loss early stopping, on mix v5. That mix has gap
reports distilled from DeepSeek-V4.1-Flash and filtered against gold labels, legal rows answered by gpt-oss-20b and kept
only when correct, and the base model's own general answers to keep its other skills.

- Checkpoint: [charlie-halo/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v5c](https://huggingface.co/charlie-halo/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v5c), checkpoint-300 (merged model in `merged/checkpoint-300`). Training stops at step 300; its lowest eval loss is at
  checkpoint-240, and the trainer reloads that one at the end, but we chose checkpoint-300 on the eval-split task score
  and MMLU validation, which measure the task better than next-token loss (manifest `notes`).
- Recipe `competition/Train/SFT/gptoss-20b-lora-h200-v5c.yaml`. Data: [charlie-halo/halo-eu-ai-act-gap-dataset-sft-mix-v5](https://huggingface.co/datasets/charlie-halo/halo-eu-ai-act-gap-dataset-sft-mix-v5), built by `competition/Datasets/Dataset_G/v5.py`

## Result

Task score (Examiner section 1: valid JSON, per-requirement status, report rules; deterministic, no LLM judge), from 0
to 1: **0.411 for the base model, 0.887 for Charlie**, the mean of 3 repeats each. Conditions: test split of
[charlie-halo/halo-eu-ai-act-gap-cases](https://huggingface.co/datasets/charlie-halo/halo-eu-ai-act-gap-cases) (102 cases,
never trained on). Both models run on vLLM 0.32.0 on 1x H200 at temperature 0.3, reasoning_effort low, `--recount_summary`, request seeds 0 to 2.

`--recount_summary` is one fixed code step, the same for both models. It sets each report's summary to the counts of
its own findings, and the Examiner checks everything else unchanged. On all 612 test replies it changed nothing but the
summary and lowered no score (`competition/Benchmarking/recount_check.py`). Status accuracy on raw replies, which
ignores the summary, shows the same gain. The full reasoning and timing are in `notes` in `submission.yaml`.

| Point | Base | Charlie |
|---|---|---|
| Task score, with `--recount_summary` | 0.411 | 0.887 |
| Valid report rate, with `--recount_summary` | 0.745 | 0.997 |
| Task score, raw replies | 0.141 | 0.152 |
| Valid report rate, raw replies | 0.245 | 0.170 |
| Per-requirement status accuracy, raw replies, no validity check | 0.622 | 0.914 |
| Task score, 100 fresh cases, with `--recount_summary` | 0.449 | 0.863 |
| Per-requirement status accuracy, 100 fresh cases, raw replies | 0.630 | 0.902 |
| MMLU test accuracy (Halo exam_qa) | 0.840 | 0.794 |
| AIReg-Bench kappa vs human ratings (lenient parse) | 0.744 | 0.761 |

## How to reproduce

Eval (`finetune.eval_command`, 1 GPU, about 4 minutes on H200; cases from `competition/Datasets/Dataset_B/data/test.jsonl`):
serve `merged/checkpoint-300` with `vllm/vllm-openai:v0.32.0` as
`vllm serve <path> --served-model-name charlie --port 8000 --max-model-len 32768`, then run the command below with
seeds 0, 1 and 2. For the base, serve charlie-halo/gpt-oss-20b-BF16 the same way.

```bash
(python3 -c 'import jsonschema' 2>/dev/null || python3 -m pip install jsonschema==4.26.0) && python3 competition/Examiner/run_eval.py --name charlie-test-s0 --base_url http://localhost:8000/v1 --model charlie --temperature 0.3 --reasoning_effort low --recount_summary --seed 0
```

Training (`run.command`, inside the stock Halo image from a clean checkout, 2x H200, about 22 minutes). It needs no
token and writes only to `/tmp/charlie-sft`; early stopping ends it at step 300. `train_sft.py` wraps Halo's stock
`scripts/training/sft.py` and adds eval-loss early stopping, without editing Halo.

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --nproc_per_node 2 competition/Train/SFT/train_sft.py competition/Train/SFT/gptoss-20b-lora-h200-v5c.yaml --push_to_hub=false --report_to=none --output_dir=/tmp/charlie-sft
```

The HF Jobs command we actually ran is `finetune.command`. For fresh items of the same kind, run
`competition/Datasets/Dataset_B/make_cases.py` with a seed other than ours (3333), then pass `--cases` to `run_eval.py`.
Every decision is in `competition/DECISION_LOG.md`, and every run is in `competition/Benchmarking/EXPERIMENTS.md`.

## What it builds on

gpt-oss-20b (base), DeepSeek-V4.1-Flash-1017 (teacher), DeepSeek-V4-Pro-0813 (case writer), andyrdt/gpt-oss-20b-rollouts,
LegalBench, LEXam, safelegalaidata/eu-ai-act-structured, the AI Act text, and Deliberative Alignment (Guan et al. 2024).
Licences and revisions are in `builds_on` in `submission.yaml`.

## Limits

Cases and gold labels are synthetic and not legal advice. The test split was never trained on. Its scores were still
seen during development: the teacher's prompt was compared on it, six finalists were scored on it, and we switched the
submission to Charlie after seeing its test score. So 0.887 is somewhat optimistic. To measure that, on 10 Dec, after every choice was made, we generated 100 fresh cases
(`make_cases.py`, seed 7777, `Datasets/Dataset_B/data/fresh.jsonl`) and scored both models on them the same way:
0.449 for the base and 0.863 for Charlie (`Benchmarking/fresh_report.py`). Without `--recount_summary` the task
score barely moves (0.141 to 0.152). General knowledge drops (MMLU test 0.840 to 0.794, worst on maths). MMLU and AIReg-Bench are single runs.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Abhinav330, 2026-12-02
- Rules read and accepted by: @KrishnamRaja-Hub, 2026-12-02

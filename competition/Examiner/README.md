# Examiner

Scores a model's EU AI Act gap reports. One command runs it: `run_eval.py`. Design and reasons: DECISION_LOG §12.

| Section | What it checks | Script | Cost |
|---|---|---|---|
| 1. Code | valid JSON report; status per requirement (cost-weighted); evidence is a real, specific quote | `examiner.py` | free |
| 2. LLM judge | for findings with the right status: do evidence, rationale and remediation mean what the requirement (policy) says? `pass` / `fail` only | `judge.py` | paid (Nebius, DeepSeek-V4.1-Flash-1017) |

Checks on the evaluation itself:

- `dedup.py`: no exact or near-duplicate description between train and eval/test (or the fresh set). Free.
- Fresh held-out set: new systems (seed 4444) written by a different model; see below. Paid.
- General regression: MMLU with Halo's `eval_env.py`, base vs trained. Free on our own vLLM.
- `audit.py`: label-noise ceiling, a human labels 10 test cases blind. Free, takes hand work.

All the scripts have a free `--self-test` (or `self-test`) mode.

## Commands

Run from `competition/`, with `uv run python ...`. Keys are read from the repo-root `.env`.

```bash
# section 1 + 2 for a model (generation and judge are paid); results in Benchmarking/<name>/
python Examiner/run_eval.py --name gpt-oss-20b --base_url https://openrouter.ai/api/v1 \
    --model openai/gpt-oss-20b --api_key_env OPENROUTER_API_KEY --judge --control
python Examiner/run_eval.py --name trained --base_url http://localhost:8000/v1 --model <served-name> --judge
python Examiner/run_eval.py --name gpt-oss-20b --score_only        # rescore saved outputs, no calls

# a teacher prompt from Dataset_C/prompt_test.py: only the JSON part is scored, the analysis is saved next to it
python Examiner/run_eval.py --name <folder> ... --teacher_prompt detailed

# pilot first: --limit 5 on any of these
python Examiner/judge.py --run Benchmarking/gpt-oss-20b --dry-run   # print one judge prompt, no calls

# near-duplicates (free)
python Examiner/dedup.py
python Examiner/dedup.py --against Datasets/Dataset_B_fresh/cases.jsonl

# fresh held-out set (paid): new seed, new systems, writer from another model family than DeepSeek
python Datasets/Dataset_B/make_cases.py --api openrouter --model google/gemini-3.1-pro-preview \
    --seed 4444 --systems 4 --out Datasets/Dataset_B_fresh/pilot.jsonl          # pilot, read the texts
python Datasets/Dataset_B/make_cases.py --api openrouter --model google/gemini-3.1-pro-preview \
    --seed 4444 --systems 128 --out Datasets/Dataset_B_fresh/cases.jsonl
python Examiner/run_eval.py --name gpt-oss-20b-fresh --cases Datasets/Dataset_B_fresh/cases.jsonl ...

# general regression (from the repo root, against the same vLLM server, base and trained)
python scripts/environments/inference/eval_env.py --env_type exam_qa \
    --dataset cais/mmlu --config all --split test --prompt_field question --answer_field answer \
    --context_fields choices --group_by subject --num_examples 0 \
    --base_url http://localhost:8000/v1 --model <served-name> --output_path competition/Benchmarking/<name>/mmlu.json

# label-noise ceiling
python Examiner/audit.py sheet --n 10    # then fill human_status in Examiner/audit/sheet.csv, reading the .txt files
python Examiner/audit.py score
```

Report section 1 `score` (with its 95% CI), `false_assurance`, `by_kind`, section 2 `right_for_right_reason`,
the judge's `control_fail_rate`, the human agreement with sections 1 and 2, the MMLU accuracy change, and the human ceiling, for base and trained, on the
same cases.

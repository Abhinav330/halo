# Benchmark the SFT model (2 HF Jobs, then score locally)

`eval_job.py` reads the run's best checkpoint (`best_model_checkpoint` in the last
`trainer_state.json`) from `charlie-halo/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v2` and does two jobs:

1. **merge** (Halo 1.3.0 image, `cpu-xl`, ~$1/h): Halo's streaming merge folds the adapter into
   `charlie-halo/gpt-oss-20b-BF16`, our own BF16 copy of the base the SFT job decodes (`Train/SFT/export_base.py`, its own CPU job below). The merged model goes to the same repo under `merged/<checkpoint>/` (~42 GB).
2. **generate** (stock `vllm/vllm-openai:v0.32.0`, `h200`, ~$5/h): it serves the merged model and runs every test case
   through `Examiner/run_eval.py`'s `generate()`. Prompts and sampling (temperature 1.0, 16000 max tokens,
   reasoning effort low) match every other Benchmarking row. The log prints one progress bar line per finished case.
   `outputs.jsonl`, `meta.json` and `vllm.log` go to the repo under `evaluation/sft-<checkpoint>/`.

Run from the repo root in PowerShell. First load the token as in `Train/SFT/README.md`:

```powershell
$env:HF_TOKEN = ((Select-String -Path .env -Pattern '^HF_TOKEN=').Line -split '=', 2)[1]
```

Export the BF16 base (once ever, CPU; it can run while the SFT job trains; it skips when
`charlie-halo/gpt-oss-20b-BF16` already holds the model). The log should show three shard lines, `verified: ...` and
`uploaded charlie-halo/gpt-oss-20b-BF16`:

```powershell
hf jobs run --detach --name gptoss20b-export-bf16 --flavor cpu-xl --timeout 1h --secrets HF_TOKEN -v ./competition/Train/SFT:/configs:ro public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- python /configs/export_base.py
```

Merge (run once per checkpoint):

```powershell
hf jobs run --detach --name gptoss20b-merge --flavor cpu-xl --timeout 2h --secrets HF_TOKEN -v ./competition/Eval:/comp/Eval:ro public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- python /comp/Eval/eval_job.py merge
```

Generate (after the merge job ends with exit 0). Add `--limit 3` after `generate` for a smoke test:

```powershell
hf jobs run --detach --name gptoss20b-eval --flavor h200 --timeout 2h --secrets HF_TOKEN -v ./competition/Examiner:/comp/Examiner:ro -v ./competition/Datasets:/comp/Datasets:ro -v ./competition/Eval:/comp/Eval:ro vllm/vllm-openai:v0.32.0 -- python3 /comp/Eval/eval_job.py generate
```

Watch either job with `hf jobs logs <job_id>`. Then download the results and score them (from `competition/`; the job log's first line names the
checkpoint, checkpoint-75 below is an example; the run `6b131b7a` without analysis is in the repo without `-v2`):

```powershell
hf download charlie-halo/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v2 --include "evaluation/sft-v2-checkpoint-75/*" --local-dir hf_eval
```

```powershell
Move-Item hf_eval/evaluation/sft-v2-checkpoint-75 Benchmarking/sft-v2-checkpoint-75
```

```powershell
uv run python Examiner/run_eval.py --name sft-v2-checkpoint-75 --score_only
```

Serving step: `--recount_summary` (after `generate`) sets each report's `summary` to the counts of its own findings, the step our scores use for both models (DECISION_LOG 5 Dec). To apply it to outputs already scored, without new calls:

```powershell
uv run python Examiner/run_eval.py --name sft-v2-checkpoint-75-recount --recount_from sft-v2-checkpoint-75
```

## Sampling sweep (pick temperature and reasoning effort on the eval split)

Several `--temperature` / `--reasoning_effort` values run every combination in one job (the model loads once); each
setting is uploaded to `evaluation/<name>-t<T>-<effort>/` as soon as it is done. Sweep on `--cases eval.jsonl` only:
choosing settings by test score would tune on the test split. Then run the chosen setting once on test. 12 settings x
102 cases; high effort writes longer reasoning, so allow 3h:

```powershell
hf jobs run --detach --name gptoss20b-sweep --flavor h200 --timeout 3h --secrets HF_TOKEN -v ./competition/Examiner:/comp/Examiner:ro -v ./competition/Datasets:/comp/Datasets:ro -v ./competition/Eval:/comp/Eval:ro vllm/vllm-openai:v0.32.0 -- python3 /comp/Eval/eval_job.py generate --cases eval.jsonl --temperature 0 0.3 0.6 1 --reasoning_effort low medium high --recount_summary
```

Download all 12 and score each (from `competition/`):

```powershell
hf download charlie-halo/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v2 --include "evaluation/sft-v2-checkpoint-75-eval-t*/*" --local-dir hf_eval
```

```powershell
Get-ChildItem hf_eval/evaluation -Directory -Filter "sft-v2-checkpoint-75-eval-t*" | ForEach-Object { Move-Item $_.FullName "Benchmarking/$($_.Name)"; uvx --python 3.12 --with jsonschema --with pyyaml --with requests python Examiner/run_eval.py --name $_.Name --cases Datasets/Dataset_B/data/eval.jsonl --score_only }
```

The sweep is for our model only. The base model is not swept: it runs once, on test, with the setting chosen here
(the same command scores both).

Then `uvx --python 3.12 --with jsonschema --with pyyaml python Benchmarking/experiments.py` lists every setting in
EXPERIMENTS.md's eval section.

Other options: `--run v3` / `--run v4` for the SFT v3 / v4 runs (repos `...-sft-lora-v3` / `-v4`, runs named `sft-v3-...` / `sft-v4-...`; default `v2`), `--checkpoint checkpoint-N` to pick a checkpoint, `--name`, `--workers` (default 64 requests in
flight), `--max_model_len` (default 32768). Self-check (no GPU, no network): `uv run python Eval/eval_job.py --self-check`.

## LoRA scaling (against forgetting, WiSE-FT style)

`--scale S` keeps only the fraction S of the fine-tune's change. LoRA deltas are multiplied by S (every `lora_alpha`
times S). The tensors the adapter stores whole (`embed_tokens`, `lm_head`, the routers and their balancing biases) are
written as base + S x (trained - base). The attention sinks stay neutralized, as trained. Each scale is its own merged
model, `merged/checkpoint-75-s<S>/` (~42 GB each, in the same repo as `merged/checkpoint-75`), and its runs are named
`sft-v2-checkpoint-75-s<S>-...`. The rule for picking S is in DECISION_LOG (5 Dec): it uses the eval split only, never
test or AIReg-Bench.

Merge three scales, one after another (cpu-xl):

```powershell
hf jobs run --detach --name gptoss20b-merge-scaled --flavor cpu-xl --timeout 6h --secrets HF_TOKEN -v ./competition/Eval:/comp/Eval:ro public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- python /comp/Eval/eval_job.py merge --checkpoint checkpoint-75 --scale 0.25 0.5 0.75
```

The log shows `interpolated N whole tensors at scale S` and an upload line per scale. Then run the eval split at the
served setting, one model after another (h200):

```powershell
hf jobs run --detach --name gptoss20b-eval-scaled --flavor h200 --timeout 3h --secrets HF_TOKEN -v ./competition/Examiner:/comp/Examiner:ro -v ./competition/Datasets:/comp/Datasets:ro -v ./competition/Eval:/comp/Eval:ro vllm/vllm-openai:v0.32.0 -- python3 /comp/Eval/eval_job.py generate --checkpoint checkpoint-75 --scale 0.25 0.5 0.75 --cases eval.jsonl --temperature 0.3 --reasoning_effort low --recount_summary
```

Download and score (from `competition/`):

```powershell
hf download charlie-halo/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v2 --include "evaluation/sft-v2-checkpoint-75-s*-eval/*" --local-dir hf_eval
```

```powershell
Get-ChildItem hf_eval/evaluation -Directory -Filter "sft-v2-checkpoint-75-s*-eval" | ForEach-Object { Move-Item $_.FullName "Benchmarking/$($_.Name)"; uvx --python 3.12 --with jsonschema --with pyyaml --with requests python Examiner/run_eval.py --name $_.Name --cases Datasets/Dataset_B/data/eval.jsonl --score_only }
```

The chosen scale then runs once on test (the generate command without `--cases eval.jsonl`, with one `--scale`) and on
AIReg-Bench (the AIReg-Bench command below plus `--scale S`).

## AIReg-Bench (public benchmark)

120 documentation excerpts scored 1-5 for EU AI Act compliance by three legal experts
([Datasets/AIReg-Bench](../Datasets/AIReg-Bench/README.md)). Each model gets the benchmark's own prompt as one user
message; its "Compliance: [n]" answer is compared with the experts' median (the paper's metrics: quadratic-weighted
kappa, Spearman, bias, MAE, exact match, F1 for scores >= 4). Our model was trained on a different prompt and output
(the JSON gap report), so the score table also shows how many answers could be parsed.

Ours, on the merged checkpoint (h200, about 20 minutes with the model load):

```powershell
hf jobs run --detach --name gptoss20b-aireg --flavor h200 --timeout 1h --secrets HF_TOKEN -v ./competition/Examiner:/comp/Examiner:ro -v ./competition/Datasets:/comp/Datasets:ro -v ./competition/Eval:/comp/Eval:ro vllm/vllm-openai:v0.32.0 -- python3 /comp/Eval/eval_job.py generate --checkpoint checkpoint-75 --cases aireg --temperature 0.3 --reasoning_effort low
```

The base gpt-oss-20b, same sampling, through OpenRouter (from `competition/`; 120 calls):

```powershell
uvx --python 3.12 python Eval/aireg_bench.py generate --name gpt-oss-20b --model openai/gpt-oss-20b --api_key_env OPENROUTER_API_KEY --temperature 0.3 --reasoning_effort low
```

Download ours and score both against the experts and the paper's 10 models (writes
`Benchmarking/AIReg-Bench/results.md` and a `scores.json` per run):

```powershell
hf download charlie-halo/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v2 --include "evaluation/sft-v2-checkpoint-75-aireg/*" --local-dir hf_eval
```

```powershell
Move-Item hf_eval/evaluation/sft-v2-checkpoint-75-aireg Benchmarking/AIReg-Bench/; uvx --python 3.12 python Eval/aireg_bench.py score
```

Self-check (free, no network): `uvx --python 3.12 python Eval/aireg_bench.py --self-check`.

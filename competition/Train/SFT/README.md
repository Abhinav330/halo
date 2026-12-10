# SFT on HF Jobs (2x H200)

Stock Halo 1.3.0 image, no Halo changes. The job runs `run_sft.sh`, which does two things. (1) `train_sft.py` wraps Halo's
stock `scripts/training/sft.py` to add eval-loss early stopping (patience 3). (2) It uploads the TensorBoard logs
once more after training, so the Hub gets the finished events file. The BF16 base that merges use is saved by a
separate CPU job, `export_base.py` (see `Eval/README.md`): Halo's training loader decodes `openai/gpt-oss-20b`'s
MXFP4 experts in memory and never saves them, so that script runs the same decode on CPU and saves it to
`charlie-halo/gpt-oss-20b-BF16`. This folder is mounted read-only at `/configs`. Everything else (Halo, its stock
harmony chat template) comes from the image at `/workspace`. The YAML's `assistant_message_template` is
`assistant<|channel|>analysis`, not the cookbook's `<|start|>assistant`, so completion-only masking trains the analysis
as well as the final answer (see the YAML comment). Checkpoints, TensorBoard logs and `log/run.log` are
pushed to the Hub repo at every save (`hub_strategy: all_checkpoints`); nothing is kept on the job's disk.

Run from the repo root in PowerShell (a `PS` prompt, as in the VS Code terminal). Load the token and the repo id
(`HF_SFT_REPO_ID`) from `.env` without printing them:

```powershell
$env:HF_TOKEN = ((Select-String -Path .env -Pattern '^HF_TOKEN=').Line -split '=', 2)[1]
$env:HF_SFT_REPO_ID = ((Select-String -Path .env -Pattern '^HF_SFT_REPO_ID=').Line -split '=', 2)[1]
```

In Command Prompt (cmd) instead, load both with
`for /f "tokens=1,* delims==" %a in ('findstr /b "HF_TOKEN= HF_SFT_REPO_ID=" .env') do @set "%a=%b"` and write
`%HF_SFT_REPO_ID%` where the commands below say `$env:HF_SFT_REPO_ID`.

Smoke test (5 steps: one eval, one save, one push; about 10 minutes of setup plus the steps). Preview with
`--dry-run` in place of `--detach`, which submits nothing:

```powershell
hf jobs run --detach --name gptoss20b-sft-smoke --flavor h200x2 --timeout 1h --secrets HF_TOKEN -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -v ./competition/Train/SFT:/configs:ro public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- bash /configs/run_sft.sh "$env:HF_SFT_REPO_ID-smoke" --max_steps=5
```

Full run (same command, no `--max_steps`, the real repo id, a 2h timeout: the smoke test measured about 14 s a step and 17 s an eval, so at most 182 steps (5 epochs) take about 60-75 min). The YAML already names this repo:

```powershell
hf jobs run --detach --name gptoss20b-sft --flavor h200x2 --timeout 2h --secrets HF_TOKEN -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -v ./competition/Train/SFT:/configs:ro public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- bash /configs/run_sft.sh "$env:HF_SFT_REPO_ID"
```

Watch: `hf jobs logs <job_id>`, `hf jobs stats <job_id>`; stop: `hf jobs cancel <job_id>`. TensorBoard shows in the
Hub repo's "Training metrics" tab. The best checkpoint is `best_model_checkpoint` in the last `trainer_state.json`.

Smoke test checks: the job starts with our wrapper on the stock image, eval and save run, `checkpoint-5/` and `runs/`
appear in the Hub repo, and the job ends with exit 0. The step-5 log line's `num_unmasked_output_tokens_seen` should
be about 250k (80 rows x ~3.1k analysis + final). About 169k means the analysis is still masked.

## SFT v3: task rows + general rows, lighter training (against forgetting)

v2 forgot general behaviour (AIReg-Bench: 3/120 answers parsed, loops). v3 changes three things, set in its own YAML,
`gptoss-20b-lora-h200-v3.yaml` (Halo refuses `--dataset` on the command line; `run_sft.sh` reads the YAML name from
`SFT_CONFIG`, default v2's). Eval and save every 10 steps (v2: 5), as the epoch is twice as long (DECISION_LOG 5 Dec):

1. **Data:** `charlie-halo/halo-eu-ai-act-gap-dataset-sft-mix` = Dataset C `clear` (580 train, 93 eval, unchanged) plus
   600 train and 50 eval general rows: the base gpt-oss-20b's own reasoning and answers, taken ready-made from
   `andyrdt/gpt-oss-20b-rollouts` (MIT; ultrachat chat 60%, oasst1 questions 20%, gsm8k maths 15%, mbpp Python 5%) at
   reasoning effort low, medium or high (`Datasets/Dataset_G/general.py`; nothing is generated). The eval split, and
   so early stopping, now also watches general behaviour. Test is still only task rows.
2. **`lora_modules_to_save=router`:** `embed_tokens` and `lm_head` are no longer trained whole. The router stays:
   `moe_balancing: bias_update` needs it.
3. **`learning_rate=5e-5`** (v2: 1e-4).

Build the data (from `competition/`, free; first download the four files listed in `general.py`'s docstring to
`Datasets/Dataset_G/raw/` and check their sha256):

```powershell
uvx --python 3.12 --with pyarrow python -I Datasets/Dataset_G/general.py build
```

```powershell
uvx --python 3.12 --with pyarrow --with pyyaml --with requests python -I Datasets/Dataset_G/general.py mix
```

`mix` alone is a dry run (prints the card). `mix --push` publishes the dataset. Both steps are reproducible (seed
20251205): train.jsonl sha256 `f890e25a...`.

1,180 train rows = 74 steps an epoch, up to 370 steps (5 epochs); early stopping usually ends it sooner. Allow 4h.

Smoke test (forces an eval and a save at step 5; step 5's `num_unmasked_output_tokens_seen` should be about 80 x 2.5k = 200k: general rows ~2.0k
tokens each (the `build` line), task rows ~3.1k as in v2; far less means the analysis is masked):

```powershell
hf jobs run --detach --name gptoss20b-sft-v3-smoke --flavor h200x2 --timeout 1h --secrets HF_TOKEN -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e SFT_CONFIG=gptoss-20b-lora-h200-v3.yaml -v ./competition/Train/SFT:/configs:ro public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- bash /configs/run_sft.sh charlie-halo/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v3-smoke --max_steps=5 --eval_steps=5 --save_steps=5 --logging_steps=5
```

Full run:

```powershell
hf jobs run --detach --name gptoss20b-sft-v3 --flavor h200x2 --timeout 4h --secrets HF_TOKEN -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e SFT_CONFIG=gptoss-20b-lora-h200-v3.yaml -v ./competition/Train/SFT:/configs:ro public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- bash /configs/run_sft.sh charlie-halo/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v3
```

Then merge and evaluate as in `Eval/README.md`, adding `--run v3` after `merge` / `generate` (runs are named
`sft-v3-<checkpoint>-...`): the eval split at temperature 0.3, effort low, `--recount_summary` first; v3 replaces v2
only if it beats 0.871 there. Then test once, then AIReg-Bench (reported, not used to choose).

## SFT v4: v3 plus self-distilled legal rows, low effort no longer means "gap report"

v3 lost to the base on AIReg-Bench (kappa 0.626 vs 0.744): it carried the gap-report template onto other legal
prompts, and 79% of its low-effort rows were task rows (DECISION_LOG 5 Dec). v4 changes only the data, in
`gptoss-20b-lora-h200-v4.yaml` (everything else as v3; eval and save every 15 steps as the epoch is longer):

- **Data:** `charlie-halo/halo-eu-ai-act-gap-dataset-sft-mix-v4` v1.0.0 (`Datasets/Dataset_G/v4.py`): Dataset C
  `clear` (580 train, 93 eval) + 565 / 30 legal rows (the base model's own answers through OpenRouter to LegalBench,
  LEXam and EU AI Act questions; rows with a gold label keep only correct answers) + 370 / 30 general rows, mostly at
  low effort. Low-effort train rows: 47% task (v3 79%). Already published; to rebuild, the steps are in `v4.py`'s
  docstring.

1,515 train rows = ~95 steps an epoch, up to ~475 steps (5 epochs); early stopping usually ends it sooner. Allow 4h.

Smoke test (step 5's `num_unmasked_output_tokens_seen` should be about 80 x 1.9k = 150k: task rows ~3.4k tokens,
general ~1.5k, legal ~0.6k; far less means the analysis is masked):

```powershell
hf jobs run --detach --name gptoss20b-sft-v4-smoke --flavor h200x2 --timeout 1h --secrets HF_TOKEN -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e SFT_CONFIG=gptoss-20b-lora-h200-v4.yaml -v ./competition/Train/SFT:/configs:ro public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- bash /configs/run_sft.sh charlie-halo/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v4-smoke --max_steps=5 --eval_steps=5 --save_steps=5 --logging_steps=5
```

Full run:

```powershell
hf jobs run --detach --name gptoss20b-sft-v4 --flavor h200x2 --timeout 4h --secrets HF_TOKEN -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e SFT_CONFIG=gptoss-20b-lora-h200-v4.yaml -v ./competition/Train/SFT:/configs:ro public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- bash /configs/run_sft.sh charlie-halo/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v4
```

Then merge and evaluate as in `Eval/README.md` with `--run v4` (runs named `sft-v4-<checkpoint>-...`): the eval
split at temperature 0.3, effort low, `--recount_summary`; v4 replaces v2 only if it beats 0.871 there. Then test
once, then AIReg-Bench (reported, not used to choose).

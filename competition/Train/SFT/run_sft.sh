#!/usr/bin/env bash
# The SFT job's command (README.md): bash /configs/run_sft.sh <hub repo id> [config overrides, e.g. --max_steps=5]
# 1. Train (train_sft.py, Halo's SFT plus early stopping).
# 2. Upload the TensorBoard logs once more after the trainer has closed them: the pushes during training upload the
#    events file while it is still being written, so the Hub's copy ended up with the wrong size.
# The BF16 base for merges is saved by its own CPU job (export_base.py, Eval/README.md), not here.
set -euo pipefail
repo="$1"; shift
# SFT_CONFIG picks the YAML (v3: -e SFT_CONFIG=gptoss-20b-lora-h200-v3.yaml); default v2's
torchrun --nproc_per_node 2 /configs/train_sft.py "/configs/${SFT_CONFIG:-gptoss-20b-lora-h200.yaml}" --hub_model_id="$repo" "$@"
python - "$repo" <<'PY'
import sys
from huggingface_hub import HfApi
HfApi().upload_folder(repo_id=sys.argv[1], folder_path="outputs/gpt-oss-20b-lora/runs", path_in_repo="runs",
                      commit_message="Final TensorBoard logs (written after training closed them)")
print("TensorBoard logs uploaded")
PY

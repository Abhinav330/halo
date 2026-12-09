"""Halo's stock SFT script plus eval-loss early stopping, without editing Halo.

Run in the Halo training container (works with the image's own Halo at /workspace); HF Jobs command in README.md:
  torchrun --nproc_per_node 2 train_sft.py gptoss-20b-lora-h200.yaml
Config overrides follow the YAML as with `halo launch` (e.g. --max_steps=5).
Self-check (no GPU, needs halo importable): python competition/Train/SFT/train_sft.py --self-check
"""

import importlib.util
import logging
import sys
from pathlib import Path

import torch
import torch.distributed as dist

import halo
from halo.callbacks.early_stop import StopsTrainingEarly
from halo.entrypoints.script import EarlyStopExit, with_distributed_teardown

PATIENCE = 3  # evals in a row without a new best eval_loss
THRESHOLD = 0.0  # how much a new best must beat the old one by
# The stock script next to whichever Halo is installed: our checkout locally, /workspace in the HF Jobs image.
HALO_SFT = Path(halo.__file__).resolve().parents[1] / "scripts" / "training" / "sft.py"

logger = logging.getLogger(__name__)


class EvalLossEarlyStopping(StopsTrainingEarly):
    """Port of transformers.EarlyStoppingCallback (on_train_begin / on_evaluate / check_metric_value).

    Compares each eval with state.best_metric, which the trainer sets at save time, so save_steps must equal
    eval_steps. Evals inside the warmup do not count (the loss still falls fast there). Extends Halo's
    StopsTrainingEarly so Halo's runner sees the stop; ranks agree through an all-reduce.
    shortcut: the patience counter is not saved in checkpoints, so a resumed run restarts it at 0; add state() if
    runs get resumed mid-way.
    """

    def __init__(self, patience: int = PATIENCE, threshold: float = THRESHOLD):
        self.patience = patience
        self.threshold = threshold
        self.counter = 0
        self.stopped = False
        self.stop_reason = None

    def on_train_begin(self, args, state, control, **kwargs):
        if not args.load_best_model_at_end:
            logger.warning("Early stopping without load_best_model_at_end: the last weights, not the best, stay loaded.")
        if args.metric_for_best_model is None or args.eval_strategy == "no":
            raise ValueError("Early stopping needs metric_for_best_model and an eval_strategy other than 'no'.")

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        key = args.metric_for_best_model
        key = key if key.startswith("eval_") else f"eval_{key}"
        value = (metrics or {}).get(key)
        if value is None:
            logger.warning(f"Early stopping needs {key} in the eval metrics; skipping this eval.")
            return
        if state.global_step <= args.get_warmup_steps(state.max_steps):
            return
        best = state.best_metric
        better = best is None or (value > best if args.greater_is_better else value < best)
        if best is None or (better and abs(value - best) > self.threshold):
            self.counter = 0
        else:
            self.counter += 1
        if _any_rank(self.counter >= self.patience):
            control.should_training_stop = True
            control.should_save = True  # the stopping step is checkpointed too
            self.stopped = True
            self.stop_reason = (
                f"{key} did not improve for {self.patience} evals (best {best}); stopped at step {state.global_step}."
            )


def _any_rank(flag: bool) -> bool:
    if not (dist.is_available() and dist.is_initialized()):
        return flag
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    t = torch.tensor([int(flag)], device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item())


def main():
    spec = importlib.util.spec_from_file_location("halo_sft_script", HALO_SFT)
    sft = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sft)
    stopper = EvalLossEarlyStopping()
    build = sft.configure_balancing_and_build_callbacks
    sft.configure_balancing_and_build_callbacks = lambda *a, **k: [*build(*a, **k), stopper]
    try:
        sft.main()
    except EarlyStopExit:
        if not stopper.stopped:
            raise
        # Our stop is a normal finish (best checkpoint already reloaded), so the HF Job exits 0, not as a failure.
        logger.info(stopper.stop_reason)


def _self_check():
    from types import SimpleNamespace as NS

    args = NS(metric_for_best_model="eval_loss", greater_is_better=False, load_best_model_at_end=True,
              eval_strategy="steps", get_warmup_steps=lambda max_steps: 1)
    cb, state = EvalLossEarlyStopping(), NS(best_metric=None, global_step=0, max_steps=100)
    assert cb.patience == PATIENCE == 3
    stops, saves = [], []
    for loss in [1.0, 0.9, 0.95, 0.9, 0.85, 0.86, 0.86, 0.86, 0.86, 0.86, 0.80]:
        control = NS(should_training_stop=False, should_save=False)
        state.global_step += 1
        cb.on_evaluate(args, state, control, metrics={"eval_loss": loss})
        state.best_metric = loss if state.best_metric is None else min(state.best_metric, loss)
        stops.append(control.should_training_stop)
        saves.append(control.should_save)
    # Eval 1 is in the warmup. A tie (eval 4) counts as no gain, but eval 5 (0.85) is a new best before the 3rd miss.
    # Evals 6-8 do not beat 0.85, so the 8th eval stops and saves. Eval 11 is a new best and resets the counter.
    assert stops == [False] * 7 + [True, True, True, False], stops
    assert saves == stops and cb.stopped, saves
    print("self-check ok")


if __name__ == "__main__":
    _self_check() if "--self-check" in sys.argv else with_distributed_teardown(main)()

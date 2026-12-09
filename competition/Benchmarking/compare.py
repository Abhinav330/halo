"""Model comparison across the five numbers we select and report on, to Benchmarking/plots/9_model_comparison.png
and a markdown table on stdout. Reads every number from the run folders; a missing folder shows as "not run".

    uvx --python 3.12 --with seaborn python Benchmarking/compare.py sft-v6-checkpoint-N

Task runs: temperature 0.3, effort low, summary recount. AIReg-Bench: lenient parse (`**` stripped), see results.md.
"""
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

B = Path(__file__).resolve().parent
sys.path.insert(0, str(B.parent / "Eval"))
import aireg_bench as A  # noqa: E402

PARSED = {}  # AIReg run dir -> items parsed of 120

OURS, BASE, OTHER, INK, INK2 = "#257de0", "#f47230", "#9a9a9a", "#191919", "#666666"
# label -> run prefix; base runs have their own folder names
BASE_DIRS = {"test": "gpt-oss-20b-t0.3-low", "eval": None, "mmlu-val": "MMLU/base-mmlu-validation",
             "mmlu": "MMLU/base-mmlu", "aireg": "AIReg-Bench/gpt-oss-20b-bf16-aireg"}
RUNS = {"base": None, "v2 ckpt-75": "sft-v2-checkpoint-75", "v4 ckpt-180": "sft-v4-checkpoint-180",
        "v5 Charlie ckpt-300": "sft-v5c-checkpoint-300", "v6 Alpha ckpt-260": "sft-v6-checkpoint-260",
        "v6 Bravo ckpt-260": "sft-v6b-checkpoint-260"}  # user naming: NATO letters
NATO = {"v6b": "v6 Bravo", "v7": "v7 Alpha"}  # internal run name -> presented name, for the new run's label
METRICS = [("test", "Task score, test split (95)", 0.85, "target 0.85"),
           ("eval", "Task score, eval split (173)", None, None),
           ("mmlu-val", "MMLU validation (selection)", 0.885, "gate 0.885"),
           ("mmlu", "MMLU test (report only)", 0.83, "target 0.83"),
           ("aireg", "AIReg-Bench weighted kappa", None, None)]


def dirs(prefix):
    if prefix is None:
        return BASE_DIRS
    v2 = prefix.startswith("sft-v2")  # v2's runs were named by sampling setting
    return {"test": prefix + ("-t0.3-low" if v2 else ""), "eval": prefix + ("-eval-t0.3-low" if v2 else "-eval"),
            # v2 MMLU-val (0.507, 591 retries) was logged unreliable and stopped by the user: not shown
            "mmlu-val": None if v2 else f"MMLU/{prefix}-mmlu-validation", "mmlu": f"MMLU/{prefix}-mmlu",
            "aireg": f"AIReg-Bench/{prefix}-aireg"}


def value(metric, d):
    p = B / d if d else None
    if p is None or not p.exists():
        return None
    if metric in ("test", "eval"):
        return json.loads((p / "summary.json").read_text(encoding="utf-8"))["code"]["score"]
    if metric.startswith("mmlu"):
        s = [x["reward"] for r in json.loads((p / "mmlu.json").read_text(encoding="utf-8")) for x in r["samples"]]
        return sum(s) / len(s)
    ref, median = A.reference()
    index, pred = {it["id"]: i for i, it in enumerate(ref["items"])}, [None] * len(median)
    for line in (p / "outputs.jsonl").read_text(encoding="utf-8").splitlines():
        if line:
            r = json.loads(line)
            pred[index[r["id"]]] = A.parse((r["output"] or "").replace("**", ""))
    m = A.metrics(pred, median)
    PARSED[d] = m["n"]
    return m["kappa_w"]


def main(new):
    run, ckpt = new.removeprefix("sft-").split("-checkpoint-")
    runs = dict(RUNS, **{f"{NATO.get(run, run)} ckpt-{ckpt}": new})
    table = {lab: {m: value(m, dirs(pre)[m]) for m, *_ in METRICS} for lab, pre in runs.items()}
    note = {lab: PARSED.get(dirs(pre)["aireg"]) for lab, pre in runs.items()}
    assert table["base"]["aireg"] and table["v5 Charlie ckpt-300"]["test"], "reference runs missing"
    base_aireg = table["base"]["aireg"]
    print("| model | " + " | ".join(t for _, t, *_ in METRICS) + " |\n|---|" + "---|" * len(METRICS))
    for lab, row in table.items():
        print(f"| {lab} | " + " | ".join("not run" if row[m] is None else f"{row[m]:.3f}" for m, *_ in METRICS)
              + f" |  (AIReg parsed {note[lab]}/120)")

    labels = list(table)[::-1]  # newest run at the bottom, next to the target labels
    fig, axes = plt.subplots(1, len(METRICS), figsize=(17, 3.6), sharey=True)
    for ax, (m, title, target, tlabel) in zip(axes, METRICS):
        if m == "aireg":
            target, tlabel = base_aireg, f"base {base_aireg:.3f}"
        vals = [table[l][m] for l in labels]
        colors = [OURS if l == labels[0] else BASE if l == "base" else OTHER for l in labels]
        bad = [m == "aireg" and (note[l] or 0) < 60 for l in labels]  # under half parsed: kappa means nothing
        ax.barh(labels, [0 if v is None or b else max(v, 0) for v, b in zip(vals, bad)], color=colors, height=0.6)
        for y, (v, b) in enumerate(zip(vals, bad)):
            txt = "not run" if v is None else f"{note[labels[y]]}/120 parsed" if b else f"{v:.3f}"
            ax.text(0.01 if v is None or b else max(v, 0) + 0.01, y, txt, va="center",
                    fontsize=9.5, color=INK if v is not None and not b else INK2)
        if target:
            ax.axvline(target, color=INK, lw=1, ls="--")
            ax.text(target, -0.75, tlabel, fontsize=8.5, color=INK2, ha="center", va="top")
        ax.set_xlim(0, 1.12)
        ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", color=INK)
        ax.tick_params(length=0, labelsize=9.5)
        ax.set_xticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(f"{labels[0]} against base and earlier SFT runs", x=0.01, y=1.1, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.01, -0.06, "Task runs: temperature 0.3, effort low, summary recount; base has no eval-split run. "
             "AIReg-Bench: lenient parse, report only. MMLU test: report only; v2 was not run on MMLU test.",
             fontsize=9, color=INK2)
    out = B / "plots" / "9_model_comparison.png"
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sft-v5c-checkpoint-300")

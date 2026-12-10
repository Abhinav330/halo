"""Publish Dataset C (the SFT rows from build.py) as a public Hugging Face dataset. Dry run by default.

    uv run python Datasets/Dataset_C/HF_dataset_create.py --strategy plain          # prints the card and the file hashes
    uv run python Datasets/Dataset_C/HF_dataset_create.py --strategy plain --push   # uploads, tags v<VERSION>, checks a signed-out download

Uploads data/<strategy>/train.jsonl, eval.jsonl and test.jsonl exactly as build.py wrote them, and the card. Upload code, token and
the never-move-a-tag rule are Dataset B's (Dataset_B/HF_dataset_create.py).
"""
import argparse, hashlib, importlib.util, json, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPOS = {"clear": "charlie-halo/halo-eu-ai-act-gap-dataset-sft",         # SFT v2 trained on this one
         "plain": "charlie-halo/halo-eu-ai-act-gap-dataset-sft-plain"}   # built, not used for training; own repo so neither overwrites the other
VERSION = "1.0.0"
SPLITS = ("train", "eval", "test")   # Dataset B's split names (user, 4 Dec)
CASES = "charlie-halo/halo-eu-ai-act-gap-cases"
_spec = importlib.util.spec_from_file_location("dataset_b_hf", HERE.parent / "Dataset_B" / "HF_dataset_create.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

YAML = """---
pretty_name: EU AI Act Gap Reports, SFT rows with reasoning (Dataset C)
language:
- en
license: mit
tags:
- eu-ai-act
- legal
- compliance
- synthetic
- reasoning
- distillation
- white-circle-halo-competition
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.jsonl
  - split: eval
    path: data/eval.jsonl
  - split: test
    path: data/test.jsonl
- config_name: sft
  data_files:
  - split: train
    path: data/train.jsonl
  - split: validation
    path: data/eval.jsonl
---
"""

CARD = """
# EU AI Act Gap Reports, SFT rows with reasoning (Dataset C)

Made for the **White Circle Halo Competition** (track `ft-gpt-oss`) to fine-tune gpt-oss-20b. Each row is one
chat: the exact prompt the trained model gets, then a teacher model's {thinking_what} and its JSON gap report.

**Version {version} (frozen).** Use the `v{version}` tag of this repository to get exactly these files.

| File | Rows | sha256 |
|---|---|---|
{files}

## Rows

- `messages`: `system`, `user` (the case prompt) and `assistant` with `content` (the JSON report) and `thinking`
  (the teacher's {thinking_what}, rendered into gpt-oss's analysis channel by the harmony template).
- `reasoning_effort`: `low` in every row, the teacher's setting.
- `case_id`, `kind`: the case in [Dataset B]({cases_url}) (`v1.0.0`).
- `split`, `source_run`: which split and which teacher run the row came from.
- `wrong_vs_gold`: requirement IDs where the report's status differs from the gold label (train: at most
  {max_wrong}; eval and test: not filtered).

## Splits

- `train`: {n_train} of the {n_train_cases} cases in Dataset B's **train** split.
- `eval`: {n_eval} answers on Dataset B's **eval** split, for eval loss and early stopping.
- `test`: {n_test} answers on Dataset B's **test** split. Never train or tune on it.
- Config `sft` holds only `train` and `validation` (= `eval`), for trainers that evaluate on a split named `test` when
  there is one: `load_dataset("{repo}", "sft")`.

## How it was made

{how} The kept answer passes every evidence rule and has
  the fewest statuses that differ from the gold, then the fewest tokens. A case is kept if at most {max_wrong}
  statuses differ and no real gap is called met; other cases are dropped. No human review was applied.
- Wrong statuses per kept train row: {wrong_hist}.

## Limits

- Descriptions and gold labels are synthetic (see Dataset B's limits). Reasoning and reports are model output and
  can be wrong even where the status matches the gold.
- The labels are a working aid for training, not legal advice.

## License

MIT. The teacher model is MIT-licensed; under Nebius Token Factory's terms the customer owns the outputs.
"""

HOW = {
    "plain": """- Teacher: {teacher}, served by Nebius Token Factory, reasoning effort low, temperature 1.0, max_tokens {max_tokens},
  given exactly the case prompt the student gets. The row's `thinking` is the teacher's own reasoning.
- Train: {n_runs} answer(s) per case. An answer is unusable if it was cut off at max_tokens, has no reasoning, or is
  not a valid report. Code then rewrites the summary counts from the findings and repairs evidence quotes that differ
  from the description only in quote marks, dashes or ellipses.""",
    "clear": """- Teacher: {teacher}, served by Nebius Token Factory, reasoning effort low, temperature 1.0, max_tokens {max_tokens}.
  It got the case prompt plus extra lines (`{teacher_prompt}`, sha `{teacher_prompt_sha}`) asking for a short
  analysis first: the deciding facts, one line per requirement with its status, and the counts; then the report.
  The row's `thinking` is that analysis and its prompt is the student's prompt without the extra lines. The
  teacher's private reasoning is not in the dataset.
- Train: one answer per case, and up to two more for cases whose earlier answers were not kept. An answer is unusable if it
  was cut off at max_tokens, has no analysis, is not a valid report, or its analysis and report give different
  statuses. Code then rewrites the summary counts from the findings and repairs evidence quotes that differ from
  the description only in quote marks, dashes or ellipses."""}
WHAT = {"plain": "reasoning", "clear": "short written analysis"}


def card(rows, files, strategy):
    tr = rows["train"]
    meta = json.loads((B.HERE.parent.parent / "Benchmarking" / tr[0]["source_run"] / "meta.json").read_text(encoding="utf-8"))
    return YAML + CARD.format(
        version=VERSION, cases_url=f"https://huggingface.co/datasets/{CASES}",
        files="\n".join(f"| `{p}` | {len(rows[s]):,} | `{hashlib.sha256(files[p]).hexdigest()}` |" for s, p in zip(SPLITS, files)),
        n_train=f"{len(tr):,}", n_train_cases=len((B.HERE / "data" / "train.jsonl").read_text(encoding="utf-8").splitlines()),
        n_eval=len(rows["eval"]), n_test=len(rows["test"]), repo=REPOS[strategy], teacher=meta["model"], max_wrong=max(len(r["wrong_vs_gold"]) for r in tr),
        thinking_what=WHAT[strategy], how=HOW[strategy].format(
            teacher=meta["model"], max_tokens=meta["max_tokens"], n_runs=len({r["source_run"] for r in tr}),
            teacher_prompt=meta.get("teacher_prompt"), teacher_prompt_sha=meta.get("teacher_prompt_sha")),
        wrong_hist=", ".join(f"{k}: {v}" for k, v in sorted(Counter(len(r["wrong_vs_gold"]) for r in tr).items())))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strategy", choices=WHAT, required=True, help="which build.py output to publish: data/<strategy>/")
    ap.add_argument("--push", action="store_true", help="upload to Hugging Face (default: dry run)")
    a = ap.parse_args()
    src = HERE / "data" / a.strategy
    files = {f"data/{s}.jsonl": (src / f"{s}.jsonl").read_bytes().replace(b"\r\n", b"\n") for s in SPLITS
             if (src / f"{s}.jsonl").exists()}
    if len(files) != len(SPLITS):
        sys.exit(f"run build.py --strategy {a.strategy} first: {src} needs {', '.join(s + '.jsonl' for s in SPLITS)}")
    rows = {s: [json.loads(x) for x in files[f"data/{s}.jsonl"].decode("utf-8").splitlines()] for s in SPLITS}
    assert all(r["split"] == s for s in SPLITS for r in rows[s]), "a row is in the wrong split"
    ids = [{r["case_id"] for r in rows[s]} for s in SPLITS]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]), "a case is in two splits"
    readme = card(rows, files, a.strategy)
    files["README.md"] = readme.encode("utf-8")
    if a.push:
        B.publish(files, REPOS[a.strategy], VERSION, "Dataset C")
    else:
        print(readme + "\ndry run: nothing uploaded. Use --push to publish.")
    print(f"repo {REPOS[a.strategy]}  tag v{VERSION}  public")
    for path, b in files.items():
        print(f"  {path}  {len(b):,} bytes  sha256 {hashlib.sha256(b).hexdigest()}")


if __name__ == "__main__":
    main()

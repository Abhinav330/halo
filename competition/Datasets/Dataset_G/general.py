"""Dataset G: general chat, maths and code answered by the base gpt-oss-20b itself, mixed into Dataset C's `clear` rows for SFT v3.

SFT v2 forgot general behaviour (AIReg-Bench: 3/120 answers parsed, loops). Training on the base model's own answers to
general prompts, at mixed reasoning effort, keeps that behaviour (self-distillation). The answers come ready-made from
andyrdt/gpt-oss-20b-rollouts (MIT): gpt-oss-20b's own reasoning and answers, labelled by reasoning effort. Nothing is
generated here. Run from competition/:

  build  (free)  read raw/, drop unusable answers, sample train/eval rows -> data/general/{train,eval}.jsonl
  mix    (free)  Dataset C clear + general -> data/mix/{train,eval,test}.jsonl; --push publishes it (dry run without)

raw/ (gitignored; download each to raw/ under the name shown, then check its sha256). All from
huggingface.co/datasets/andyrdt/gpt-oss-20b-rollouts/resolve/b99dc32c2e3458f47114cac3617f5f8f70c507d0/<config>/train/0000.parquet
(the Hub's parquet branch, refs/convert/parquet, at that commit):
  ultrachat_200k_train_sft.parquet  config ultrachat_200k (its train split = ultrachat's train_sft prompts)
                                    sha256 d45a39faa68e7d429e508061e30bb0a4334e1de5af2317760cb63daf954e1f31
  oasst1_train.parquet              config oasst1         sha256 11691d43818667f7346932151cde91a74dd7dfe48204e8c630beb647360f387b
  gsm8k_main_train.parquet          config gsm8k          sha256 93c7d2d46dd49dc1e0210da44aa054668075f5ae0733c65ce53d907936b27c2b
  mbpp_full_train.parquet           config mbpp           sha256 dde01ba6229363e5e69a95acbd8362b3c1d68909c18306054479a3ded975f94d

Self-check (no network): python Datasets/Dataset_G/general.py --self-check
"""
import argparse, hashlib, json, random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMP = HERE.parents[1]
RAW, DATA = HERE / "raw", HERE / "data"
CLEAR = COMP / "Datasets" / "Dataset_C" / "data" / "clear"
REPO, VERSION = "charlie-halo/halo-eu-ai-act-gap-dataset-sft-mix", "1.0.0"
SEED = 20251205
EFFORTS = ("low", "medium", "high")
N = {"train": 600, "eval": 50}
SOURCES = {   # name: (file in raw/, share of the rows)
    "ultrachat": ("ultrachat_200k_train_sft.parquet", 0.60),   # chat, instructions, writing
    "oasst1": ("oasst1_train.parquet", 0.20),                  # human-written questions, several languages
    "gsm8k": ("gsm8k_main_train.parquet", 0.15),               # grade-school maths (no low-effort rows)
    "mbpp": ("mbpp_full_train.parquet", 0.05)}                 # short Python tasks (no low-effort rows)
ROLLOUTS, COMMIT = "andyrdt/gpt-oss-20b-rollouts", "b99dc32c2e3458f47114cac3617f5f8f70c507d0"
SOURCE_RUN = f"{ROLLOUTS}@{COMMIT[:7]}"
MAX_PROMPT_CHARS = 4000   # a few pasted articles; short questions are what we want more of


def jl(path):
    # split("\n"), not splitlines(): answers hold raw U+2028/U+0085, which splitlines() treats as line ends
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").split("\n") if x.strip()]


def write_jl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")


def problem(o):
    """Why a rollout is unusable, or None. The dataset has no finish_reason: an empty answer is a cut-off one."""
    p, out, think = o["user_content"] or "", o["assistant_content"] or "", o["assistant_thinking"] or ""
    if o["system_reasoning_effort"] not in EFFORTS:
        return "unknown effort"
    if not p.strip() or len(p) > MAX_PROMPT_CHARS:
        return "prompt empty or too long"
    if not out.strip():
        return "empty answer (cut off)"
    if not think.strip():
        return "no reasoning"
    if "<|" in p + out + think:
        return "special token"   # would break the harmony template
    for t in (think, out):   # the v2 failure: the same tail over and over
        if len(t) > 600 and t.count(t[-200:]) >= 3:
            return "loops"
    return None


def row(src, o, split):
    """A Halo SFT row with Dataset C's columns. No system prompt: the rollouts have none."""
    p = o["user_content"].strip()
    return {"messages": [{"role": "user", "content": p},
                         {"role": "assistant", "content": o["assistant_content"].strip(),
                          "thinking": o["assistant_thinking"].strip()}],
            "reasoning_effort": o["system_reasoning_effort"],
            "case_id": f"{src}-{hashlib.sha256(p.encode()).hexdigest()[:12]}", "kind": f"general-{src}",
            "split": split, "source_run": SOURCE_RUN, "wrong_vs_gold": []}


def build():
    import pyarrow.parquet as pq
    rng, total, why = random.Random(SEED), sum(N.values()), Counter()
    picked = []
    for src, (fname, share) in SOURCES.items():
        by_effort = {}
        for o in pq.read_table(RAW / fname).to_pylist():
            bad = problem(o)
            why[(src, o["system_reasoning_effort"], bad or "usable")] += 1
            if not bad:
                by_effort.setdefault(o["system_reasoning_effort"], []).append(o)
        want, efforts = round(total * share), sorted(by_effort)   # even over the efforts this source has
        for i, e in enumerate(efforts):
            k = want // len(efforts) + (i < want % len(efforts))
            picked += [(src, o) for o in rng.sample(by_effort[e], k)]
    rng.shuffle(picked)
    rows = {"eval": [row(s, o, "eval") for s, o in picked[:N["eval"]]],
            "train": [row(s, o, "train") for s, o in picked[N["eval"]:]]}
    ids = [r["case_id"] for rs in rows.values() for r in rs]
    assert len(ids) == len(set(ids)), "a prompt was picked twice"
    for s, rs in rows.items():
        write_jl(DATA / "general" / f"{s}.jsonl", rs)
        chars = sum(len(r["messages"][-1]["content"]) + len(r["messages"][-1]["thinking"]) for r in rs) / max(len(rs), 1)
        print(f"{s}: {len(rs)} rows, efforts {dict(Counter(r['reasoning_effort'] for r in rs))}, "
              f"kinds {dict(Counter(r['kind'] for r in rs))}, ~{chars / 4:,.0f} trained tokens a row (chars/4)")
    print("rollouts read (source, effort, verdict):")
    for k, n in sorted(why.items()):
        print(f"  {k}: {n}")


def mix(push):
    rng = random.Random(SEED)
    gen = {s: jl(DATA / "general" / f"{s}.jsonl") for s in ("train", "eval")}
    out = {}
    for s in ("train", "eval", "test"):
        rs = jl(CLEAR / f"{s}.jsonl") + gen.get(s, [])   # test stays Dataset C's: the task score is what we compare
        rng.shuffle(rs)
        out[s] = rs
    ids = [{r["case_id"] for r in out[s]} for s in out]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]), "an id is in two splits"
    assert all(r["split"] == s for s in out for r in out[s]), "a row is in the wrong split"
    for s, rs in out.items():
        write_jl(DATA / "mix" / f"{s}.jsonl", rs)
    files = {f"data/{s}.jsonl": (DATA / "mix" / f"{s}.jsonl").read_bytes() for s in out}
    files["README.md"] = card(out, files).encode("utf-8")
    import importlib.util
    spec = importlib.util.spec_from_file_location("dataset_b_hf", COMP / "Datasets" / "Dataset_B" / "HF_dataset_create.py")
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    if push:
        B.publish(files, REPO, VERSION, "SFT mix")
    else:
        print(files["README.md"].decode() + "\ndry run: nothing uploaded. Use --push to publish.")
    print(f"repo {REPO}  tag v{VERSION}  public")
    for path, b in files.items():
        print(f"  {path}  {len(b):,} bytes  sha256 {hashlib.sha256(b).hexdigest()}")


CARD = """---
pretty_name: EU AI Act Gap Reports + general self-distilled chat (SFT mix)
language:
- en
license: mit
tags:
- eu-ai-act
- compliance
- reasoning
- self-distillation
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

# EU AI Act Gap Reports + general self-distilled chat (SFT mix)

Made for the **White Circle Halo Competition** (track `ft-gpt-oss`) to fine-tune gpt-oss-20b without losing its
general behaviour. **Version {version} (frozen):** use the `v{version}` tag.

| File | Rows | Task rows | General rows | sha256 |
|---|---|---|---|---|
{files}

## What is in it

- **Task rows** (`kind` not starting with `general`): Dataset C's `clear` rows unchanged,
  [charlie-halo/halo-eu-ai-act-gap-dataset-sft](https://huggingface.co/datasets/charlie-halo/halo-eu-ai-act-gap-dataset-sft)
  `v1.0.0`. Reasoning effort `low`.
- **General rows** (`kind` `general-<source>`): rows of
  [{rollouts}](https://huggingface.co/datasets/{rollouts}) (MIT, commit `{commit}`), in which the base gpt-oss-20b
  itself answered prompts from ultrachat_200k (MIT), oasst1 (Apache-2.0), gsm8k (MIT) and mbpp (CC-BY-4.0), at reasoning
  effort low, medium or high (the row's `reasoning_effort`). `thinking` is the model's own reasoning; nothing was
  rewritten. Sampled with seed {seed}: ultrachat 60%, oasst1 20%, gsm8k 15%, mbpp 5%, evenly over the efforts each
  source has (gsm8k and mbpp have no low-effort rows). Dropped before sampling: empty answers (the source has no
  finish reason; an empty answer is a cut-off one), answers without reasoning, text with harmony special tokens,
  prompts over {max_prompt} characters, and answers ending in a repeated loop. General efforts: {efforts}.
  The source card does not state the sampling settings (temperature, max tokens).
- `test` holds only task rows: the task score is what the fine-tune is judged on. Never train or tune on it.
- Config `sft` holds `train` and `validation` (= `eval`).

## Limits

- Task rows: see Dataset C's card (synthetic cases, model-written analyses and reports).
- General answers are the base model's output and are not checked for correctness; they are there to keep its
  behaviour, not to teach facts.

## License

MIT. The general rows come from {rollouts} (MIT); their prompts keep their own licences (ultrachat_200k MIT, oasst1
Apache-2.0, gsm8k MIT, mbpp CC-BY-4.0, which asks for attribution: Austin et al. 2021, *Program Synthesis with Large
Language Models*). The gpt-oss models are Apache-2.0.
"""


def card(out, files):
    gen = lambda rs: sum(r["kind"].startswith("general") for r in rs)
    return CARD.format(
        version=VERSION, rollouts=ROLLOUTS, commit=COMMIT, seed=SEED, max_prompt=MAX_PROMPT_CHARS,
        files="\n".join(f"| `data/{s}.jsonl` | {len(rs):,} | {len(rs) - gen(rs):,} | {gen(rs):,} | "
                        f"`{hashlib.sha256(files[f'data/{s}.jsonl']).hexdigest()}` |" for s, rs in out.items()),
        efforts=", ".join(f"{e} {n}" for e, n in sorted(Counter(
            r["reasoning_effort"] for rs in out.values() for r in rs if r["kind"].startswith("general")).items())))


def self_check():
    ok = {"user_content": "Capital of France?", "system_reasoning_effort": "medium",
          "assistant_thinking": "The capital of France is Paris.", "assistant_content": "Paris."}
    assert problem(ok) is None
    assert problem({**ok, "assistant_content": "  "}) == "empty answer (cut off)"
    assert problem({**ok, "assistant_content": None}) == "empty answer (cut off)"
    assert problem({**ok, "assistant_thinking": ""}) == "no reasoning"
    assert problem({**ok, "system_reasoning_effort": "minimal"}) == "unknown effort"
    assert problem({**ok, "user_content": "x" * (MAX_PROMPT_CHARS + 1)}) == "prompt empty or too long"
    assert problem({**ok, "assistant_content": "Paris.<|end|>"}) == "special token"
    assert problem({**ok, "assistant_thinking": "start. " + "We need to check the article again. " * 40}) == "loops"
    assert problem({**ok, "assistant_thinking": " ".join(f"step {i} adds {i * 7} to the sum." for i in range(80))}) is None
    tmp = DATA / "self_check.jsonl"
    write_jl(tmp, [{"t": "a b\x85c"}])
    assert jl(tmp) == [{"t": "a b\x85c"}]
    tmp.unlink()
    r = row("gsm8k", {**ok, "user_content": " 2+2? "}, "train")
    assert r["messages"][0]["content"] == "2+2?" and r["case_id"].startswith("gsm8k-") and r["reasoning_effort"] == "medium"
    clear = jl(CLEAR / "train.jsonl")[0] if (CLEAR / "train.jsonl").exists() else None
    if clear:   # same columns as Dataset C, so one jsonl loads with one schema
        assert set(r) == set(clear), set(r) ^ set(clear)
    assert [m["role"] for m in r["messages"]] == ["user", "assistant"]
    print("self-check ok" + ("" if clear else " (Dataset C clear rows not built here; column check skipped)"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", nargs="?", choices=("build", "mix"))
    ap.add_argument("--push", action="store_true", help="mix: upload to Hugging Face (default: dry run)")
    ap.add_argument("--self-check", action="store_true")
    a = ap.parse_args()
    if a.self_check:
        return self_check()
    if a.step == "build":
        build()
    if a.step == "mix":
        mix(a.push)


if __name__ == "__main__":
    main()

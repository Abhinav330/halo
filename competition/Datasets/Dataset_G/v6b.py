"""SFT mix v6b (v6 Bravo) = mix v5 (v1.0.0, unchanged) + the gpt-oss-extra rows (gptoss_extra.py) added to train only.

Same 140 questions as mix v6 (v6 Alpha), but no Kimi-written answers or thinking: gpt-oss-120b wrote both.
The eval split stays mix v5's, so eval_loss and early stopping compare with v5c. The test split stays Dataset C's.
Run:  python -I Datasets/Dataset_G/v6b.py [--push]     (dry run without --push)
"""
import argparse, hashlib, importlib.util, random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("dataset_g_v5", HERE / "v5.py")
V5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V5)
G, V4 = V5.G, V5.V4
EXTRA, MIX = G.DATA / "gptoss_extra", G.DATA / "mix_v6b"
REPO, VERSION, SEED = "charlie-halo/halo-eu-ai-act-gap-dataset-sft-mix-v6b", "1.0.0", 20261206

EXTRA_CARD = """- **gpt-oss-extra rows** (`kind` `general-gptoss`, train only, v6b): {n} reasoning rows for ten general subjects
  (formal logic, high-school mathematics and statistics, electrical engineering, public relations, security
  studies, virology, jurisprudence, abstract algebra, college physics), 14 questions each at low/medium/high effort
  3/6/5. Questions and answer keys written by
  [moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) (modified MIT) via Nebius Token
  Factory, 6 Dec 2026. Answers and thinking written by
  [openai/gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b) (Apache-2.0) via OpenRouter, 6 Dec 2026, at
  the row's reasoning effort and temperature 1.0, with no rewrite: the thinking is gpt-oss-120b's own trace. A second
  gpt-oss-120b call (temperature 0, effort low) checked each answer against the key; wrong answers were dropped.
  Then a strict check by a second model family (Kimi-K3.1-Pro, effort high, temperature 0): Kimi solved each
  question itself with the key hidden, and audited the key, the final answer, every claim in the answer and the
  thinking; a row was dropped if any of these failed. Scripts: `Datasets/Dataset_G/gptoss_extra.py`,
  `Datasets/Dataset_G/strict_check.py`.
- MMLU check for the gpt-oss-extra rows, stricter than the {shingle}-word one: a row is dropped if its question is an
  exact (normalised) match, shares any 8-word run, or is a close fuzzy match (difflib ratio >= 0.7) of any MMLU
  test or validation question.
"""


def build(push):
    rng = random.Random(SEED)
    out = {s: G.jl(V5.MIX5 / f"{s}.jsonl") for s in ("train", "eval", "test")}
    extra = G.jl(EXTRA / "train.jsonl")
    ref, mref = V4.overlap_ref(), V5.mmlu_ref()
    hits = [r["case_id"] for r in extra
            if V4.shingles(r["messages"][0]["content"] + " " + r["messages"][-1]["content"]) & (ref | mref)]
    assert not hits, f"gpt-oss-extra rows overlap AIReg-Bench / our eval-test documents / MMLU: {hits}"
    out["train"] = out["train"] + extra
    rng.shuffle(out["train"])
    ids = [{r["case_id"] for r in out[s]} for s in out]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]), "an id is in two splits"
    assert all(len(ids[i]) == len(out[s]) for i, s in enumerate(out)), "an id twice in a split"
    assert not any(r["kind"] == "general-kimi" for rs in out.values() for r in rs), "Kimi rows in mix v6b"
    kind = lambda r: "general" if r["kind"].startswith("general") else "legal" if r["kind"].startswith("legal") else "task"
    for s, rs in out.items():
        G.write_jl(MIX / f"{s}.jsonl", rs)
        print(f"{s}: {len(rs)} rows, kinds {dict(Counter(kind(r) for r in rs))}, "
              f"gptoss {sum(r['kind'] == 'general-gptoss' for r in rs)}, efforts {dict(Counter(r['reasoning_effort'] for r in rs))}")
    files = {f"data/{s}.jsonl": (MIX / f"{s}.jsonl").read_bytes() for s in out}
    card = V5.card(out, files).replace("(SFT mix v5)", "(SFT mix v6b)")
    mark = "- MMLU: no MMLU rows;"
    assert card.count("(SFT mix v6b)") == 2 and mark in card, "v5 card changed: update v6b.py"
    card = card.replace(mark, EXTRA_CARD.format(n=len(extra), shingle=V4.SHINGLE) + mark)
    card = card.replace(f"`{V5.REPO}`", f"`{REPO}`")
    files["README.md"] = card.encode("utf-8")
    B = V5.load("dataset_b_hf", V5.COMP / "Datasets" / "Dataset_B" / "HF_dataset_create.py")
    if push:
        B.publish(files, REPO, VERSION, "SFT mix v6b")
    else:
        print(card + "\ndry run: nothing uploaded. Use --push to publish.")
    print(f"repo {REPO}  tag v{VERSION}  public")
    for path, b in files.items():
        print(f"  {path}  {len(b):,} bytes  sha256 {hashlib.sha256(b).hexdigest()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--push", action="store_true")
    build(ap.parse_args().push)

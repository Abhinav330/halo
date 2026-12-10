"""SFT mix v6 = mix v5 (v1.0.0, unchanged) + the Kimi-extra rows (kimi_extra.py) added to train only.

The eval split stays mix v5's, so eval_loss and early stopping compare with v5c. The test split stays Dataset C's.
Run:  python -I Datasets/Dataset_G/v6.py [--push]     (dry run without --push)
"""
import argparse, hashlib, importlib.util, random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("dataset_g_v5", HERE / "v5.py")
V5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V5)
G, V4 = V5.G, V5.V4
KIMI, MIX6 = G.DATA / "kimi_extra", G.DATA / "mix_v6"
REPO, VERSION, SEED = "charlie-halo/halo-eu-ai-act-gap-dataset-sft-mix-v6", "1.0.0", 20261206

KIMI_CARD = """- **Kimi-extra rows** (`kind` `general-kimi`, train only, v6): {n} reasoning rows for ten general subjects
  (formal logic, high-school mathematics and statistics, electrical engineering, public relations, security
  studies, virology, jurisprudence, abstract algebra, college physics), 14 questions each at low/medium/high effort
  3/6/5. Questions, answers and thinking written by
  [moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) (modified MIT) via Nebius Token
  Factory, 6 Dec 2026: Kimi wrote original questions with an answer key, answered each at reasoning effort low, a
  second Kimi call checked the answer against the key (wrong answers dropped), and Kimi rewrote the thinking in
  gpt-oss-20b's style to a per-effort length (about 40/300/700 tokens), shown two real gpt-oss-20b traces from the
  andyrdt rollouts as examples. Script: `Datasets/Dataset_G/kimi_extra.py`.
- MMLU check for the Kimi-extra rows, stricter than the {shingle}-word one: a row is dropped if its question is an
  exact (normalised) match, shares any 8-word run, or is a close fuzzy match (difflib ratio >= 0.7) of any MMLU
  test or validation question.
"""


def build(push):
    rng = random.Random(SEED)
    out = {s: G.jl(V5.MIX5 / f"{s}.jsonl") for s in ("train", "eval", "test")}
    kimi = G.jl(KIMI / "train.jsonl")
    ref, mref = V4.overlap_ref(), V5.mmlu_ref()
    hits = [r["case_id"] for r in kimi
            if V4.shingles(r["messages"][0]["content"] + " " + r["messages"][-1]["content"]) & (ref | mref)]
    assert not hits, f"Kimi rows overlap AIReg-Bench / our eval-test documents / MMLU: {hits}"
    out["train"] = out["train"] + kimi
    rng.shuffle(out["train"])
    ids = [{r["case_id"] for r in out[s]} for s in out]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]), "an id is in two splits"
    assert all(len(ids[i]) == len(out[s]) for i, s in enumerate(out)), "an id twice in a split"
    kind = lambda r: "general" if r["kind"].startswith("general") else "legal" if r["kind"].startswith("legal") else "task"
    for s, rs in out.items():
        G.write_jl(MIX6 / f"{s}.jsonl", rs)
        print(f"{s}: {len(rs)} rows, kinds {dict(Counter(kind(r) for r in rs))}, "
              f"kimi {sum(r['kind'] == 'general-kimi' for r in rs)}, efforts {dict(Counter(r['reasoning_effort'] for r in rs))}")
    files = {f"data/{s}.jsonl": (MIX6 / f"{s}.jsonl").read_bytes() for s in out}
    card = V5.card(out, files).replace("(SFT mix v5)", "(SFT mix v6)")
    mark = "- MMLU: no MMLU rows;"
    assert card.count("(SFT mix v6)") == 2 and mark in card, "v5 card changed: update v6.py"
    card = card.replace(mark, KIMI_CARD.format(n=len(kimi), shingle=V4.SHINGLE) + mark)
    card = card.replace(f"`{V5.REPO}`", f"`{REPO}`")
    files["README.md"] = card.encode("utf-8")
    B = V5.load("dataset_b_hf", V5.COMP / "Datasets" / "Dataset_B" / "HF_dataset_create.py")
    if push:
        B.publish(files, REPO, VERSION, "SFT mix v6")
    else:
        print(card + "\ndry run: nothing uploaded. Use --push to publish.")
    print(f"repo {REPO}  tag v{VERSION}  public")
    for path, b in files.items():
        print(f"  {path}  {len(b):,} bytes  sha256 {hashlib.sha256(b).hexdigest()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--push", action="store_true")
    build(ap.parse_args().push)

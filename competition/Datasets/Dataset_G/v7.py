"""SFT mix v7 = mix v6b with maths at high reasoning effort only (user, 6 Dec).

Why: v5 Charlie and v6 Bravo lose most on maths and STEM in MMLU (high-school maths 0.99 -> 0.69). The user's call:
- gsm8k and NuminaMath (maths) train at high effort only. Each medium row is swapped for a fresh high-effort row from
  the same andyrdt pool (base gpt-oss-20b's own answers, nothing generated), so the amount of maths stays the same.
  These pools have no low-effort rows.
- gpt-oss-extra rows for high-school mathematics, formal logic, college physics and abstract algebra: low and medium
  rows dropped, high rows kept (no replacement: new rows would need paid generation).
- hard-extra rows (hard_extra.py, user 6 Dec): 10 very hard questions each for econometrics, electrical engineering,
  public relations, college mathematics, college chemistry and college physics, plus 10 multipart each for
  electrical engineering, security studies and virology; high effort, max_tokens 30000 (rows stay under 32768).
The eval split stays mix v5's (eval_loss and early stopping compare with v5c and v6b); test stays Dataset C's.
Run from competition/:  python -I Datasets/Dataset_G/v7.py [--push]   (writes data/mix_v7/; publishes only with --push)
"""
import argparse, hashlib, importlib.util, json, random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("dataset_g_v5", HERE / "v5.py")
V5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V5)
G, V4 = V5.G, V5.V4
SRC, MIX, HARD = G.DATA / "mix_v6b", G.DATA / "mix_v7", G.DATA / "hard_extra" / "train.jsonl"
SEED = 20261207
REPO, VERSION = "charlie-halo/halo-eu-ai-act-gap-dataset-sft-mix-v7", "1.0.0"
V7_CARD = """- **mix v7 changes** (v7, built from mix v6b by `Datasets/Dataset_G/v7.py`): gsm8k and NuminaMath rows are high
  effort only (each medium row swapped for a fresh high-effort row of the same pool: the base model's own answers);
  gpt-oss-extra rows of high-school mathematics, formal logic, college physics and abstract algebra are high effort
  only (low and medium rows dropped).
- **hard-extra rows** (`kind` `general-hard`, train only, v7): {n} rows of very hard questions at high effort for
  econometrics, electrical engineering, public relations, college mathematics, college chemistry and college physics,
  plus multipart (3-4 dependent parts) questions for electrical engineering, security studies and virology.
  Questions and keys by Kimi-K3.1-Pro (Nebius), answers and thinking by gpt-oss-120b (OpenRouter, effort high,
  temperature 1.0, max_tokens 30000 so every row stays under 32768 tokens), 6 Dec 2026; judged against the key
  (multipart: every part), then the same Kimi strict re-solve and audit as the gpt-oss-extra rows, and the same MMLU,
  AIReg-Bench and eval/test overlap checks. Script: `Datasets/Dataset_G/hard_extra.py`.
"""
MATHS = ("gsm8k", "numina")
HIGH_ONLY = ("high_school_mathematics", "formal_logic", "college_physics", "abstract_algebra")


def high_only_extra(r):
    """A gpt-oss-extra row of a HIGH_ONLY subject below high effort."""
    return r["kind"] == "general-gptoss" and r["case_id"].split("-")[1] in HIGH_ONLY and r["reasoning_effort"] != "high"


def fresh_high(src, n, used, ref, rng):
    """n usable high-effort rows from the pool whose prompt is not in the mix and overlaps nothing."""
    import pyarrow.parquet as pq
    pool, seen = [], set()
    for o in pq.read_table(G.RAW / V5.GEN_SOURCES[src][0]).to_pylist():
        key = " ".join(o["user_content"].lower().split())[:80] if o["user_content"] else ""
        if o["system_reasoning_effort"] == "high" and V5.usable(src, o) and key not in seen and key not in used:
            seen.add(key)
            pool.append(o)
    rng.shuffle(pool)
    out = []
    for o in pool:
        r = G.row(src, o, "train")
        if not V4.shingles(r["messages"][0]["content"] + " " + r["messages"][-1]["content"]) & ref:
            out.append(r)
            if len(out) == n:
                return out
    raise SystemExit(f"{src}: only {len(out)} clean high-effort rows, need {n}")


def build(push):
    rng = random.Random(SEED)
    out = {s: G.jl(SRC / f"{s}.jsonl") for s in ("train", "eval", "test")}
    k = lambda r: " ".join(r["messages"][0]["content"].lower().split())[:80]
    used = {k(r) for rs in out.values() for r in rs}
    ref = V4.overlap_ref() | V5.mmlu_ref()
    train, dropped = [], Counter()
    for r in out["train"]:
        src = r["kind"].removeprefix("general-")
        if (src in MATHS and r["reasoning_effort"] != "high") or high_only_extra(r):
            dropped[(src, r["reasoning_effort"])] += 1
        else:
            train.append(r)
    added = [r for src in MATHS for r in fresh_high(src, sum(n for (s, _), n in dropped.items() if s == src), used, ref, rng)]
    if not HARD.exists():
        raise SystemExit(f"{HARD} missing: run hard_extra.py first (paid, user's go)")
    hard = G.jl(HARD)   # checked for MMLU / AIReg / eval-test overlap and strictly re-solved in hard_extra.py
    assert all(r["reasoning_effort"] == "high" for r in hard) and not {k(r) for r in hard} & used, "hard-extra row bad"
    out["train"] = train + added + hard
    print(f"hard-extra: {len(hard)} rows at high effort {dict(Counter(r['case_id'].split('-')[1] for r in hard))}")
    rng.shuffle(out["train"])
    print(f"dropped {dict(dropped)}; added {dict(Counter(r['kind'] for r in added))} at high effort")

    t = out["train"]
    assert not any(r["kind"].removeprefix("general-") in MATHS and r["reasoning_effort"] != "high" for r in t), "maths below high"
    assert not any(high_only_extra(r) for r in t), "a HIGH_ONLY subject below high"
    ids = [{r["case_id"] for r in out[s]} for s in out]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]), "an id is in two splits"
    assert all(len(ids[i]) == len(out[s]) for i, s in enumerate(out)), "an id twice in a split"
    for s, rs in out.items():
        G.write_jl(MIX / f"{s}.jsonl", rs)
        print(f"{s}: {len(rs)} rows, efforts {dict(Counter(r['reasoning_effort'] for r in rs))}")
    maths = Counter((r["kind"], r["reasoning_effort"]) for r in t if r["kind"].removeprefix("general-") in MATHS)
    print("train maths rows:", dict(maths))
    files = {f"data/{s}.jsonl": (MIX / f"{s}.jsonl").read_bytes() for s in out}
    card = V5.card(out, files).replace("(SFT mix v5)", "(SFT mix v7)")
    mark = "- MMLU: no MMLU rows;"
    assert card.count("(SFT mix v7)") == 2 and mark in card, "v5 card changed: update v7.py"
    V6B = V5.load("dataset_g_v6b", HERE / "v6b.py")
    extra = V6B.EXTRA_CARD.format(n=sum(r["kind"] == "general-gptoss" for r in t), shingle=V4.SHINGLE).replace("(`kind` `general-gptoss`, train only, v6b)", "(`kind` `general-gptoss`, train only, from v6b)")
    card = card.replace(mark, extra + V7_CARD.format(n=len(hard)) + mark).replace(f"`{V5.REPO}`", f"`{REPO}`")
    files["README.md"] = card.encode("utf-8")
    if push:
        V5.load("dataset_b_hf", V5.COMP / "Datasets" / "Dataset_B" / "HF_dataset_create.py").publish(files, REPO, VERSION, "SFT mix v7")
    else:
        print(card + "\ndry run: nothing uploaded. Use --push to publish.")
    print(f"repo {REPO}  tag v{VERSION}  public")
    for path, b in files.items():
        print(f"  {path}  {len(b):,} bytes  sha256 {hashlib.sha256(b).hexdigest()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--push", action="store_true")
    build(ap.parse_args().push)

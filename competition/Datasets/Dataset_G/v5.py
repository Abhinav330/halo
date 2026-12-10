"""Dataset G v5: v4's task and legal rows + more general rows, mostly at medium effort, for SFT v5.

Why (DECISION_LOG 6 Dec): v4 kept the task (eval split 0.880) but lost general knowledge (MMLU-val 0.785 vs base
0.896). v4 had only 370 general rows, 70% at low effort, while MMLU runs at medium. v5 keeps v4's task rows (Dataset C
clear) and legal rows unchanged, and adds ~950 general rows at low / medium / high 20 / 60 / 20 from more sources,
including harder maths (NuminaMath-CoT) and broad real user questions (WildChat-1M). All general answers are the base
gpt-oss-20b's own, ready-made in the andyrdt rollouts (self-distillation): nothing is generated. Never MMLU.
The task is not diluted per epoch: each task row is still seen once per epoch; the general rows only add steps.
Run from competition/:

  build  (free)  pick general rows -> data/general_v5/{train,eval}.jsonl (legal rows: v4's data/legal/, unchanged)
  mix    (free)  Dataset C clear + legal + general, overlap check (AIReg-Bench, our eval/test, MMLU) -> data/mix_v5/;
                 --push publishes (dry run without)

raw/ (gitignored): general.py's files, plus from huggingface.co/datasets/andyrdt/gpt-oss-20b-rollouts @ b99dc32 (MIT):
  v5_NuminaMath-CoT/NuminaMath-CoT/partial-train/0000.parquet  sha256 fc2e8a608ecfeb0324da1c630f8d72a3b969ca332d132cc966309275605be036
  v5_WildChat-1M/WildChat-1M/partial-train/0000.parquet        sha256 15c5ed34d290c334012b27a9f1932cbf8a09d7af5a399ca6ea4209c82d585313
  v5_mmlu/  huggingface.co/datasets/cais/mmlu all/{test,validation}-00000-of-00001.parquet: only to DROP overlapping rows

Self-check (no network): python -I Datasets/Dataset_G/v5.py --self-check
"""
import argparse, hashlib, importlib.util, random, re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMP = HERE.parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


V4 = load("dataset_g_v4", HERE / "v4.py")   # legal rows, overlap check and card come from v4
G = V4.G
jl, write_jl = G.jl, G.write_jl
RAW, DATA = G.RAW, G.DATA
LEGAL, GEN5, MIX5, MMLU = DATA / "legal", DATA / "general_v5", DATA / "mix_v5", RAW / "v5_mmlu"
REPO, VERSION = "charlie-halo/halo-eu-ai-act-gap-dataset-sft-mix-v5", "1.0.0"
SEED = 20251207
N_GEN = {"train": 900, "eval": 50}
GEN_SOURCES = {   # name: (file under raw/, share of the general rows)
    "ultrachat": (G.SOURCES["ultrachat"][0], 0.35),                                  # chat, instructions, writing
    "wildchat": ("v5_WildChat-1M/WildChat-1M/partial-train/0000.parquet", 0.20),     # real user questions, broad topics
    "numina": ("v5_NuminaMath-CoT/NuminaMath-CoT/partial-train/0000.parquet", 0.20),  # competition maths (no low)
    "oasst1": (G.SOURCES["oasst1"][0], 0.10),                                        # human-written questions
    "gsm8k": (G.SOURCES["gsm8k"][0], 0.10),                                          # grade-school maths (no low)
    "mbpp": (G.SOURCES["mbpp"][0], 0.05)}                                            # short Python tasks (no low)
EFFORT_SHARES = {"low": 0.20, "medium": 0.60, "high": 0.20}   # renormalised over the efforts a source has
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.\w+")


def usable(src, o):
    """general.py's checks; WildChat also mostly English (our task is) and no e-mail address (personal data)."""
    if G.problem(o):
        return False
    p = o["user_content"]
    return src != "wildchat" or (sum(c.isascii() for c in p) / len(p) > 0.95 and not EMAIL.search(p))


def general_v5(rng):
    import pyarrow.parquet as pq
    total, picked = sum(N_GEN.values()), []
    for src, (f, share) in GEN_SOURCES.items():
        by, seen = {}, set()
        for o in pq.read_table(RAW / f).to_pylist():
            key = " ".join(o["user_content"].lower().split())[:80] if o["user_content"] else ""
            if usable(src, o) and key not in seen:   # first copy only: WildChat repeats templates hundreds of times
                seen.add(key)
                by.setdefault(o["system_reasoning_effort"], []).append(o)
        want, have = round(total * share), [e for e in EFFORT_SHARES if e in by]
        w = sum(EFFORT_SHARES[e] for e in have)
        ks = {e: round(want * EFFORT_SHARES[e] / w) for e in have}
        ks[have[0]] += want - sum(ks.values())
        print(f"  {src}: usable {dict((e, len(v)) for e, v in sorted(by.items()))}, picked {ks}")
        for e, k in ks.items():
            picked += [(src, o) for o in rng.sample(by[e], k)]
    rng.shuffle(picked)
    rows = {"eval": [G.row(s, o, "eval") for s, o in picked[:N_GEN["eval"]]],
            "train": [G.row(s, o, "train") for s, o in picked[N_GEN["eval"]:]]}
    for s, rs in rows.items():
        write_jl(GEN5 / f"{s}.jsonl", rs)
        print(f"general {s}: {len(rs)} rows, efforts {dict(Counter(r['reasoning_effort'] for r in rs))}, "
              f"kinds {dict(Counter(r['kind'] for r in rs))}")


def mmlu_ref():
    """12-word shingles of every MMLU test + validation question with its choices (pasted MMLU in WildChat etc.)."""
    import pyarrow.parquet as pq
    files = [MMLU / f"{s}-00000-of-00001.parquet" for s in ("test", "validation")]
    assert all(f.exists() for f in files), f"MMLU files missing in {MMLU}: the MMLU overlap check is required"
    ref = set()
    for f in files:
        for x in pq.read_table(f, columns=["question", "choices"]).to_pylist():
            ref |= V4.shingles(x["question"] + " " + " ".join(x["choices"]))
    return ref


def mix(push):
    rng = random.Random(SEED)
    new = {s: jl(LEGAL / f"{s}.jsonl") + jl(GEN5 / f"{s}.jsonl") for s in ("train", "eval")}
    ref, mref, dropped = V4.overlap_ref(), mmlu_ref(), []
    for s in new:
        kept = []
        for r in new[s]:
            sh = V4.shingles(r["messages"][0]["content"] + " " + r["messages"][-1]["content"])
            hit = (sh & ref) or (sh & mref)
            (dropped if hit else kept).append((r["case_id"], sorted(hit)[:1]) if hit else r)
        new[s] = kept
    print(f"overlap check ({V4.SHINGLE}-word shingles vs AIReg-Bench + our eval/test documents + MMLU test/validation, "
          f"law text excluded): {len(dropped)} rows dropped {dropped[:5]}")
    out = {}
    for s in ("train", "eval", "test"):
        rs = jl(G.CLEAR / f"{s}.jsonl") + new.get(s, [])   # test stays Dataset C's
        rng.shuffle(rs)
        out[s] = rs
    ids = [{r["case_id"] for r in out[s]} for s in out]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]), "an id is in two splits"
    assert all(r["split"] == s for s in out for r in out[s]), "a row is in the wrong split"
    assert all(len(ids[i]) == len(out[s]) for i, s in enumerate(out)), "an id twice in a split"
    kind = lambda r: "general" if r["kind"].startswith("general") else "legal" if r["kind"].startswith("legal") else "task"
    for s, rs in out.items():
        write_jl(MIX5 / f"{s}.jsonl", rs)
        chars = Counter()
        for r in rs:
            chars[kind(r)] += sum(len(m["content"]) + len(m.get("thinking") or "") for m in r["messages"])
        print(f"{s}: {len(rs)} rows, kinds {dict(Counter(kind(r) for r in rs))}, "
              f"share of text {dict((k, round(v / sum(chars.values()), 2)) for k, v in chars.items())}, "
              f"efforts {dict(Counter(r['reasoning_effort'] for r in rs))}")
    files = {f"data/{s}.jsonl": (MIX5 / f"{s}.jsonl").read_bytes() for s in out}
    files["README.md"] = card(out, files).encode("utf-8")
    B = load("dataset_b_hf", COMP / "Datasets" / "Dataset_B" / "HF_dataset_create.py")
    if push:
        B.publish(files, REPO, VERSION, "SFT mix v5")
    else:
        print(files["README.md"].decode() + "\ndry run: nothing uploaded. Use --push to publish.")
    print(f"repo {REPO}  tag v{VERSION}  public")
    for path, b in files.items():
        print(f"  {path}  {len(b):,} bytes  sha256 {hashlib.sha256(b).hexdigest()}")


def v5_card():
    """v4's card with the v5 general rows and sources."""
    c = V4.CARD.replace("(SFT mix v4)", "(SFT mix v5)")
    old = re.search(r"- \*\*General rows\*\*.*?have no low-effort rows\)\.\n", c, re.S)
    assert c.count("(SFT mix v5)") == 2 and old, "v4.CARD changed: update v5_card"
    new = """- **General rows** (`kind` `general-<source>`): base gpt-oss-20b answers from
  [andyrdt/gpt-oss-20b-rollouts](https://huggingface.co/datasets/andyrdt/gpt-oss-20b-rollouts) (MIT): ultrachat,
  oasst1, gsm8k, mbpp as in v1 of the mix, plus NuminaMath-CoT (competition maths) and WildChat-1M (real user
  questions; mostly-English prompts without e-mail addresses, repeated templates kept once). Sampled at low {low}%,
  medium {medium}%, high {high}% where a source has them (gsm8k, mbpp and NuminaMath have no low-effort rows).
  No answer is generated for this mix.
- MMLU: no MMLU rows; general rows sharing a {shingle}-word run with an MMLU test or validation question are dropped.
"""
    lic = "Ravichander et al. 2019 (MIT). mbpp: Austin et al. 2021 (CC BY 4.0)."
    assert lic in c, "v4.CARD changed: update v5_card"
    return c[:old.start()] + new + c[old.end():].replace(lic, lic + " WildChat-1M: Zhao et al. 2024 (ODC-BY). "
                                                          "NuminaMath-CoT: Li et al. 2024 (Apache-2.0).")


def card(out, files):
    kind = lambda r: "general" if r["kind"].startswith("general") else "legal" if r["kind"].startswith("legal") else "task"
    meta = LEGAL / "generate_meta.json"
    temp = V4.json.loads(meta.read_text(encoding="utf-8"))["temperature"] if meta.exists() else "?"
    return v5_card().format(
        version=VERSION, temperature=temp, shingle=V4.SHINGLE,
        low=round(EFFORT_SHARES["low"] * 100), medium=round(EFFORT_SHARES["medium"] * 100), high=round(EFFORT_SHARES["high"] * 100),
        files="\n".join(f"| `data/{s}.jsonl` | {len(rs):,} | " + " | ".join(f"{sum(kind(r) == k for r in rs):,}" for k in ("task", "legal", "general"))
                        + f" | `{hashlib.sha256(files[f'data/{s}.jsonl']).hexdigest()}` |" for s, rs in out.items()),
        efforts=", ".join(f"{e} {n}" for e, n in sorted(Counter(r["reasoning_effort"] for rs in out.values() for r in rs).items())))


def self_check():
    ok = {"user_content": "What is a good name for a cat?", "system_reasoning_effort": "medium",
          "assistant_content": "Milo.", "assistant_thinking": "Short answer."}
    assert usable("wildchat", ok) and usable("ultrachat", ok)
    assert not usable("wildchat", {**ok, "user_content": "write to me at a.b@example.com please"})
    assert not usable("wildchat", {**ok, "user_content": "قانون الاحوال الشخصيه المصري في الطلاق"})
    assert usable("oasst1", {**ok, "user_content": "قانون الاحوال الشخصيه المصري في الطلاق"})   # only WildChat filtered
    assert not usable("ultrachat", {**ok, "assistant_content": ""})
    assert abs(sum(s for _, s in GEN_SOURCES.values()) - 1) < 1e-9 and abs(sum(EFFORT_SHARES.values()) - 1) < 1e-9
    t = v5_card()
    assert "SFT mix v4" not in t and "WildChat-1M" in t and "{low}" in t
    print("self-check ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", nargs="?", choices=("build", "mix"))
    ap.add_argument("--push", action="store_true", help="mix: upload to Hugging Face (default: dry run)")
    ap.add_argument("--self-check", action="store_true")
    a = ap.parse_args()
    if a.self_check:
        return self_check()
    if a.step == "build":
        general_v5(random.Random(SEED))
    if a.step == "mix":
        mix(a.push)


if __name__ == "__main__":
    main()

"""Near-duplicate check: does any eval/test (or fresh) description copy a training description?

For each description in --against, find the most similar training description by Jaccard similarity of
8-word shingles (every run of 8 consecutive lowercased words). Exact duplicates are caught by a hash of the
normalised text. Exits 1 if any pair reaches --threshold, so it can gate a release.

    uv run python Examiner/dedup.py                       # train vs eval and test
    uv run python Examiner/dedup.py --against Datasets/Dataset_B_fresh/cases.jsonl
"""
import argparse, hashlib, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Datasets" / "Dataset_B" / "data"
N = 8


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def shingles(text):
    w = words(text)
    return {" ".join(w[i:i + N]) for i in range(max(1, len(w) - N + 1))}


def read(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def nearest(train, others):
    """For each case in others: (case_id, best train case_id, Jaccard). Uses an inverted index, not all pairs."""
    sets = [shingles(c["description"]) for c in train]
    index = defaultdict(list)
    for j, s in enumerate(sets):
        for sh in s:
            index[sh].append(j)
    out = []
    for c in others:
        s = shingles(c["description"])
        common = Counter(j for sh in s for j in index.get(sh, ()))
        best = max(((n / (len(s) + len(sets[j]) - n), j) for j, n in common.items()), default=(0.0, None))
        out.append((c["case_id"], train[best[1]]["case_id"] if best[1] is not None else "-", best[0]))
    return out


def check():
    """A lightly edited copy of a document must be found; an unrelated one must not."""
    base = " ".join(f"w{i}" for i in range(400))
    edited = base.replace("w100 ", "x ").replace("w300 ", "y ")
    got = nearest([{"case_id": "a", "description": base}],
                  [{"case_id": "b", "description": edited}, {"case_id": "c", "description": "nothing alike here at all"}])
    assert got[0][2] > 0.9 and got[1][2] == 0, got


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default=str(DATA / "train.jsonl"))
    ap.add_argument("--against", nargs="+", default=[str(DATA / "eval.jsonl"), str(DATA / "test.jsonl")])
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--top", type=int, default=5)
    a = ap.parse_args()
    check()
    train = read(a.train)
    norm = lambda c: hashlib.sha256(" ".join(words(c["description"])).encode()).hexdigest()
    train_hash = {norm(c): c["case_id"] for c in train}
    bad = False
    for path in a.against:
        others = read(path)
        if not others:
            print(f"{Path(path).name}: empty, skipped")
            continue
        exact = [(c["case_id"], train_hash[norm(c)]) for c in others if norm(c) in train_hash]
        res = sorted(nearest(train, others), key=lambda r: -r[2])
        sims = sorted(r[2] for r in res)
        hits = [r for r in res if r[2] >= a.threshold]
        print(f"{Path(path).name}: {len(others)} cases vs {len(train)} train | exact duplicates {len(exact)} | "
              f"max {sims[-1]:.3f}  median {sims[len(sims) // 2]:.3f} | >= {a.threshold}: {len(hits)}")
        for cid, tid, j in res[:a.top]:
            print(f"   {cid}  ~ {tid}  {j:.3f}")
        bad |= bool(exact or hits)
    print("FAIL: near-duplicates found" if bad else "OK: no exact or near-duplicates")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

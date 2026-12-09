"""Label-noise ceiling: how well does a careful human agree with the gold labels?

Dataset B's gold labels come from rules, not from reading the text, so some are wrong (see its card, "Limits").
No model can be scored above the agreement a careful human reaches, so we measure that ceiling once.

    uv run python Examiner/audit.py sheet --n 10      # writes Examiner/audit/sheet.csv + one .txt per description
    (a human reads each description and fills the human_status column; gold is not shown)
    uv run python Examiner/audit.py score             # agreement and Examiner status score of the human vs gold

Rows the Examiner does not score (not_assessable requirements and the skip lists) are left out.
"""
import argparse, csv, json, random, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import examiner as ex

OUT = ex.HERE / "audit"
COLS = ["case_id", "requirement_id", "article", "ref", "requirement", "applies_when", "human_status", "note"]
CHOICES = ("met", "gap", "insufficient_information", "not_applicable")


def sheet(cases, n, seed):
    picked = sorted(random.Random(seed).sample(cases, n), key=lambda c: c["case_id"])
    OUT.mkdir(exist_ok=True)
    with (OUT / "sheet.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        for c in picked:
            (OUT / f"{c['case_id']}.txt").write_text(c["description"], encoding="utf-8")
            for i in ex.scored_ids(c):
                r = ex.REQ[i]
                w.writerow({"case_id": c["case_id"], "requirement_id": i, "article": r["article"], "ref": r["ref"],
                            "requirement": r["requirement"], "applies_when": r.get("applies_when") or "",
                            "human_status": "", "note": ""})
    print(f"{OUT / 'sheet.csv'}: {n} cases, fill human_status with one of {', '.join(CHOICES)}")


def agreement(cases, labels):
    """labels: {(case_id, rid): status}. Returns the summary dict."""
    by_id = {c["case_id"]: c for c in cases}
    pairs = [(by_id[c]["gold"][i], s) for (c, i), s in labels.items()]
    bad = {s for _, s in pairs} - set(CHOICES)
    if bad:
        sys.exit(f"unknown human_status values: {bad}")
    return {"cases": len({c for c, _ in labels}), "labels": len(pairs),
            "agreement": round(sum(g == s for g, s in pairs) / len(pairs), 4),
            "status_score_ceiling": round(ex.status_score(pairs), 4),
            "disagreements": dict(Counter(f"{g} -> {s}" for g, s in pairs if g != s).most_common())}


def score(cases):
    with (OUT / "sheet.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    labels = {(r["case_id"], r["requirement_id"]): r["human_status"].strip() for r in rows if r["human_status"].strip()}
    if not labels:
        sys.exit("no human_status filled in yet")
    result = agreement(cases, labels)
    (OUT / "audit.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


def self_test(cases):
    c = cases[0]
    gold = {(c["case_id"], i): c["gold"][i] for i in ex.scored_ids(c)}
    assert agreement(cases, gold)["status_score_ceiling"] == 1.0
    flip = {k: ("gap" if v == "met" else v) for k, v in gold.items()}
    assert agreement(cases, flip)["agreement"] < 1 or "met" not in gold.values()
    print("audit self-test passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("sheet", "score", "self-test"))
    ap.add_argument("--cases", default=str(ex.DATASETS / "Dataset_B" / "data" / "test.jsonl"))
    ap.add_argument("--n", type=int, default=10, help="cases to label (about 20 rows each)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cases = ex.read_jsonl(a.cases)
    if a.action == "sheet":
        if (OUT / "sheet.csv").exists():
            sys.exit(f"{OUT / 'sheet.csv'} exists; it may hold labels. Move it away first.")
        sheet(cases, a.n, a.seed)
    else:
        (score if a.action == "score" else self_test)(cases)


if __name__ == "__main__":
    main()

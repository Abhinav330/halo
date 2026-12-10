"""What --recount_summary changes, measured on the saved test runs (no calls).

For each reply it compares the model's raw reply (raw_output, or output when the step left it alone) with the
recounted one, and checks that only the summary key changed, that no score went down, and why each raw report
was invalid. Run from competition/:
    uv run python Benchmarking/recount_check.py
"""
import json, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Examiner"))
import examiner as ex

RUNS = {"base": "base-test-t0.3-low", "charlie": "sft-v5c-checkpoint-300-t0.3-low"}
HERE = Path(__file__).resolve().parent


def load(text):
    m = ex.FENCE.match(text)
    return json.loads(m.group(1) if m else text)


def check(prefix, cases):
    t = dict(replies=0, recounted=0, other_keys_changed=0, scores_lowered=0, raw_valid=0, recount_valid=0,
             raw_invalid=0, raw_invalid_summary_only=0, rescued=0)
    off = []
    for seed in range(3):
        for rec in ex.read_jsonl(HERE / f"{prefix}-s{seed}" / "outputs.jsonl"):
            case, raw = cases[rec["case_id"]], rec.get("raw_output", rec["output"])
            a, b = ex.score(case, raw), ex.score(case, rec["output"])
            t["replies"] += 1
            t["raw_valid"] += a["valid"]
            t["recount_valid"] += b["valid"]
            t["scores_lowered"] += b["score"] < a["score"]
            if "raw_output" in rec:
                t["recounted"] += 1
                r0, r1 = load(raw), load(rec["output"])
                t["other_keys_changed"] += {k: v for k, v in r0.items() if k != "summary"} != \
                                           {k: v for k, v in r1.items() if k != "summary"}
                if isinstance(r0.get("summary"), dict):
                    off.append(sum(abs(r0["summary"].get(s, 0) - r1["summary"][s]) for s in ex.STATUSES))
            if not a["valid"]:
                t["raw_invalid"] += 1
                if (a.get("reason") or "").startswith("summary"):
                    t["raw_invalid_summary_only"] += 1
                    t["rescued"] += b["valid"]
    t["median_summary_off_by"] = statistics.median(off) if off else None
    return t


def main():
    cases = {c["case_id"]: c for c in ex.read_jsonl(ex.DATASETS / "Dataset_B" / "data" / "test.jsonl")}
    for side, prefix in RUNS.items():
        print(side, json.dumps(check(prefix, cases)))


if __name__ == "__main__":
    main()

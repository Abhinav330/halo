"""Build Dataset C, the SFT rows: teacher thinking (harmony analysis channel) and its JSON report. Two strategies:

    uv run python Datasets/Dataset_C/build.py --strategy plain     # free: reads the saved runs, calls nothing
    uv run python Datasets/Dataset_C/build.py --strategy clear
    uv run python Datasets/Dataset_C/build.py --self-test          # free, both strategies

--strategy plain (the lead's idea): the teacher got exactly the student's prompt; the row's `thinking` is DeepSeek's own
  reasoning (about 7k tokens). Train: Benchmarking/dsC-train-* (run_eval.py without --teacher_prompt, any number of
  answers per case). Eval: Benchmarking/deepseek-V41-Flash-1017-eval; test: deepseek-V41-Flash-1017.
--strategy clear (the teammate's idea, DECISION_LOG §13): the teacher got the student's prompt plus the `clear63` lines of
  prompt_test.py and wrote a short analysis, ===REPORT===, then the JSON; the row's `thinking` is that analysis and
  DeepSeek's private reasoning is dropped. An answer whose analysis and report give different statuses is unusable
  (pick.read). Train: dsC-c63-train (one answer per case) and dsC-c63-retry-* (one more answer for the cases this script
  lists in data/clear/retry_cases.jsonl, up to TRIES answers per case). Eval: dsC-c63-eval; test: dsC-c63-test. All made with run_eval.py --teacher_prompt clear63.

Both: every row's prompt is the student's own (ex.prompt). An answer is unusable if it was cut off, has no thinking or is
not a valid report. Code writes the summary counts and repairs quotes off only by quote marks, dashes or "...". The
picked answer passes every evidence rule and has the fewest statuses that differ from the gold, then the fewest
completion tokens. It is kept if at most MAX_WRONG statuses differ and no real gap
is called met. The eval and test splits are every usable answer of the teacher run on Dataset B's eval and test split,
without the gold filter. Training uses eval for eval_loss and early stopping (HF config `sft`); test is never trained on.
Outputs in data/<strategy>/: train.jsonl, eval.jsonl, test.jsonl (Halo rows: messages + reasoning_effort), clear:
retry_cases.jsonl.
"""
import argparse, json, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "Examiner"))
import examiner as ex
import pick as pk
import prompt_test as pt

RUNS = ex.HERE.parent / "Benchmarking"
TRAIN = ex.DATASETS / "Dataset_B" / "data" / "train.jsonl"
EVAL = ex.DATASETS / "Dataset_B" / "data" / "eval.jsonl"
TEST = ex.DATASETS / "Dataset_B" / "data" / "test.jsonl"
STRATEGIES = {"plain": {"train": ["dsC-train-*"], "eval": "deepseek-V41-Flash-1017-eval", "test": "deepseek-V41-Flash-1017",
                        "retry": None},
              "clear": {"train": ["dsC-c63-train*", "dsC-c63-retry-*"], "eval": "dsC-c63-eval", "test": "dsC-c63-test",
                        "retry": "dsC-c63-retry-<n>"}}
MAX_WRONG = 3                     # at most 3 statuses differ from the gold (user, 4 Dec: was 2, the teammate's §13 rule)
EFFORT = "low"                    # the teacher's setting; the SFT YAML reads it via reasoning_effort_field
TRIES = 3                         # answers per case at most: first run + 2 retries (user, 4 Dec); more would keep lucky answers
ART6_3 = "narrow procedural task"  # every Art. 6(3) case says this (make_cases.py): 50 train, 4 eval, 2 test


def read(case, o, strategy, name="run"):
    """One answer as {report, thinking, wrong, rules_ok, tokens}, or None if it cannot be a training row."""
    thinking = o.get("analysis" if strategy == "clear" else "reasoning", "").strip()
    if o.get("finish_reason") == "length" or not thinking:
        return None
    if strategy == "clear":
        a = pk.read(case, {"rep": name, "output": f"{thinking}\n{pt.MARK}\n{o['output']}",
                           "reasoning": o.get("reasoning", ""), "usage": o.get("usage") or {}})
        report = a and a["report"]
    else:
        report, _ = ex.parse(o["output"])
        if report is not None:
            text_in = ex.squash(case["description"])
            for f in report["findings"]:
                f["evidence"] = pk.exact_quote(f["evidence"], text_in)
            report["summary"] = {s: sum(f["status"] == s for f in report["findings"]) for s in ex.STATUSES}
    if not report:
        return None
    s = ex.score(case, json.dumps(report))
    if not s["valid"]:
        return None
    status = {f["requirement_id"]: f["status"] for f in report["findings"]}
    return {"report": report, "thinking": thinking, "rules_ok": s["rules"] == 1,
            "wrong": [i for i in ex.scored_ids(case) if status[i] != case["gold"][i]],
            "gap_met": [i for i in ex.scored_ids(case) if case["gold"][i] == "gap" and status[i] == "met"],
            "tokens": (o.get("usage") or {}).get("completion_tokens") or 0}


def pick(case, answers, strategy):
    """The best usable answer of one case, or None. answers: [(run name, output row)]."""
    ok = [(name, a) for name, o in answers if (a := read(case, o, strategy, name))]
    if not ok:
        return None
    name, a = min(ok, key=lambda x: (not x[1]["rules_ok"], bool(x[1]["gap_met"]), len(x[1]["wrong"]), x[1]["tokens"]))
    # a real gap called met (false assurance) is never taught (user, 4 Dec)
    return {**a, "run": name, "keep": a["rules_ok"] and len(a["wrong"]) <= MAX_WRONG and not a["gap_met"]}


def stuck(case, answers):
    """True if 3+ usable answers all give the same non-gold status for some requirement: another try would repeat it
    (the gold may be wrong there, DECISION_LOG 4 Dec). answers: [(strategy, [(run name, output row)])]."""
    a = [x for st, ans in answers for n, o in ans if (x := read(case, o, st, n))]
    st = [{f["requirement_id"]: f["status"] for f in x["report"]["findings"]} for x in a]
    return len(a) >= 3 and any(len({s[i] for s in st}) == 1 and st[0][i] != case["gold"][i] for i in ex.scored_ids(case))


def row(case, a, split):
    return {"messages": [*ex.prompt(case), {"role": "assistant", "content": json.dumps(a["report"], ensure_ascii=False),
                                             "thinking": a["thinking"]}],
            "reasoning_effort": EFFORT, "case_id": case["case_id"], "kind": case["kind"], "split": split,
            "source_run": a["run"], "wrong_vs_gold": a["wrong"]}


def runs(patterns):
    """{case_id: [(run name, output row)]} over the run folders matching patterns."""
    by = {}
    for d in sorted({d for p in patterns for d in RUNS.glob(p)}):
        if (d / "outputs.jsonl").exists():
            for o in ex.read_jsonl(d / "outputs.jsonl"):
                by.setdefault(o["case_id"], []).append((d.name, o))
    return by


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def gate(cases, picked):
    """The teammate's go/no-go numbers (§13), over the cases run so far."""
    keep = [c for c in cases if picked[c["case_id"]] and picked[c["case_id"]]["keep"]]
    six = [c for c in cases if ART6_3 in c["description"]]
    status = {c["case_id"]: {f["requirement_id"]: f["status"] for f in picked[c["case_id"]]["report"]["findings"]}
              for c in cases if picked[c["case_id"]]}
    gaps = [(c, i) for c in cases if picked[c["case_id"]] for i in ex.scored_ids(c) if c["gold"][i] == "gap"]
    gap_met = sum(status[c["case_id"]][i] == "met" for c, i in gaps)
    return {"kept": (len(keep), len(cases)), "art6_3": (sum(c in keep for c in six), len(six)), "gap_met": (gap_met, len(gaps))}


def build(strategy):
    cfg, out = STRATEGIES[strategy], HERE / "data" / strategy
    by, train = runs(cfg["train"]), ex.read_jsonl(TRAIN)
    if not by:
        sys.exit(f"no {RUNS}/{cfg['train'][0]}/outputs.jsonl yet: run the teacher first")
    tried = [c for c in train if c["case_id"] in by]
    picked = {c["case_id"]: pick(c, by[c["case_id"]], strategy) for c in tried}
    kept = [row(c, picked[c["case_id"]], "train") for c in tried if picked[c["case_id"]] and picked[c["case_id"]]["keep"]]
    write(out / "train.jsonl", kept)
    p = [x for x in picked.values() if x]
    print(f"[{strategy}] train cases run {len(tried)} of {len(train)}: usable {len(p)}, kept {len(kept)} (<= {MAX_WRONG} "
          f"wrong and every evidence rule), dropped {len(p) - len(kept)}, no usable answer {len(tried) - len(p)}")
    print(f"wrong statuses per picked answer: {dict(sorted(Counter(len(x['wrong']) for x in p).items()))}; "
          f"source runs of kept rows: {dict(Counter(r['source_run'] for r in kept))}")
    g = gate(tried, picked)
    print(f"gate (DECISION_LOG 13): kept {g['kept'][0]}/{g['kept'][1]} (need >= 60%), "
          f"Art. 6(3) kept {g['art6_3'][0]}/{g['art6_3'][1]} (need >= half), "
          f"real gaps called met {g['gap_met'][0]}/{g['gap_met'][1]} (need <= 5%)")
    if cfg["retry"]:
        plain = runs(STRATEGIES["plain"]["train"])
        retry = [c for c in tried if not (picked[c["case_id"]] and picked[c["case_id"]]["keep"]) and len(by[c["case_id"]]) < TRIES
                 and not stuck(c, [("clear", by[c["case_id"]]), ("plain", plain.get(c["case_id"], []))])]
        write(out / "retry_cases.jsonl", retry)
        print(f"retry: {len(retry)} failed cases with fewer than {TRIES} answers and not stuck -> {out / 'retry_cases.jsonl'} (run as {cfg['retry']})")
    for split, cases in (("eval", EVAL), ("test", TEST)):   # Dataset B's own splits, same names (user, 4 Dec)
        run = RUNS / cfg[split]
        if not (run / "outputs.jsonl").exists():
            print(f"{split} split skipped: no {run}/outputs.jsonl yet")
            continue
        cs = {c["case_id"]: c for c in ex.read_jsonl(cases)}
        rows = [row(cs[o["case_id"]], {**a, "run": run.name}, split)
                for o in ex.read_jsonl(run / "outputs.jsonl") if o["case_id"] in cs and (a := read(cs[o["case_id"]], o, strategy))]
        write(out / f"{split}.jsonl", sorted(rows, key=lambda r: r["case_id"]))
        print(f"{split}: {len(rows)} of {len(cs)} usable")
    print(f"written to {out}")


def self_test():
    case = next(c for c in ex.read_jsonl(TRAIN) if sum(c["gold"][i] == "met" for i in ex.scored_ids(c)) >= 4
                and any(c["gold"][i] == "gap" for i in ex.scored_ids(c)))
    met = [i for i in ex.scored_ids(case) if case["gold"][i] == "met"]
    gap = next(i for i in ex.scored_ids(case) if case["gold"][i] == "gap")

    def out(bad, cut=False, toks=10, lie=None, to="insufficient_information"):
        r = ex.gold_report(case)
        for f in r["findings"]:
            if f["requirement_id"] in bad:
                f.update(status=to, evidence="" if to == "insufficient_information" else f["evidence"])
        r["summary"] = dict.fromkeys(r["summary"], 999)  # stale counts: code rewrites them
        analysis = "Facts.\n" + "\n".join(f"{f['requirement_id']} | why | {'met' if f['requirement_id'] == lie else f['status']}"
                                          for f in r["findings"])
        return {"case_id": case["case_id"], "output": json.dumps(r), "analysis": analysis, "reasoning": "private",
                "finish_reason": "length" if cut else "stop", "usage": {"completion_tokens": toks}}

    for st in STRATEGIES:
        a = pick(case, [("r1", out(met[:3])), ("r2", out(met[:1], toks=50)), ("r3", out([], cut=True))], st)
        assert a["run"] == "r2" and a["wrong"] == met[:1] and a["keep"] and a["report"]["summary"]["met"] < 999, a
        assert pick(case, [("r1", out(met[:MAX_WRONG + 1]))], st)["keep"] is False
        assert pick(case, [("r1", out(met[:MAX_WRONG]))], st)["keep"]
        assert pick(case, [("r1", {**out([]), "output": "no json"})], st) is None
        assert pick(case, [("r1", out(met[:1], toks=5)), ("r2", out(met[:1], toks=9))], st)["run"] == "r1"
        assert not pick(case, [("r1", out([gap], to="met"))], st)["keep"]           # one wrong, but a gap called met
        assert pick(case, [("r1", out([gap], to="met")), ("r2", out(met[:2], toks=99))], st)["run"] == "r2"
        g = gate([case], {case["case_id"]: pick(case, [("r1", out([gap], to="met"))], st)})
        assert g["gap_met"] == (1, sum(case["gold"][i] == "gap" for i in ex.scored_ids(case))), g
    same = [("r1", out([gap], to="met")), ("r2", out([gap], to="met")), ("r3", out([gap], to="met"))]
    assert stuck(case, [("clear", same)]) and not stuck(case, [("clear", same[:2])])
    assert not stuck(case, [("clear", same[:2] + [("r3", out([]))])]) and not stuck(case, [("clear", [("r1", out([]))] * 3)])
    r = row(case, pick(case, [("r1", out([]))], "clear"), "train")
    assert r["messages"][-1]["thinking"].startswith("Facts.") and r["messages"][:2] == ex.prompt(case)
    assert row(case, pick(case, [("r1", out([]))], "plain"), "train")["messages"][-1]["thinking"] == "private"
    assert pick(case, [("r1", out([], lie=gap))], "clear") is None                 # analysis and report disagree
    assert pick(case, [("r1", out([], lie=gap))], "plain")["keep"]                  # plain has no analysis to check
    assert pick(case, [("r1", {**out([]), "analysis": ""})], "clear") is None
    assert pick(case, [("r1", {**out([]), "reasoning": ""})], "plain") is None
    print("build self-test passed (plain and clear)")


def main():
    global MAX_WRONG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strategy", choices=STRATEGIES, help="plain: raw reasoning; clear: the teammate's short analysis")
    ap.add_argument("--max-wrong", type=int, default=MAX_WRONG, help="most statuses a kept row may get wrong")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    MAX_WRONG = a.max_wrong
    if a.self_test:
        return self_test()
    if not a.strategy:
        ap.error("give --strategy plain or --strategy clear")
    build(a.strategy)


if __name__ == "__main__":
    main()

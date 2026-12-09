"""Build one training example per case from two DeepSeek answers (the `detailed` prompt). Training cases only: it uses the gold.

DeepSeek never sees the gold. Three versions are compared on 20 new train cases:
    first    the first answer as it is
    better   the answer with more statuses that match the gold, as it is
    swapped  the better answer, where a line with a wrong status is replaced by the other answer's line if that one is right
In all three, code repairs joined quotes and writes the summary counts. Rules fixed before the run: a case is kept if its
report is valid, every evidence rule holds, at most MAX_UNMATCHED statuses are wrong and at most MAX_SWAPS lines were swapped.

    uv run python Datasets/Dataset_C/pick.py --self-test    # free
    uv run python Datasets/Dataset_C/pick.py                # paid (Nebius): 40 calls, about $0.45; a re-run is free

    uv run python Datasets/Dataset_C/pick.py --clear        # paid: the `clear` prompt once on the same cases, about $0.27
    uv run python Datasets/Dataset_C/pick.py --confirm      # paid: `detailed` and `clear` once on 20 other cases, about $0.60

--confirm is the fair test of `clear`, which was written after reading the mistakes on the first 20 cases. Both prompts get
32,000 tokens instead of 16,000. Fixed before the run: `clear` wins if, on the cases where both answers are usable, it has
more right lines (95% interval above 0) and no more shortfalls called met, and if it keeps at least as many cases.

Answers go to pick_answers.jsonl (--confirm: confirm_answers.jsonl), the examples to pick.jsonl.
"""
import json, random, re, statistics as st, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "Examiner"))
import correct
import examiner as ex
import llm
import prompt_test as pt

MAX_UNMATCHED, MAX_SWAPS = 2, 3
MAX_WORDS = 50            # of one analysis line, as in correct.patch
MIX = {"normal": 14, "clean": 2, "trap_biometric": 2, "trap_planned": 1, "trap_subtle": 1}     # the shares of the train split


PLAIN = str.maketrans("‘’“”‐‑–—", "''\"\"----")     # one character for one, so positions stay the same


def exact_quote(evidence, text_in):
    """The quote itself if it is exact, else the same words with the text's own quote marks and dashes, else its longest
    exact piece between "...", else the quote unchanged."""
    ev = ex.squash(evidence)
    if ev in text_in:
        return ev
    at = text_in.translate(PLAIN).find(ev.translate(PLAIN))
    if at >= 0:
        return text_in[at:at + len(ev)]
    pieces = [p.strip(" \"'“”") for p in re.split(r"\.\.\.|…", ev)]
    good = [p for p in pieces if p in text_in and len(p.split()) >= ex.MIN_QUOTE_WORDS]
    return max(good, key=len) if good else evidence


def new_cases(train, skip=()):
    """The first cases of each kind that the prompt tests did not use and that are not in skip."""
    used = {c["case_id"] for c in [*pt.pick(train), *skip]}
    return [c for kind, n in MIX.items() for c in [c for c in train if c["kind"] == kind and c["case_id"] not in used][:n]]


def read(case, row):
    """One answer as {rep, analysis, report, lines}, or None if it cannot be used as a whole."""
    analysis, _, text = pt.split(row)
    report, _ = ex.parse(text)
    try:
        report["summary"] = correct.counts(report["findings"])
    except (TypeError, KeyError):
        return None
    if not ex.score(case, json.dumps(report))["valid"]:
        return None
    own = {}
    for line in analysis.splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) == 3 and parts[0] in ex.REQ:
            own[parts[0]] = parts[1:]
    text_in, lines = ex.squash(case["description"]), {}
    for f in report["findings"]:
        why, status = own.get(f["requirement_id"], ("", ""))
        if status != f["status"]:            # the analysis must say what the report says
            return None
        f["evidence"] = exact_quote(f["evidence"], text_in)
        lines[f["requirement_id"]] = {**f, "analysis": why, "supported": True}
    return {"rep": row["rep"], "analysis": analysis, "report": report, "lines": lines}


def wrong(case, answer):
    return [i for i in ex.scored_ids(case) if answer["lines"][i]["status"] != case["gold"][i]]


def usable(line, gold, text_in):
    return (line["status"] == gold and line["analysis"] and len(line["analysis"].split()) <= MAX_WORDS
            and not ex.rule_failures(line, text_in, Counter()))


def build(case, base, other=None):
    """The example made from base; with other, its right lines replace the wrong ones of base."""
    text_in = ex.squash(case["description"])
    new = {i: other["lines"][i] for i in wrong(case, base) if usable(other["lines"][i], case["gold"][i], text_in)} if other else {}
    analysis, report, problems = correct.patch(case, base["analysis"], base["report"], new)
    s = ex.score(case, json.dumps(report))
    unmatched = [i for i in wrong(case, base) if i not in new]
    return {"case_id": case["case_id"], "kind": case["kind"], "base": base["rep"], "swapped": {i: base["lines"][i] for i in new},
            "unmatched": unmatched, "problems": problems, "score": s["score"], "rules": s.get("rules"),
            "right": len(ex.scored_ids(case)) - len(unmatched), "lines": len(ex.scored_ids(case)),
            "keep": s["valid"] and s["rules"] == 1 and not problems and len(unmatched) <= MAX_UNMATCHED and len(new) <= MAX_SWAPS,
            "analysis": analysis, "output": json.dumps(report, ensure_ascii=False)}


def versions(case, rows):
    """The three examples of one case; None where no answer can be used."""
    answers = [read(case, r) for r in sorted(rows, key=lambda r: r["rep"])]
    good = sorted([a for a in answers if a], key=lambda a: len(wrong(case, a)))
    return {"first": build(case, answers[0]) if answers[0] else None, "better": build(case, good[0]) if good else None,
            "swapped": build(case, *good[:2]) if good else None}


def compare(cases, runs):
    """One table row per run ({name: {case_id: row}}): the first answer as it is, scored line by line against the gold."""
    print(f"\n{'run':<12}{'usable':>7}{'right lines':>13}{'':>7}{'silent':>9}{'shortfall':>11}{'covered':>9}{'not appl.':>11}{'gap->met':>10}"
          f"{'silent->gap':>13}{'score':>7}{'kept':>6}{'reasoning':>11}")
    for name, rows in runs.items():
        by, mistakes, made, score = Counter(), Counter(), [], 0
        for c in cases:
            a = read(c, rows[c["case_id"]])
            if not a:
                continue
            made.append(build(c, a))
            for i in ex.scored_ids(c):
                g, p, b = c["gold"][i], a["lines"][i]["status"], c["brief"].get(i)
                by[b, "n"] += 1
                by[b, "right"] += g == p
                mistakes[b, p] += 1
        right, n = sum(r["right"] for r in made), sum(r["lines"] for r in made)
        part = lambda b: f"{by[b, 'right']}/{by[b, 'n']}"
        print(f"{name:<12}{len(made):>7}{f'{right}/{n}':>13}{right / n:>7.1%}{part('silent'):>9}{part('shortfall'):>11}{part('covered'):>9}"
              f"{part('not_applicable'):>11}{mistakes['shortfall', 'met']:>10}{mistakes['silent', 'gap']:>13}"
              f"{sum(r['score'] for r in made) / len(cases):>7.3f}{sum(r['keep'] for r in made):>6}"
              f"{st.mean(pt.split(r)[1] for r in rows.values()):>11.0f}")
    read_all = {n: {c["case_id"]: read(c, rows[c["case_id"]]) for c in cases} for n, rows in runs.items()}
    common = [c for c in cases if all(a[c["case_id"]] for a in read_all.values())]
    print(f"\non the {len(common)} cases usable in every run ({sum(len(ex.scored_ids(c)) for c in common)} lines):")
    right = {n: [len(ex.scored_ids(c)) - len(wrong(c, a[c["case_id"]])) for c in common] for n, a in read_all.items()}
    for n, a in read_all.items():
        bad = Counter((c["brief"].get(i), a[c["case_id"]]["lines"][i]["status"]) for c in common for i in wrong(c, a[c["case_id"]]))
        print(f"  {n:<12}right {sum(right[n]):>4}  shortfall called met {bad['shortfall', 'met']:>3}  silent called gap {bad['silent', 'gap']:>3}")
    *_, last = right
    for n in right:
        if n != last and common:
            d, rnd = [x - y for x, y in zip(right[last], right[n])], random.Random(0)
            b = sorted(sum(rnd.choices(d, k=len(d))) for _ in range(5000))
            print(f"  {last} minus {n}: {sum(d):+d} right lines (95% {b[125]:+d} to {b[4874]:+d})")
    print("score counts an unusable answer as 0; reasoning = average tokens the student would learn")


def self_test(case):
    text_in = ex.squash(case["description"])
    words = text_in.split()
    a, b = " ".join(words[:6]), " ".join(words[20:30])
    assert exact_quote(f"{a} ... {b}", text_in) == b and exact_quote(a, text_in) == a and exact_quote("not there at all", text_in) == "not there at all"
    assert exact_quote("the city's \"log\" - kept", "In the city’s “log” – kept here") == "the city’s “log” – kept"

    met = [i for i in ex.scored_ids(case) if case["gold"][i] == "met"]

    def row(rep, bad, said=None):
        r = ex.gold_report(case)
        for f in r["findings"]:
            if f["requirement_id"] in bad:
                f.update(status="insufficient_information", evidence="")
        lines = "\n".join(f"{f['requirement_id']} | from {rep} | {said or f['status']}" for f in r["findings"])
        return {"rep": rep, "reasoning": "", "output": f"facts\n{lines}\nmet: 99\n{pt.MARK}\n{json.dumps(r)}",      # r has stale counts
                "usage": {"completion_tokens": 9, "completion_tokens_details": {"reasoning_tokens": 3}}}

    v = versions(case, [row(1, met[1:3]), row(0, met[:4])])
    assert [v[k]["right"] - v[k]["lines"] for k in v] == [-4, -2, -2] and [v[k]["keep"] for k in v] == [False, True, True], v
    v = versions(case, [row(0, met[:2]), row(1, met[1:4])])
    s = v["swapped"]
    assert list(s["swapped"]) == [met[0]] and s["unmatched"] == [met[1]] and s["base"] == 0 and s["score"] > v["better"]["score"]
    assert f"{met[0]} | from 1 | met" in s["analysis"] and f"{met[1]} | from 0 | insufficient_information" in s["analysis"] and "99" not in s["analysis"]
    assert read(case, row(0, [], said="gap")) is None and read(case, {**row(0, []), "output": "no report"}) is None
    v = versions(case, [row(0, [], said="gap"), row(1, [])])
    assert v["first"] is None and v["better"]["score"] == 1.0 == v["swapped"]["score"]
    compare([case], {"a": {case["case_id"]: row(0, met[:2])}, "b": {case["case_id"]: row(0, met[:1])}})
    print("self-test passed")


def main():
    train = ex.read_jsonl(ex.DATASETS / "Dataset_B" / "data" / "train.jsonl")
    cases = new_cases(train)
    assert len(cases) == sum(MIX.values())
    if "--self-test" in sys.argv:
        return self_test(cases[0])
    llm.keep_alive()
    if "--confirm" in sys.argv:
        fresh = new_cases(train, skip=cases)
        assert len(fresh) == len(cases) and not {c["case_id"] for c in fresh} & {c["case_id"] for c in cases}
        pt.SAMPLING["max_tokens"], pt.TIMEOUT = 32000, 900
        pt.PROMPTS = {n: pt.PROMPTS[n] for n in ("detailed", "clear")}
        rows = pt.run(fresh, 1, HERE / "confirm_answers.jsonl", llm.key("NEBIUS_API_KEY"))
        pt.report(fresh, rows)
        return compare(fresh, {n: {r["case_id"]: r for r in rows if r["prompt"] == n} for n in pt.PROMPTS})
    if "--clear" in sys.argv:
        old = [r for r in ex.read_jsonl(HERE / "pick_answers.jsonl") if r["prompt"] == "detailed"]
        pt.PROMPTS = {"clear": pt.PROMPTS["clear"]}
        new = pt.run(cases, 1, HERE / "pick_answers.jsonl", llm.key("NEBIUS_API_KEY"))
        pt.report(cases, new)
        return compare(cases, {**{f"detailed {k + 1}": {r["case_id"]: r for r in old if r["rep"] == k} for k in (0, 1)},
                               "clear": {r["case_id"]: r for r in new}})
    pt.PROMPTS = {"detailed": pt.PROMPTS["detailed"]}
    rows = pt.run(cases, 2, HERE / "pick_answers.jsonl", llm.key("NEBIUS_API_KEY"))
    pt.report(cases, rows)
    out = {c["case_id"]: versions(c, [r for r in rows if r["case_id"] == c["case_id"]]) for c in cases}
    print(f"\n{'version':<9}{'usable':>7}{'right lines':>14}{'score':>7}{'kept':>6}{'right in kept':>15}{'swaps in kept':>15}")
    for name in ("first", "better", "swapped"):
        ok = [v[name] for v in out.values() if v[name]]
        kept = [r for r in ok if r["keep"]]
        part = lambda rs: f"{sum(r['right'] for r in rs)}/{sum(r['lines'] for r in rs)}"
        print(f"{name:<9}{len(ok):>7}{part(ok):>14}{st.mean(r['score'] for r in ok):>7.3f}{len(kept):>6}{part(kept):>15}{sum(len(r['swapped']) for r in kept):>15}")
    print()
    for c, v in out.items():
        print(c, cases[[x["case_id"] for x in cases].index(c)]["kind"], {n: (f"{r['right']}/{r['lines']}", "keep" if r["keep"] else "drop", f"rules {r['rules']:.2f}") if r else None
                                                                         for n, r in v.items()}, "swapped", list(v["swapped"]["swapped"]) if v["swapped"] else None)
    (HERE / "pick.jsonl").write_text("".join(json.dumps({"version": n, **r}, ensure_ascii=False) + "\n" for v in out.values()
                                             for n, r in v.items() if r), encoding="utf-8")


if __name__ == "__main__":
    main()

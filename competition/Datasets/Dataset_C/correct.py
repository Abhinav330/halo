"""Second try for the teacher's wrong lines. Training cases only: the teacher sees the gold status, so never use this on
eval or test cases.

For every line whose status differs from the gold status, the teacher either writes the line again for the gold status
or says that the description does not support it. Code then puts the new lines into the analysis and the report and
checks them with the Examiner's rules. A case with a disputed or broken line is not kept; the labels are never changed.

    uv run python Datasets/Dataset_C/correct.py --self-test    # free, no calls
    uv run python Datasets/Dataset_C/correct.py                # paid (Nebius): one call per case of prompt_test.jsonl

Reads the "detailed" replies in prompt_test.jsonl and writes correct.jsonl. A re-run makes only the missing calls.
"""
import argparse, json, re, sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "Examiner"))
import examiner as ex
import llm
import prompt_test as pt

FIELDS = ("analysis", "evidence", "rationale", "remediation")
LEAK = re.compile(r"answer key|\bthe key\b|proposed status|earlier (line|answer|status)|previous(ly)? (line|answer|status)|"
                  r"corrected|second look", re.I)        # the student has no key, so its reasoning must not mention one
TASK = """You are checking some lines of an EU AI Act gap report again. For each line you get the requirement, the earlier
line, and the status proposed by an answer key. The key was made by rules and is sometimes wrong, and so are the earlier
lines. Read the description again and judge each line on its text.

- If the description supports the proposed status, set "supported" to true and write the line for that status.
- If it does not, set "supported" to false, say why in "rationale", and leave the other fields empty. Never invent or
  stretch a reason to defend the key. An honest false is as useful as a good line.

Fields of a supported line:
- analysis: what the description shows, and what is missing or weaker than the requirement asks, in 20 to 40 words. For
  not_applicable only the reason, in at most 12 words. No line breaks and no "|".
- evidence: for met and gap, one unbroken passage copied character for character from the description, at least 4 words.
  For insufficient_information the closest such passage, or empty. Empty for not_applicable.
- rationale: one or two sentences on why the evidence gives this status.
- remediation: what to add or change. Required for gap, optional for insufficient_information, empty otherwise.
Write each line as if it were the first answer: never mention the key, the proposed status or the earlier line.

Output one JSON object only, with every requirement ID below as a key:
{"AIA-...": {"supported": true, "analysis": "...", "evidence": "...", "rationale": "...", "remediation": "..."}}"""


def wrong_ids(case, report):
    scored = set(ex.scored_ids(case))
    return [f["requirement_id"] for f in report["findings"]
            if f["requirement_id"] in scored and f["status"] != case["gold"][f["requirement_id"]]]


def messages(case, report, ids):
    found = {f["requirement_id"]: f for f in report["findings"]}
    lines = "\n\n".join(f"{ex.requirement_line(i)}\nEarlier line: {found[i]['status']}. {found[i]['rationale']}\n"
                        f"Proposed status: {case['gold'][i]}" for i in ids)
    return [{"role": "user", "content": f"{TASK}\n\n{ex.STATUS_HELP}\n\nLines to check:\n{lines}\n\n"
                                        f"Description of the AI system:\n<<<\n{case['description']}\n>>>"}]


def read_reply(text, ids):
    """The new lines by ID. Raises ValueError if the reply does not have exactly the asked shape."""
    m = ex.FENCE.match(text)
    new = json.loads(m.group(1) if m else text)
    if not isinstance(new, dict) or set(new) != set(ids):
        raise ValueError("reply does not cover exactly the asked IDs")
    for v in new.values():
        if not (isinstance(v, dict) and isinstance(v.get("supported"), bool) and all(isinstance(v.get(k), str) for k in FIELDS)):
            raise ValueError("a line lacks a field or has the wrong type")
    return new


def counts(findings):
    return {s: sum(f["status"] == s for f in findings) for s in ex.STATUSES}


def patch(case, analysis, report, new):
    """(analysis, report, problems by ID) with the supported new lines in place and all counts done again."""
    report = json.loads(json.dumps(report))
    good = {i: v for i, v in new.items() if v["supported"]}
    for f in report["findings"]:
        if f["requirement_id"] in good:
            v = good[f["requirement_id"]]
            f.update({k: v[k].strip() for k in FIELDS[1:]}, status=case["gold"][f["requirement_id"]])
    report["summary"] = counts(report["findings"])
    text_in = ex.squash(case["description"])
    uses = Counter(ex.squash(f["evidence"]) for f in report["findings"] if f["evidence"].strip())
    problems = {}
    for f in report["findings"]:
        if f["requirement_id"] in good:
            v = good[f["requirement_id"]]
            bad = ex.rule_failures(f, text_in, uses)
            bad += ["analysis is empty, too long or breaks the line format"] * (
                not v["analysis"].strip() or len(v["analysis"].split()) > 50 or "|" in v["analysis"] or "\n" in v["analysis"].strip())
            if bad:
                problems[f["requirement_id"]] = bad
    out, seen = [], set()
    for line in analysis.splitlines():
        rid = line.split("|")[0].strip()
        if line.count("|") >= 2 and rid in ex.REQ:
            seen.add(rid)
            out.append(f"{rid} | {good[rid]['analysis'].strip()} | {case['gold'][rid]}" if rid in good else line)
        elif not seen and not line.startswith(("#", "**")):     # the facts; what follows the lines is the old count
            out.append(line)
    for i in set(good) - seen:
        problems.setdefault(i, []).append("no line for it in the analysis")
    out.append("Counts: " + ", ".join(f"{s} {n}" for s, n in report["summary"].items()))
    return "\n".join(out).strip(), report, problems


def correct(case, row, api_key):
    """One result row for one teacher answer; costs a call only if a status is wrong."""
    analysis, _, text = pt.split(row)
    if not ex.score(case, text)["valid"]:
        raise ValueError("the teacher's report is not valid")
    report, _ = ex.parse(text)
    ids, new, usage = wrong_ids(case, report), {}, None
    if ids:
        r = llm.chat(pt.URL, api_key, {"model": pt.MODEL, "messages": messages(case, report, ids), "temperature": 1.0,
                                       "max_tokens": 16000, "reasoning_effort": "low"}, timeout=420)
        new, usage = read_reply(r["choices"][0]["message"].get("content") or "", ids), r["usage"]
    analysis, fixed, problems = patch(case, analysis, report, new)
    for i, v in new.items():
        if v["supported"] and LEAK.search(v["analysis"] + " " + v["rationale"]):
            problems.setdefault(i, []).append("mentions the key or the earlier line")
    disputed = [i for i in ids if not new[i]["supported"]]
    after = ex.score(case, json.dumps(fixed))
    return {"case_id": case["case_id"], "prompt_sha": pt.sha(TASK), "source_sha": pt.sha(row["output"]),
            "keep": after["valid"] and not disputed and not problems, "disputed": disputed, "problems": problems,
            "before": ex.score(case, text)["score"], "after": after["score"], "new": new, "analysis": analysis,
            "output": json.dumps(fixed, ensure_ascii=False), "usage": usage}


def self_test(case):
    """A gold report with three lines made wrong: one is fixed, one is disputed, one gets a made-up quote."""
    gold = ex.gold_report(case)
    ids = [f["requirement_id"] for f in gold["findings"] if f["requirement_id"] in ex.scored_ids(case) and f["status"] == "met"][:3]
    assert len(ids) == 3
    bad = json.loads(json.dumps(gold))
    for f in bad["findings"]:
        if f["requirement_id"] in ids:
            f.update(status="insufficient_information", evidence="")
    bad["summary"] = counts(bad["findings"])
    analysis = "## Part 1\nfacts\n" + "\n".join(f"{f['requirement_id']} | old | {f['status']}" for f in bad["findings"]) + "\nmet: 99"
    row = {"output": f"{analysis}\n{pt.MARK}\n{json.dumps(bad)}", "reasoning": "",
           "usage": {"completion_tokens": 9, "completion_tokens_details": {"reasoning_tokens": 3}}}
    quote = {f["requirement_id"]: f["evidence"] for f in gold["findings"]}
    line = lambda i, **k: {"supported": True, "analysis": "new", "evidence": quote[i], "rationale": "x", "remediation": "", **k}
    replies = {}
    llm.chat = lambda *a, **k: {"choices": [{"message": {"content": json.dumps(replies)}}], "usage": {}}

    replies.update({i: line(i) for i in ids})
    r = correct(case, row, "none")
    assert r["keep"] and r["after"] == 1.0 > r["before"], r
    assert f"{ids[0]} | new | met" in r["analysis"] and "99" not in r["analysis"] and "#" not in r["analysis"]
    assert r["analysis"].startswith("facts\n") and r["analysis"].count("Counts:") == 1

    replies.update({ids[1]: line(ids[1], supported=False), ids[2]: line(ids[2], evidence="a quote that is not there")})
    r = correct(case, row, "none")
    assert not r["keep"] and r["disputed"] == [ids[1]] and list(r["problems"]) == [ids[2]], r
    assert f"{ids[1]} | old | insufficient_information" in r["analysis"]      # a disputed line stays as it was

    replies.update({i: line(i) for i in ids} | {ids[0]: line(ids[0], rationale="The answer key says met.")})
    assert list(correct(case, row, "none")["problems"]) == [ids[0]]
    del replies[ids[0]]
    try:
        correct(case, row, "none")
        raise AssertionError("a missing line must be refused")
    except ValueError:
        pass
    print("self-test passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    cases = {c["case_id"]: c for c in ex.read_jsonl(ex.DATASETS / "Dataset_B" / "data" / "train.jsonl")}     # train only
    if a.self_test:
        return self_test(next(iter(cases.values())))
    rows = [r for r in ex.read_jsonl(HERE / "prompt_test.jsonl")
            if r["prompt"] == "detailed" and r["prompt_sha"] == pt.sha(pt.PROMPTS["detailed"]) and r["rep"] == 0]
    path = HERE / "correct.jsonl"
    key_of = lambda r: (r["case_id"], r["prompt_sha"], r["source_sha"])
    saved = {key_of(r): r for r in (ex.read_jsonl(path) if path.exists() else [])}
    todo = [r for r in rows if (r["case_id"], pt.sha(TASK), pt.sha(r["output"])) not in saved]
    print(f"{len(rows) - len(todo)} corrected before, {len(todo)} to do")
    llm.keep_alive()
    api_key = llm.key("NEBIUS_API_KEY")

    def one(row):
        try:
            return correct(cases[row["case_id"]], row, api_key)
        except (RuntimeError, ValueError, KeyError, IndexError, TypeError) as e:
            return f"FAILED {row['case_id']}: {str(e)[:200]}"

    failed = 0
    with ThreadPoolExecutor(5) as pool, path.open("a", encoding="utf-8", newline="\n") as f:
        for r in pool.map(one, todo):
            if isinstance(r, str):
                failed += 1
                print(r)
                continue
            saved[key_of(r)] = r
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
    for row in rows:
        r = saved.get((row["case_id"], pt.sha(TASK), pt.sha(row["output"])))
        if r:
            print(f"{r['case_id']}: {'KEEP' if r['keep'] else 'drop'}  score {r['before']:.2f} -> {r['after']:.2f}  "
                  f"asked {len(r['new'])}  disputed {r['disputed']}  problems {r['problems']}")
    if failed:
        sys.exit(f"{failed} cases failed; run the same command again")


if __name__ == "__main__":
    main()

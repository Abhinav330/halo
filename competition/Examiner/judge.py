"""Examiner section 2: an LLM judge that reads each finding against the policy and answers pass or fail.

Section 1 (examiner.py) already checks the status, the format and the evidence mechanically. The judge sees only
findings whose status is already right (not the not_assessable ones), so it measures one thing: is the right answer
given for the right reason? For each finding it reads the requirement text (the policy) and the system
description, and answers "pass" only if the evidence, rationale and remediation mean what the policy requires.

One call per report. The verdicts are saved as they arrive (re-run to resume) in <run>/judge.jsonl; the summary
goes to <run>/judge.json. --control also grades every report with its rationales, evidence and remediation
rotated between findings, so each one argues about the wrong requirement: a judge worth trusting fails nearly all
of those. Paid (Nebius); --dry-run prints one prompt and calls nothing.

    uv run python Examiner/judge.py --run Benchmarking/gpt-oss-20b --dry-run
    uv run python Examiner/judge.py --run Benchmarking/gpt-oss-20b --control
"""
import argparse, hashlib, json, random, sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import examiner as ex
import llm

JUDGE_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"   # best score and cheapest of 7 models tried (DECISION_LOG)
JUDGE_URL, JUDGE_KEY = "https://api.tokenfactory.nebius.com/v1", "NEBIUS_API_KEY"

SYSTEM = ("You are a strict EU AI Act compliance reviewer. You check findings in a gap report against the text of "
          "each requirement (the policy) and the description of the AI system. You answer only pass or fail.")

RUBRIC = """Grade every finding below. A finding passes only if every check for its status holds; otherwise it fails.

All findings:
- The rationale is about THIS requirement as its text states it, not a neighbouring or more general one.
- Nothing the rationale says about the system is contradicted by, or absent from, the description.

met: the evidence quote shows that this requirement is fulfilled, and the rationale explains how.
gap: the evidence quote shows a shortfall against this requirement, the rationale names what is missing or wrong,
     and the remediation is a concrete action that would close that shortfall.
insufficient_information: the description really does not settle this requirement, and the rationale says which
     information is missing. If there is a remediation, it asks for or adds that information.
not_applicable: the rationale gives a reason the requirement does not bind this system that matches the
     requirement's "applies when" condition and the facts in the description.

Be strict: generic text that would fit any requirement fails. Do not reward length or legal-sounding wording.

Answer with one JSON object and nothing else, mapping every requirement id below to "pass" or "fail":
{"AIA-...": "pass", "AIA-...": "fail"}"""

# The whole file, so a change to how findings are shown (block, messages) also starts fresh verdicts.
PROMPT_SHA = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12]


def judged(case, text):
    """The findings the judge grades: valid report, scored id, status equal to gold."""
    report, _ = ex.parse(text)
    scored = set(ex.scored_ids(case))
    return [f for f in report["findings"]
            if f["requirement_id"] in scored and f["status"] == case["gold"][f["requirement_id"]]]


def rotate(findings):
    """Control: each finding gets the next finding's evidence, rationale and remediation."""
    moved = findings[1:] + findings[:1]
    return [{**f, **{k: m[k] for k in ("evidence", "rationale", "remediation")}} for f, m in zip(findings, moved)]


def block(f):
    r = ex.REQ[f["requirement_id"]]
    lines = [f"### {r['id']} ({r['article']} {r['ref']})", f"Requirement: {r['requirement']}"]
    if r.get("parent"):
        lines.append(f"Part of {r['parent']}: {ex.REQ[r['parent']]['requirement']}")
    if r.get("applies_when") and r["applies_when"] != "always":
        lines.append(f"Applies when: {r['applies_when']}")
    lines += [f"Status given: {f['status']}", f"Evidence: {json.dumps(f['evidence'], ensure_ascii=False)}",
              f"Rationale: {f['rationale']}", f"Remediation: {f['remediation'] or '(none)'}"]
    return "\n".join(lines)


def messages(case, findings):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"{RUBRIC}\n\nSystem description:\n<<<\n{case['description']}\n>>>\n\n"
                                        + "\n\n".join(block(f) for f in findings)}]


def ask(case, findings, model, api_key, tries=3):
    ids = {f["requirement_id"] for f in findings}
    body = {"model": model, "temperature": 0, "max_tokens": 16000, "reasoning_effort": "low",  # pinned, not the provider default
            "messages": messages(case, findings)}
    why = ""
    for _ in range(tries):
        try:
            r = llm.chat(JUDGE_URL, api_key, body)
            text = (r["choices"][0]["message"].get("content") or "").strip()
            m = ex.FENCE.match(text)
            v = json.loads(m.group(1) if m else text)
            if isinstance(v, dict) and set(v) == ids and set(v.values()) <= {"pass", "fail"}:
                return v, None
            why = "reply does not grade exactly the given ids with pass/fail"
        except (RuntimeError, ValueError, KeyError, IndexError, TypeError) as e:
            why = str(e)[:200]
    return None, why


def summarize(cases, outputs, rows, boot=1000):
    by_id = {c["case_id"]: c for c in cases}
    rows = [r for r in rows if r["case_id"] in by_id]       # an earlier, larger run may share the file
    main = [r for r in rows if not r["control"] and r["verdicts"]]
    errors = {r["case_id"] for r in rows if not r["control"] and not r["verdicts"]}
    per_report, per_status, per_kind, passed = [], defaultdict(list), defaultdict(list), {}
    for r in main:
        case = by_id[r["case_id"]]
        status = {f["requirement_id"]: f["status"] for f in judged(case, outputs[r["case_id"]])}
        ok = [v == "pass" for v in r["verdicts"].values()]
        per_report.append(ok)
        for rid, v in r["verdicts"].items():
            per_status[status[rid]].append(v == "pass")
        per_kind[case["kind"]] += ok
        passed[r["case_id"]] = sum(ok)
    # strict, over every case: share of its scored findings with the right status AND a pass. Invalid reports, missing
    # outputs and reports with no right status count 0; only cases where the judge call failed are left out.
    strict = []
    for c in cases:
        if c["case_id"] in errors:
            continue
        res = ex.score(c, outputs[c["case_id"]]) if c["case_id"] in outputs else {"valid": False}
        strict.append(passed.get(c["case_id"], 0) / len(res["pairs"]) if res["valid"] and res["pairs"] else 0.0)
    rate = lambda xs: round(sum(xs) / len(xs), 4) if xs else None
    flat = [x for xs in per_report for x in xs]
    rng, ci = random.Random(0), []
    for _ in range(boot if per_report else 0):
        s = [per_report[rng.randrange(len(per_report))] for _ in per_report]
        ci.append(rate([x for xs in s for x in xs]) or 0)
    ci.sort()
    control = [v == "fail" for r in rows if r["control"] and r["verdicts"] for v in r["verdicts"].values()]
    return {"judge_model": rows[0]["model"] if rows else None, "judge_prompt": PROMPT_SHA,
            "examiner_version": ex.VERSION, "reports": len(main), "findings": len(flat),
            "pass_rate": rate(flat), "pass_rate_ci95": [ci[int(.025 * len(ci))], ci[int(.975 * len(ci)) - 1]] if ci else None,
            "right_for_right_reason": round(sum(strict) / len(strict), 4) if strict else None,
            "per_status": {s: rate(v) for s, v in sorted(per_status.items())},
            "by_kind": {k: rate(v) for k, v in sorted(per_kind.items())},
            "control_fail_rate": rate(control), "errors": sorted({r["case_id"] for r in rows if not r["verdicts"]})}


def run(cases, run_dir, model=JUDGE_MODEL, workers=8, control=False, limit=None, dry_run=False):
    run_dir = Path(run_dir)
    outputs = {o["case_id"]: o["output"] for o in ex.read_jsonl(run_dir / "outputs.jsonl")}
    todo = []
    for c in cases[:limit]:
        if c["case_id"] in outputs and ex.score(c, outputs[c["case_id"]])["valid"]:
            fs = judged(c, outputs[c["case_id"]])
            if fs:
                todo.append((c, fs, False))
                if control and len(fs) > 1:
                    todo.append((c, rotate(fs), True))
    if dry_run:
        print(f"{len(todo)} judge calls with {model}; first prompt:\n")
        for m in messages(*todo[0][:2]) if todo else []:
            print(f"--- {m['role']} ---\n{m['content']}\n")
        return None
    path = run_dir / "judge.jsonl"
    rows = [r for r in (ex.read_jsonl(path) if path.exists() else []) if r["model"] == model and r["prompt"] == PROMPT_SHA]
    done = {(r["case_id"], r["control"]) for r in rows if r["verdicts"]}
    todo = [t for t in todo if (t[0]["case_id"], t[2]) not in done]
    rows = [r for r in rows if (r["case_id"], r["control"]) in done]
    print(f"{len(done)} judged before, {len(todo)} judge calls to make with {model}")
    api_key = llm.key(JUDGE_KEY)
    with ThreadPoolExecutor(workers) as pool, path.open("a", encoding="utf-8", newline="\n") as f:
        futs = {pool.submit(ask, c, fs, model, api_key): (c, ctl) for c, fs, ctl in todo}
        for n, fut in enumerate(as_completed(futs), 1):
            (c, ctl), (v, why) = futs[fut], fut.result()
            row = {"case_id": c["case_id"], "control": ctl, "model": model, "prompt": PROMPT_SHA, "verdicts": v, "error": why}
            f.write(json.dumps(row) + "\n"); f.flush()
            rows.append(row)
            print(f"\r{n}/{len(todo)} judged", end="", flush=True)
    print()
    summary = summarize(cases[:limit], outputs, rows)      # a --limit pilot is scored on the cases it judged
    (run_dir / "judge.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def self_test(cases):
    """Free: judged() picks only status-correct findings; rotate() moves every rationale; the prompt is complete."""
    case = next(c for c in cases if Counter(c["gold"].values())["gap"])
    text = json.dumps(ex.gold_report(case))
    fs = judged(case, text)
    assert fs and all(f["status"] == case["gold"][f["requirement_id"]] != "not_assessable" for f in fs)
    wrong = json.loads(text)
    wrong["findings"][0]["status"] = "gap" if wrong["findings"][0]["status"] != "gap" else "met"
    assert len(judged(case, json.dumps(wrong))) <= len(fs)
    for i, f in enumerate(fs):
        f["rationale"] = f"r{i}"
    assert all(a["rationale"] != b["rationale"] for a, b in zip(fs, rotate(fs)))
    user = messages(case, fs)[1]["content"]
    assert all(f["requirement_id"] in user for f in fs) and case["description"] in user
    # right_for_right_reason counts every case: a perfect, all-pass report and an invalid one average to 0.5
    other = next(c for c in cases if c["case_id"] != case["case_id"])
    ok = judged(case, text)
    row = {"case_id": case["case_id"], "control": False, "model": "m", "verdicts": {f["requirement_id"]: "pass" for f in ok}}
    s = summarize([case, other], {case["case_id"]: text, other["case_id"]: "not json"}, [row])
    assert s["right_for_right_reason"] == 0.5 and s["pass_rate"] == 1.0, s
    print(f"judge self-test passed ({len(fs)} findings judged in {case['case_id']})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="run folder holding outputs.jsonl (from run_eval.py)")
    ap.add_argument("--cases", default=str(ex.DATASETS / "Dataset_B" / "data" / "test.jsonl"))
    ap.add_argument("--model", default=JUDGE_MODEL, help="judge model id on Nebius Token Factory")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, help="judge only the first N cases (pilot)")
    ap.add_argument("--control", action="store_true", help="also grade rotated findings to check the judge (2x cost)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    cases = ex.read_jsonl(a.cases)
    if a.self_test:
        return self_test(cases)
    if not a.run:
        sys.exit("give --run or --self-test")
    s = run(cases, a.run, a.model, a.workers, a.control, a.limit, a.dry_run)
    if s:
        print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()

"""The Examiner: the prompt the model gets, and the score of its EU AI Act gap report against a Dataset B case.

prompt(case) and score(case, text) are shared: run_eval.py, the SFT data build and the GRPO reward import them, so the
model is trained and scored on exactly the same task. The CLI scores a file of outputs:

    uv run python Examiner/examiner.py --cases Datasets/Dataset_B/data/test.jsonl --outputs outputs.jsonl
    uv run python Examiner/examiner.py --self-test

outputs.jsonl: one {"case_id": ..., "output": "<the model's raw text>"} per line. A case with no output scores 0.

Score per report, in [0, 1] (DECISION_LOG §12):
- 0 if the report is not valid: not JSON (one ```json fence allowed), fails Datasets/gap_report.schema.json, does not
  have exactly one finding per ID the case names in rulebook order, or the summary counts do not match the findings.
- else 0.8 * status + 0.2 * rules.
  status: weighted mean credit over the scored findings. Credit (CREDIT) is 1 for the right status, partial for a
          cautious mistake, and negative for false assurance (a real gap or missing information called met or
          not_applicable). Each finding is weighted by 1 / how common its gold status is in Dataset B (fixed
          constants), so answering the most common status does not pay, and one rare finding cannot swing a report.
          Clamped at 0.
  rules:  share of scored findings that follow the evidence and remediation rules: evidence is an exact quote of the
          description (whitespace collapsed), at least MIN_QUOTE_WORDS words for met/gap, empty for not_applicable /
          not_assessable, and one quote is used for at most MAX_REUSE findings; remediation is non-empty for gap and
          empty for met / not_applicable / not_assessable.
Not scored, but the report must still contain them: AIA-AVIII-A-3 everywhere, AIA-49-4 in four cases with a known bad
label, and the 40 not_assessable requirements (the prompt marks them, so their status is given).
Whether a quote actually supports its requirement, and the quality of rationale and remediation, need a reader: judge.py.
The constants are fixed before the baselines; change them only on purpose and record it in DECISION_LOG.
"""
import argparse, hashlib, json, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path

import jsonschema

HERE = Path(__file__).resolve().parent
DATASETS = HERE.parent / "Datasets"
SCHEMA = json.loads((DATASETS / "gap_report.schema.json").read_text(encoding="utf-8"))
VALIDATOR = jsonschema.Draft202012Validator(SCHEMA)
REQ = {r["id"]: r for r in json.loads((DATASETS / "Dataset_A" / "Dataset_A.json").read_text(encoding="utf-8"))["requirements"]}
ORDER = {k: i for i, k in enumerate(SCHEMA["properties"]["findings"]["items"]["properties"]["requirement_id"]["enum"])}
STATUSES = SCHEMA["properties"]["findings"]["items"]["properties"]["status"]["enum"]
VERSION = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12]   # goes into every result

W_STATUS, W_RULES = 0.8, 0.2
GOLD_COUNTS = {"not_applicable": 9570, "met": 6255, "gap": 3966, "insufficient_information": 3576,
               "not_assessable": 3397}                  # Dataset B v1.0.0, all 1,016 cases: fixed, not per split
WEIGHT = {s: 1000 / n for s, n in GOLD_COUNTS.items()}
FLAGGED = ("gap", "insufficient_information")           # statuses that tell the reader to act
MIN_QUOTE_WORDS, MAX_REUSE = 4, 3
SKIP_ALL = {"AIA-AVIII-A-3"}
SKIP_CASE = {c: {"AIA-49-4"} for c in ("s3333-0139", "s3333-0167", "s3333-0359", "s3333-0777")}
FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S)


def credit(gold, pred):
    if gold == pred:
        return 1.0
    if gold in FLAGGED and pred in FLAGGED:
        return 0.5                                      # gap vs missing information: flagged for action either way
    if gold == "met" and pred == "insufficient_information":
        return 0.25                                     # too cautious, but the reader checks it and finds it fine
    if gold in FLAGGED and pred in ("met", "not_applicable"):
        return -0.5                                     # false assurance: the worst mistake for a compliance tool
    return 0.0


def status_score(pairs):
    """Weighted mean credit of (gold, pred) pairs, clamped to [0, 1]."""
    total = sum(WEIGHT[g] for g, _ in pairs)
    return max(0.0, sum(WEIGHT[g] * credit(g, p) for g, p in pairs) / total) if total else 0.0


# ---- the prompt ----
SYSTEM = ("You are an EU AI Act compliance analyst. You read the description of an AI system and write a gap report "
          "against the high-risk requirements of Regulation (EU) 2024/1689 as it applies now. You output only the JSON "
          "report.")
STATUS_HELP = """Statuses:
- met: the description shows the requirement is fulfilled.
- gap: the description shows it is not fulfilled, only partly, or only planned for later.
- insufficient_information: the requirement applies, but the description does not say enough to decide.
- not_applicable: the requirement does not bind this system (check its "applies when" condition against the facts).
- not_assessable: only for requirements marked [not assessable] below; always use it for them."""
RULES_HELP = """Rules:
- Exactly one finding per requirement listed above, in the same order, and no others.
- evidence: an exact quote copied from the description that shows the status. Required for met and gap; for
  insufficient_information quote the closest passage or leave it empty; empty for not_applicable and not_assessable.
- rationale: one or two sentences on why the evidence gives this status.
- remediation: what to add or change. Required for gap, optional for insufficient_information, empty otherwise.
- summary: the number of findings with each status.
Output the JSON object only, in this form:
{"framework": "EU_AI_ACT_HIGH_RISK", "rulebook_version": "2.0.0",
 "findings": [{"requirement_id": "...", "status": "...", "evidence": "...", "rationale": "...", "remediation": "..."}],
 "summary": {"met": 0, "gap": 0, "insufficient_information": 0, "not_applicable": 0, "not_assessable": 0}}"""


def requirement_line(rid):
    r = REQ[rid]
    head = f"- {rid} ({r['article']} {r['ref']})"
    if not r["assessable"]:
        return f"{head} [not assessable]: {r['requirement']}"
    parent = REQ.get(r.get("parent") or "")
    ctx = f" [part of {parent['id']}: {parent['requirement'][:200]}]" if parent else ""
    when = f" Applies when: {r['applies_when']}." if r["applies_when"] != "always" else ""
    return f"{head}{ctx}: {r['requirement']}{when}"


def prompt(case):
    """The chat messages for one case. Training (Dataset C, SFT, GRPO) must use exactly this."""
    ids = sorted(case["ids"], key=ORDER.get)
    user = ("Requirements to assess, in this order:\n" + "\n".join(map(requirement_line, ids)) +
            f"\n\n{STATUS_HELP}\n\n{RULES_HELP}\n\nDescription of the AI system:\n<<<\n{case['description']}\n>>>")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


# ---- scoring ----
def squash(s):
    return " ".join(s.split())


def parse(text):
    """The report as a dict, or (None, reason). One surrounding ```json fence is allowed, nothing else."""
    m = FENCE.match(text)
    try:
        report = json.loads(m.group(1) if m else text)
    except (json.JSONDecodeError, RecursionError) as e:     # deep nesting ("[" * 5000) raises RecursionError
        return None, f"not JSON: {getattr(e, 'msg', str(e))[:80]}"
    errors = sorted(VALIDATOR.iter_errors(report), key=lambda e: list(e.absolute_path))
    if errors:
        return None, f"schema: {errors[0].message[:120]}"
    return report, None


def rule_failures(f, text_in, uses):
    """The evidence/remediation rules one finding breaks (empty list = all kept). text_in is the squashed description,
    uses counts each squashed evidence quote over the report."""
    s, ev, rem, bad = f["status"], squash(f["evidence"]), f["remediation"].strip(), []
    if s in ("met", "gap") and len(ev.split()) < MIN_QUOTE_WORDS:
        bad.append(f"evidence shorter than {MIN_QUOTE_WORDS} words")
    if s in ("not_applicable", "not_assessable") and ev:
        bad.append(f"evidence must be empty for {s}")
    if ev and ev not in text_in:
        bad.append("evidence is not an exact quote of the description")
    if ev and uses[ev] > MAX_REUSE:
        bad.append(f"same quote used for {uses[ev]} findings (max {MAX_REUSE})")
    if s == "gap" and not rem:
        bad.append("gap without remediation")
    if s in ("met", "not_applicable", "not_assessable") and rem:
        bad.append(f"remediation must be empty for {s}")
    return bad


def scored_ids(case):
    """The IDs a report is scored on, in rulebook order: assessable and not on a skip list."""
    skip = SKIP_ALL | SKIP_CASE.get(case["case_id"], set())
    return [i for i in sorted(case["ids"], key=ORDER.get) if REQ[i]["assessable"] and i not in skip]


def score(case, text):
    """Score one raw model output against one case. Returns score, valid, reason and per-finding results."""
    out = {"case_id": case["case_id"], "kind": case["kind"], "score": 0.0, "valid": False}
    report, reason = parse(text)
    if report is None:
        return {**out, "reason": reason}
    ids = [f["requirement_id"] for f in report["findings"]]
    expected = sorted(case["ids"], key=ORDER.get)
    if ids != expected:
        missing, extra = set(expected) - set(ids), set(ids) - set(expected)
        why = f"missing {sorted(missing)}" if missing else f"extra {sorted(extra)}" if extra else "wrong order or duplicate"
        return {**out, "reason": f"findings: {why}"[:200]}
    if report["summary"] != {s: sum(f["status"] == s for f in report["findings"]) for s in STATUSES}:
        return {**out, "reason": "summary: counts do not match the findings"}

    scored = set(scored_ids(case))
    text_in = squash(case["description"])
    uses = Counter(squash(f["evidence"]) for f in report["findings"] if f["evidence"].strip())
    pairs, rules_ok = [], 0
    for f in report["findings"]:
        rid = f["requirement_id"]
        if rid not in scored:
            continue
        pairs.append((case["gold"][rid], f["status"]))
        rules_ok += not rule_failures(f, text_in, uses)
    status = status_score(pairs)
    rules = rules_ok / len(pairs) if pairs else 1.0
    return {**out, "score": W_STATUS * status + W_RULES * rules, "valid": True, "reason": None,
            "status": status, "rules": rules, "pairs": pairs}


def summarize(results, boot=1000):
    """Dataset-level metrics. Status metrics pool every scored finding of the valid reports."""
    n = len(results)
    valid = [r for r in results if r["valid"]]
    pairs = [p for r in valid for p in r["pairs"]]
    per = {}
    for s in STATUSES:
        tp = sum(g == p == s for g, p in pairs)
        pred, true = sum(p == s for _, p in pairs), sum(g == s for g, _ in pairs)
        prec, rec = tp / pred if pred else 0.0, tp / true if true else 0.0
        per[s] = {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                  "gold": true}
    scored = [s for s in STATUSES if per[s]["gold"]]
    flagged = [(g, p) for g, p in pairs if g in FLAGGED]
    rng, scores = random.Random(0), [r["score"] for r in results]
    means = sorted(sum(rng.choices(scores, k=n)) / n for _ in range(boot))   # bootstrap over cases
    by_kind = defaultdict(list)
    for r in results:
        by_kind[r["kind"]].append(r)
    return {
        "examiner_version": VERSION,
        "reports": n,
        "score": sum(scores) / n,
        "score_ci95": [means[int(0.025 * boot)], means[int(0.975 * boot) - 1]],
        "valid_rate": len(valid) / n,
        "status": sum(r["status"] for r in valid) / len(valid) if valid else 0.0,
        "rules": sum(r["rules"] for r in valid) / len(valid) if valid else 0.0,
        "macro_f1": sum(per[s]["f1"] for s in scored) / len(scored) if scored else 0.0,
        "accuracy": sum(g == p for g, p in pairs) / len(pairs) if pairs else 0.0,
        "false_assurance": sum(p in ("met", "not_applicable") for _, p in flagged) / len(flagged) if flagged else 0.0,
        "by_kind": {k: {"reports": len(rs), "score": sum(r["score"] for r in rs) / len(rs),
                        "valid_rate": sum(r["valid"] for r in rs) / len(rs)} for k, rs in sorted(by_kind.items())},
        "per_status": per,
        "invalid_reasons": Counter(r["reason"].split(":")[0] for r in results if not r["valid"]).most_common(),
    }


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def score_file(cases, outputs_path):
    outputs = {o["case_id"]: o["output"] for o in read_jsonl(outputs_path)}
    unknown = set(outputs) - {c["case_id"] for c in cases}
    if unknown:
        sys.exit(f"{len(unknown)} outputs name cases not in the case file, e.g. {sorted(unknown)[0]}")
    return [score(c, outputs[c["case_id"]]) if c["case_id"] in outputs else
            {"case_id": c["case_id"], "kind": c["kind"], "score": 0.0, "valid": False, "reason": "no output"}
            for c in cases]


# ---- self-test ----
def gold_report(case):
    """A perfect report for a case: distinct quotes from the description."""
    words = case["description"].split()
    findings = []
    for n, i in enumerate(sorted(case["ids"], key=ORDER.get)):
        g = case["gold"][i]
        findings.append({"requirement_id": i, "status": g,
                         "evidence": " ".join(words[n * 6:n * 6 + 6]) if g in ("met", "gap") else "",
                         "rationale": "x", "remediation": "add it" if g == "gap" else ""})
    return {"framework": "EU_AI_ACT_HIGH_RISK", "rulebook_version": "2.0.0", "findings": findings,
            "summary": {s: sum(f["status"] == s for f in findings) for s in STATUSES}}


def self_test(cases):
    def variant(rep, change):
        bad = json.loads(json.dumps(rep))
        for f in bad["findings"]:
            change(f)
        bad["summary"] = {s: sum(f["status"] == s for f in bad["findings"]) for s in STATUSES}
        return score(case, json.dumps(bad))

    def to(old, new):
        return lambda f: f.update(status=new, evidence="", remediation="") if f["status"] == old else None

    assert credit("gap", "met") < credit("met", "gap") < credit("gap", "insufficient_information") < 1
    assert not score(cases[0], "[" * 5000)["valid"]                                    # deep nesting: invalid, no crash
    all_na = []
    for case in cases:
        rep = gold_report(case)
        assert score(case, json.dumps(rep))["score"] == 1.0, case["case_id"]
        assert score(case, "```json\n" + json.dumps(rep) + "\n```")["score"] == 1.0
        assert not score(case, json.dumps(rep)[:-1])["valid"]                           # cut off
        bad = json.loads(json.dumps(rep)); bad["findings"].reverse()
        assert not score(case, json.dumps(bad))["valid"]                                # wrong order
        bad = json.loads(json.dumps(rep)); bad["findings"].pop()
        assert not score(case, json.dumps(bad))["valid"]                                # missing finding
        bad = json.loads(json.dumps(rep)); bad["summary"]["met"] += 1
        assert not score(case, json.dumps(bad))["valid"]                                # summary wrong
        r = variant(rep, lambda f: f.update(status="not_applicable", evidence="", remediation=""))
        golds = {g for g, _ in r["pairs"]}
        assert r["valid"] and (r["status"] < 1 or golds <= {"not_applicable"})
        all_na.append(r["status"])
        if "gap" in golds:                                                              # false assurance costs most
            assert variant(rep, to("gap", "met"))["status"] < variant(rep, to("gap", "insufficient_information"))["status"]
        if "met" in golds:
            r = variant(rep, lambda f: f.update(evidence="a sentence that is not in the description")
                        if f["status"] == "met" else None)
            assert r["status"] == 1.0 and r["rules"] < 1.0                              # fake quote
            r = variant(rep, lambda f: f.update(evidence=" ".join(case["description"].split()[:2]))
                        if f["status"] == "met" else None)
            assert r["rules"] < 1.0                                                     # quote too short
        if sum(case["gold"][i] in ("met", "gap") for i in case["ids"]) > MAX_REUSE:
            q = " ".join(case["description"].split()[:6])
            r = variant(rep, lambda f: f.update(evidence=q) if f["status"] in ("met", "gap") else None)
            assert r["rules"] < 1.0                                                     # one quote everywhere
    assert sum(all_na) / len(all_na) < 0.2, sum(all_na) / len(all_na)
    s = summarize([score(c, json.dumps(gold_report(c))) for c in cases])
    assert s["score"] == s["valid_rate"] == s["macro_f1"] == 1.0 and s["false_assurance"] == 0.0
    print(f"self-test passed on {len(cases)} cases (always not_applicable: status {sum(all_na) / len(all_na):.3f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default=str(DATASETS / "Dataset_B" / "data" / "test.jsonl"))
    ap.add_argument("--outputs", help="jsonl of {case_id, output}")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    cases = read_jsonl(a.cases)
    if a.self_test:
        return self_test(cases)
    if not a.outputs:
        sys.exit("give --outputs or --self-test")
    print(json.dumps(summarize(score_file(cases, a.outputs)), indent=1))


if __name__ == "__main__":
    main()

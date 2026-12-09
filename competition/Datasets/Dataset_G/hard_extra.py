"""hard-extra (user request, 6 Dec): 10 very hard questions per subject for nine subjects (three multipart), all at high reasoning effort,
answered with max_tokens ANSWER_TOKENS (30000 of the 32768 SFT max_length; user, 6 Dec). Train rows only; mix v7 adds them.

Same pipeline as gptoss_extra.py (v6 Bravo), so the rows keep the base model family's voice:
  1. questions  Kimi K3.1 Pro (Nebius) writes 10 original, very hard questions per subject with answer keys, at effort
                high. Never MMLU or other public benchmarks.
  2. answers    gpt-oss-120b (OpenRouter) at effort high, temperature 1.0, max_tokens 30000; up to --tries samples until
                one is judged correct (gptoss_extra.answer / judge).
  3. strict     strict_check.py's Kimi re-solve (key hidden) and strict audit on every correct answer.
  4. rows       general.py problems, cut off, MMLU 12-word shingles and near-duplicate questions, AIReg / our eval-test
                overlap, and rows too long for SFT max_length (32768 tokens; longer rows are dropped by the trainer).

Cached in raw/hard_extra/ so a rerun only redoes what is missing. Paid: run only with the user's go.
Run: python -I Datasets/Dataset_G/hard_extra.py [--subjects econometrics] [--limit 1]   |   --self-check (free)
"""
import argparse, hashlib, importlib.util
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


GX = load("dataset_g_gptoss_extra", "gptoss_extra.py")
SC = load("dataset_g_strict_check", "strict_check.py")
K, G, V5, llm = GX.K, GX.G, GX.V5, GX.llm
RAWH, OUT = G.RAW / "hard_extra", G.DATA / "hard_extra"
SOURCE_RUN = (f"openrouter:{GX.MODEL} (answer at high effort, max_tokens 30000; thinking; judge), questions and strict "
              f"check {K.MODEL} (Nebius), 2026-12-06")
N = 10
MAX_LEN = 32768        # SFT max_length: a row (question + thinking + answer) never goes above it (user, 6 Dec)
ANSWER_TOKENS = 30000  # thinking + answer cap at high effort; leaves ~2.7k tokens for the question and chat template
SUBJECTS = {   # chemistry and physics read as college level: the request is for very hard questions
    "econometrics": "econometrics (OLS and its assumptions, inference, heteroskedasticity, autocorrelation, IV and "
                    "2SLS, panel data, time series, stationarity and cointegration, limited dependent variables, MLE)",
    "electrical_engineering": "electrical engineering (circuit analysis, transients, AC power, machines, power systems, "
                              "analog and digital electronics, signals and systems, control, measurements)",
    "public_relations": "public relations (theory and models, strategic campaign planning, crisis communication, "
                        "stakeholder and issues management, ethics and law, media relations, research and evaluation)",
    "college_mathematics": "college mathematics (calculus, linear algebra, differential equations, real analysis, "
                           "number theory, combinatorics, probability)",
    "college_chemistry": "college chemistry (thermodynamics, kinetics, equilibria, electrochemistry, quantum chemistry, "
                         "spectroscopy, bonding, organic and inorganic reaction reasoning)",
    "college_physics": "college physics (classical and Lagrangian mechanics, electromagnetism, thermodynamics and "
                       "statistical physics, waves and optics, special relativity, quantum mechanics)",
    # second batch (user, 6 Dec): multipart questions; own ids, as electrical_engineering above already has 10
    "electrical_engineering_mp": "electrical engineering (circuit analysis, transients, AC and three-phase power, "
                                 "machines, power systems, analog and digital electronics, signals, control)",
    "security_studies_mp": "security studies (international security theory, deterrence and coercion, arms control and "
                           "non-proliferation, alliances, intrastate conflict, terrorism, human and cyber security)",
    "virology_mp": "virology (virus structure, replication strategies and the Baltimore classes, host interaction and "
                   "immunity, pathogenesis, epidemiology and transmission dynamics, vaccines, antivirals and resistance)"}
MULTIPART = {s for s in SUBJECTS if s.endswith("_mp")}

QUESTION_PROMPT = """Write 10 new, original, very hard exam questions on {desc}.
Every question must be at the level of a demanding graduate qualifying exam: it needs many steps of careful
reasoning, combines at least two ideas, and has traps that a quick answer falls into. No easy or one-step questions.
Mix formats: about 6 multiple-choice questions with four options labelled A-D (exactly one correct, the wrong options
plausible) and about 4 open questions with one exact short answer (a number, expression, term or short phrase).
For quantitative questions give every number needed; state units and rounding for numeric answers.
Do not copy or paraphrase questions from MMLU or other public benchmarks or textbooks; write them yourself.
Each question must be self-contained, unambiguous and have exactly one correct answer; check the key carefully.
Return only a JSON array of 10 objects: {{"question": str, "options": [4 str] or null, "answer": str}},
where answer is the letter for multiple choice, else the exact short answer."""

MULTIPART_PROMPT = """Write 10 new, original, highly complex multipart exam questions on {desc}.
Each question sets up one rich scenario (with every number, fact or assumption needed) and then asks 3 or 4 parts,
labelled (a), (b), (c) and (d), that build on each other: a later part uses the result of an earlier one.
The level is a demanding graduate qualifying exam: many steps of careful reasoning, at least two ideas combined,
and traps that a quick answer falls into. No easy questions and no easy parts.
Every part has one exact short answer (a number with units and rounding stated, an expression, a term or a short
phrase), never an essay, so a grader can check each part against the key.
Do not copy or paraphrase questions from MMLU or other public benchmarks or textbooks; write them yourself.
Each question must be self-contained and unambiguous; check every part of the key carefully.
Return only a JSON array of 10 objects: {{"question": str (the scenario and all parts), "options": null,
"answer": str (the key, one line per part: "(a) ...", "(b) ...", ...)}}."""

# multipart: the judge must see every part right, not only the last (the default prompt asks for "the final answer")
JUDGE_MP = K.JUDGE_PROMPT.replace("Does the response's final answer agree with the answer key?",
                                  "The question has several parts. Does the response's answer to EVERY part agree with "
                                  "the answer key? If any part is missing or disagrees, the answer is NO.")
assert JUDGE_MP != K.JUDGE_PROMPT


def judge_prompt(subject):
    return JUDGE_MP if subject in MULTIPART else K.JUDGE_PROMPT


def cache(name):
    f = RAWH / f"{name}.jsonl"
    return f, {d["id"]: d for d in G.jl(f)} if f.exists() else {}


def questions(subjects):
    f, done = cache("questions")
    for s in subjects:
        if s not in done:
            prompt = MULTIPART_PROMPT if s in MULTIPART else QUESTION_PROMPT
            # 16k default ran out mid-reasoning on 10 very hard questions (6 Dec): empty content
            for _ in range(3):   # college_physics was cut off once at 32768 (6 Dec); a new sample (temperature 0.6) may fit
                r = K.ask([{"role": "user", "content": prompt.format(desc=SUBJECTS[s])}], effort="high", max_tokens=MAX_LEN)
                if r["finish"] == "stop" and r["content"]:
                    break
                print(f"  {s}: question call ended '{r['finish']}', retrying")
            if r["finish"] != "stop" or not r["content"]:
                raise SystemExit(f"{s}: Kimi question call ended '{r['finish']}' with {len(r['content'])} chars, usage {r['usage']}")
            qs = K.parse_json(r["content"])
            assert len(qs) == N and all(q["question"] and q["answer"] for q in qs), f"{s}: bad question list"
            assert s not in MULTIPART or all("(c)" in q["question"] and not q["options"] for q in qs), f"{s}: not multipart"
            assert all(q["options"] is None or len(q["options"]) == 4 for q in qs), f"{s}: options not 4"
            done[s] = {"id": s, "questions": qs, "usage": r["usage"]}
            K.put(f, done[s])
            print(f"questions {s}: {sum(bool(q['options']) for q in qs)} multiple choice, usage {r['usage']}")
    return {s: done[s]["questions"] for s in subjects}


def generate(qs, limit, tries, workers):
    """Round t answers every question with no correct sample yet; answer ids are <subject>-<nn>-t<t>."""
    fa, ans = cache("answers")
    fj, jud = cache("judge")
    for t in range(tries):
        good = {i.rsplit("-t", 1)[0] for i, j in jud.items() if j["ok"]}
        todo = [{"id": f"{s}-{i:02d}-t{t}", "qid": f"{s}-{i:02d}", "subject": s, "effort": "high",
                 "prompt": K.prompt_text(q), "key": q["answer"]}
                for s, lst in qs.items() for i, q in enumerate(lst[:limit])
                if f"{s}-{i:02d}" not in good and f"{s}-{i:02d}-t{t}" not in ans]
        with ThreadPoolExecutor(workers) as pool:
            for a in pool.map(lambda it: GX.answer(it, max_tokens=ANSWER_TOKENS), todo):
                if "error" in a:
                    print(f"  {a['id']} failed: {a['error']}")
                    continue
                ans[a["id"]] = a
                K.put(fa, a)
        need = [a for i, a in ans.items() if i not in jud and a.get("content") and a.get("finish") == "stop"]
        with ThreadPoolExecutor(workers) as pool:
            for j in pool.map(lambda a: GX.judge(a, judge_prompt(a["subject"])), need):
                if j:
                    jud[j["id"]] = j
                    K.put(fj, j)
        ok = len({i.rsplit("-t", 1)[0] for i, j in jud.items() if j["ok"]})
        print(f"round {t}: answered {len(todo)}, questions with a correct answer {ok}/{sum(len(l[:limit]) for l in qs.values())}")
    first = {}
    for i in sorted(ans):   # the first correct sample per question
        if jud.get(i, {}).get("ok"):
            first.setdefault(ans[i]["qid"], ans[i])
    return first


def strict(first, workers):
    """strict_check.py's Kimi re-solve and audit, cached here; returns the ids that fail either."""
    SC.RAWG = RAWH   # strict_check.run() caches under SC.RAWG: point it at our folder
    SC.MAX_TOKENS = ANSWER_TOKENS   # Kimi re-solve and audit: same 30k cap (user: no answer above 32768 tokens)
    todo = [{"id": q, "prompt": a["prompt"], "key": a["key"], "content": a["content"], "thinking": a["reasoning"]}
            for q, a in first.items()]
    solve = lambda it: SC.solve(it, judge_prompt(first[it["id"]]["subject"]))
    sol, aud = SC.run(solve, "solve", todo, workers), SC.run(SC.audit, "audit", todo, workers)
    fields = ("key_correct", "answer_correct", "reasoning_sound", "thinking_agrees")
    for q, d in aud.items():
        if q in first and not all(d[k] for k in fields):
            print(f"  strict fail {q}: {d.get('note')}")
    return {q for q in first if q not in sol or q not in aud or not sol[q]["agrees_key"]
            or not all(aud[q][k] for k in fields)}


def too_long(a):
    """Conservative: about 3 characters per token (maths and LaTeX run denser than prose's 4)."""
    return len(a["prompt"]) + len(a["reasoning"]) + len(a["content"]) > 3 * MAX_LEN


def rows(first, fails, qs):
    mref, ref, near, out, why = V5.mmlu_ref(), V5.V4.overlap_ref(), K.mmlu_near(), [], Counter()
    why["no correct sample"] = sum(len(l) for l in qs.values()) - len(first)
    for qid, a in sorted(first.items()):
        o = {"user_content": a["prompt"], "assistant_content": a["content"], "assistant_thinking": a["reasoning"],
             "system_reasoning_effort": "high"}
        sh = V5.V4.shingles(a["prompt"] + " " + a["content"])
        p = (G.problem(o) or ("cut off" if a["finish"] != "stop" else None)
             or ("MMLU overlap" if sh & mref else None) or ("AIReg / our eval-test overlap" if sh & ref else None)
             or ("MMLU near-duplicate question" if near(qs[a["subject"]][int(qid[-2:])]["question"]) else None)
             or ("strict check failed" if qid in fails else None) or ("over max_length" if too_long(a) else None))
        if p:
            why[p] += 1
            continue
        out.append({"messages": [{"role": "user", "content": a["prompt"]},
                                 {"role": "assistant", "content": a["content"], "thinking": a["reasoning"]}],
                    "reasoning_effort": "high",
                    "case_id": f"hard-{a['subject']}-{hashlib.sha256(a['prompt'].encode()).hexdigest()[:12]}",
                    "kind": "general-hard", "split": "train", "source_run": SOURCE_RUN, "wrong_vs_gold": []})
    G.write_jl(OUT / "train.jsonl", out)
    tok = sorted(len(r["messages"][1]["thinking"]) // 4 for r in out)
    print(f"hard_extra train: {len(out)} rows {dict(Counter(r['case_id'].split('-')[1] for r in out))}, "
          f"thinking tokens median {tok[len(tok) // 2] if tok else 0} max {tok[-1] if tok else 0}, dropped {dict(why)}")
    usage = Counter()
    for name in ("questions", "answers", "judge", "strict_solve", "strict_audit"):
        for d in cache(name)[1].values():
            for u in (d.get("usage") if isinstance(d.get("usage"), list) else [d.get("usage") or {}]):
                usage.update({f"{name}_{k}": v for k, v in u.items() if isinstance(v, (int, float))})
    print(f"total usage: {dict(usage)}")


def self_check():
    assert len(SUBJECTS) == 9 and set(SUBJECTS) & set(K.SUBJECTS) == {"electrical_engineering", "public_relations", "college_physics"}
    assert MULTIPART == {"electrical_engineering_mp", "security_studies_mp", "virology_mp"}
    assert judge_prompt("virology_mp") == JUDGE_MP and judge_prompt("econometrics") == K.JUDGE_PROMPT
    assert "EVERY part" in JUDGE_MP.format(q="q", key="k", a="a") and "{key}" not in JUDGE_MP.format(q="q", key="k", a="a")
    assert RAWH != GX.RAWG and RAWH != K.RAWK, "own cache: subject ids repeat from kimi_extra / gptoss_extra"
    assert not too_long({"prompt": "q", "reasoning": "x" * 90000, "content": "a"})
    assert too_long({"prompt": "q", "reasoning": "x" * 98304, "content": "a"})
    body, real, real_key = {}, GX.llm.chat, GX.llm.key   # a fake server: record the request body, call nothing
    GX.llm.chat = lambda base, key, b: body.update(b) or {"choices": [{"message": {"content": "A"}, "finish_reason": "stop"}]}
    GX.llm.key = lambda v: "k"
    try:
        GX.answer({"prompt": "p", "effort": "high"}, max_tokens=ANSWER_TOKENS)
        assert body["max_tokens"] == ANSWER_TOKENS < MAX_LEN and body["reasoning_effort"] == "high", body
        GX.answer({"prompt": "p", "effort": "low"})
        assert body["max_tokens"] == 16000   # gptoss_extra's own default unchanged
    finally:
        GX.llm.chat, GX.llm.key = real, real_key
    print("self-check ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="*", default=list(SUBJECTS), choices=list(SUBJECTS))
    ap.add_argument("--limit", type=int, default=N, help="questions per subject (smoke test)")
    ap.add_argument("--tries", type=int, default=3, help="samples per question until one is judged correct")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--self-check", action="store_true")
    a = ap.parse_args()
    if a.self_check:
        return self_check()
    llm.keep_alive()
    qs = {s: v[:a.limit] for s, v in questions(a.subjects).items()}
    first = generate(qs, a.limit, a.tries, a.workers)
    rows(first, strict(first, a.workers), qs)


if __name__ == "__main__":
    main()

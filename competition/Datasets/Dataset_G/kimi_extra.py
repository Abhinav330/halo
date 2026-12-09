"""Kimi-extra: 140 synthetic reasoning rows for ten weak general subjects (user request, 6 Dec; 14 per subject).

Steps, each cached in raw/kimi_extra/ so a rerun only redoes what is missing:
  1. questions  Kimi writes 14 original exam-style questions per subject (3 easy -> low, 6 medium -> medium,
                5 hard -> high), each with an answer key. Mixed multiple choice and short open answers; never MMLU.
  2. answers    Kimi answers each question alone at reasoning_effort "low"; we keep its answer and thinking trace.
  3. judge      Kimi checks the answer against the key; wrong answers are dropped.
  4. rewrite    Few-shot: real gpt-oss-20b thinking traces at the row's effort (andyrdt rollouts) + Kimi's trace;
                Kimi rewrites the trace in gpt-oss style within the effort's token budget.
  5. rows       general.py's row format, general.py's checks, 12-word shingle overlap vs MMLU test/validation.

Model: moonshotai/Kimi-K3.1-Pro on Nebius Token Factory (modified MIT). Key NEBIUS_API_KEY in .env.
Run: python -I Datasets/Dataset_G/kimi_extra.py [--subjects formal_logic] [--limit 2]
"""
import argparse, hashlib, json, random, re, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMP = HERE.parents[1]
sys.path.insert(0, str(COMP / "Examiner"))
import llm  # noqa: E402

import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("dataset_g_v5", HERE / "v5.py")
V5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V5)   # v5 brings general.py (G), v4 shingles and the MMLU reference
G = V5.G

BASE, MODEL, KEY = "https://api.tokenfactory.nebius.com/v1", "moonshotai/Kimi-K3.1-Pro", "NEBIUS_API_KEY"
SOURCE_RUN = f"{MODEL} via Nebius Token Factory, 2026-12-06"
RAWK, OUT = G.RAW / "kimi_extra", G.DATA / "kimi_extra"
SEED = 20261206
SUBJECTS = {
    "formal_logic": "formal logic (propositional and predicate logic, validity, truth tables, translation into symbols)",
    "high_school_mathematics": "high-school mathematics (algebra, functions, geometry, probability, counting)",
    "electrical_engineering": "electrical engineering (circuits, machines, power, electronics, signals, measurements)",
    "public_relations": "public relations (theory, models, campaigns, ethics, media relations, research, history)",
    "high_school_statistics": "high-school statistics (sampling, distributions, inference, regression, experiments)",
    "security_studies": "security studies (international security theory, deterrence, arms control, human security)",
    # added 6 Dec on the user's request (same 3/6/5 split)
    "virology": "virology (virus structure, replication, classification, epidemiology, vaccines, antivirals)",
    "jurisprudence": "jurisprudence (legal positivism, natural law, legal realism, theories of rights, justice and legal reasoning)",
    "abstract_algebra": "abstract algebra (groups, subgroups, homomorphisms, rings, ideals, fields, polynomial rings)",
    "college_physics": "college physics (mechanics, electromagnetism, thermodynamics, waves, optics, modern physics)"}
PLAN = ["low"] * 3 + ["medium"] * 6 + ["high"] * 5                       # 14 per subject, easy -> hard
BUDGET = {"low": 40, "medium": 300, "high": 700}                         # thinking tokens, from gpt-oss medians
SHOT_BAND = {"low": (8, 60), "medium": (150, 450), "high": (400, 1000)}  # tokens (chars/4) of the few-shot examples
SHOT_SOURCES = {"low": ["wildchat", "ultrachat"], "medium": ["gsm8k", "numina", "wildchat"],
                "high": ["gsm8k", "numina", "wildchat"]}


def ask(messages, effort="low", max_tokens=16000, temperature=0.6):
    body = {"model": MODEL, "messages": messages, "temperature": temperature, "max_tokens": max_tokens,
            "reasoning_effort": effort}
    r = llm.chat(BASE, llm.key(KEY), body)
    m = r["choices"][0]["message"]
    return {"content": (m.get("content") or "").strip(),
            "reasoning": (m.get("reasoning_content") or m.get("reasoning") or "").strip(),
            "finish": r["choices"][0].get("finish_reason"), "usage": r.get("usage", {})}


def cache(name):
    f = RAWK / f"{name}.jsonl"
    return f, {d["id"]: d for d in G.jl(f)} if f.exists() else {}


def put(f, d):
    f.parent.mkdir(parents=True, exist_ok=True)
    with f.open("a", encoding="utf-8") as h:
        h.write(json.dumps(d, ensure_ascii=False) + "\n")


def parse_json(text):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    return json.loads(text)


QUESTION_PROMPT = """Write 14 new, original exam-style questions on {desc}.
Order: questions 1-3 easy (one short step), 4-9 medium (a few steps), 10-14 hard (several steps of careful reasoning).
Mix formats: about 9 multiple-choice questions with four options labelled A-D (exactly one correct), and about 5
short open questions with one exact short answer (a number, expression, term or short phrase).
Do not copy or paraphrase questions from MMLU or other public benchmarks or textbooks; write them yourself.
Each question must be self-contained, unambiguous and have one correct answer.
Return only a JSON array of 14 objects: {{"question": str, "options": [4 str] or null, "answer": str}},
where answer is the letter for multiple choice, else the exact short answer."""


def questions(subjects):
    f, done = cache("questions")
    for s in subjects:
        if s in done:
            continue
        r = ask([{"role": "user", "content": QUESTION_PROMPT.format(desc=SUBJECTS[s])}], effort="medium")
        qs = parse_json(r["content"])
        assert len(qs) == 14 and all(q["question"] and q["answer"] for q in qs), f"{s}: bad question list"
        put(f, {"id": s, "questions": qs, "usage": r["usage"]})
        done[s] = {"questions": qs}
        print(f"questions {s}: {sum(bool(q['options']) for q in qs)} multiple choice, usage {r['usage']}")
    return {s: done[s]["questions"] for s in subjects}


def prompt_text(q):
    if not q.get("options"):
        return q["question"].strip()
    return q["question"].strip() + "\n\n" + "\n".join(f"{l}. {o}" for l, o in zip("ABCD", q["options"]))


JUDGE_PROMPT = """Question:
{q}

Answer key: {key}

Response:
{a}

Does the response's final answer agree with the answer key? Reply with exactly YES or NO."""


def answers(qs, limit):
    fa, ans = cache("answers")
    fj, jud = cache("judge")
    for s, lst in qs.items():
        for i, q in enumerate(lst[:limit]):
            qid = f"{s}-{i:02d}"
            if qid not in ans:
                r = ask([{"role": "user", "content": prompt_text(q)}], effort="low")
                ans[qid] = {"id": qid, "subject": s, "effort": PLAN[i], "prompt": prompt_text(q), "key": q["answer"], **r}
                put(fa, ans[qid])
            a = ans[qid]
            if qid not in jud and a["content"]:
                r = ask([{"role": "user", "content": JUDGE_PROMPT.format(q=a["prompt"], key=a["key"], a=a["content"])}],
                        effort="low", max_tokens=4000, temperature=0)
                jud[qid] = {"id": qid, "ok": r["content"].strip().upper().startswith("YES"), "raw": r["content"][:50],
                            "usage": r["usage"]}
                put(fj, jud[qid])
            print(f"  {qid} [{a['effort']}] think {len(a['reasoning']) // 4} tok, answer {len(a['content']) // 4} tok, "
                  f"finish {a['finish']}, correct {jud.get(qid, {}).get('ok')}")
    return ans, jud


def shots(rng):
    """Two real gpt-oss-20b (question, thinking) pairs per effort, inside the effort's length band."""
    import pyarrow.parquet as pq
    out = {}
    for e, srcs in SHOT_SOURCES.items():
        lo, hi = SHOT_BAND[e]
        pool = []
        for src in srcs:
            for o in pq.read_table(G.RAW / V5.GEN_SOURCES[src][0]).to_pylist():
                t = o["assistant_thinking"] or ""
                if (o["system_reasoning_effort"] == e and V5.usable(src, o) and lo <= len(t) // 4 <= hi
                        and len(o["user_content"]) < 700):
                    pool.append({"source": src, "question": o["user_content"].strip(), "thinking": t.strip()})
        out[e] = rng.sample(pool, 2)
    return out


REWRITE_PROMPT = """Below are examples of how the model gpt-oss-20b thinks before it answers, at reasoning effort "{effort}".
Notice its style: plain, terse sentences, often starting with "We need to" or "Let's", working step by step,
no headings, no markdown, no bullet lists, no self-praise, checking only what matters.

{examples}

Now rewrite the following reasoning trace (written by another model) in the style of gpt-oss-20b.
Keep the same reasoning path and the same final conclusion ({key_note}). Drop repetition and detours.
Length: about {budget} tokens (about {words} words); never more than {cap} words.
Return only the rewritten reasoning, nothing else.

Question:
{q}

Reasoning trace to rewrite:
{trace}"""


def rewrite(ans, jud, shot):
    f, done = cache("rewrite")
    for qid, a in ans.items():
        if qid in done or not jud.get(qid, {}).get("ok"):
            continue
        e = a["effort"]
        ex = "\n\n".join(f"Example {n + 1}\nQuestion:\n{x['question']}\n\ngpt-oss-20b reasoning:\n{x['thinking']}"
                         for n, x in enumerate(shot[e]))
        words = round(BUDGET[e] * 0.75)
        body = REWRITE_PROMPT.format(effort=e, examples=ex, key_note=f"answer: {a['key']}", budget=BUDGET[e],
                                     words=words, cap=words * 2, q=a["prompt"], trace=a["reasoning"] or a["content"])
        r = ask([{"role": "user", "content": body}], effort="low", max_tokens=8000, temperature=0.3)
        done[qid] = {"id": qid, "thinking": r["content"], "usage": r["usage"]}
        put(f, done[qid])
        print(f"  rewrite {qid} [{e}] {len(a['reasoning']) // 4} -> {len(r['content']) // 4} tok (budget {BUDGET[e]})")
    return done


def norm(t):
    return " ".join(re.findall(r"\w+", t.lower()))


def mmlu_near():
    """Stricter than the 12-word shingles, which miss short questions: True if the question text is an exact,
    8-word-run or close fuzzy match (difflib ratio >= 0.7) of any MMLU test/validation question."""
    import difflib, pyarrow.parquet as pq
    qs = [norm(x["question"]) for s in ("test", "validation")
          for x in pq.read_table(V5.MMLU / f"{s}-00000-of-00001.parquet", columns=["question"]).to_pylist()]
    exact, sh8 = set(qs), set().union(*(V5.V4.shingles(q, 8) for q in qs))

    def hit(question):
        q = norm(question)
        if q in exact or V5.V4.shingles(q, 8) & sh8:
            return True
        m = difflib.SequenceMatcher(autojunk=False)
        m.set_seq2(q)
        for r in qs:   # shortcut: 84 x ~15k pairs, fine; use an index if this grows to thousands of rows
            if abs(len(r) - len(q)) < 0.3 * len(q):
                m.set_seq1(r)
                if m.real_quick_ratio() >= 0.7 and m.quick_ratio() >= 0.7 and m.ratio() >= 0.7:
                    return True
        return False
    return hit


def rows(ans, jud, rw, qs):
    mref, near, out, why = V5.mmlu_ref(), mmlu_near(), [], Counter()
    for qid, a in sorted(ans.items()):
        if not jud.get(qid, {}).get("ok"):
            why["wrong or unjudged answer"] += 1
            continue
        t = rw.get(qid, {}).get("thinking", "")
        if not t or len(t) // 4 > BUDGET[a["effort"]] * 3:
            why["rewrite missing or far over budget"] += 1
            continue
        o = {"user_content": a["prompt"], "assistant_content": a["content"], "assistant_thinking": t,
             "system_reasoning_effort": a["effort"]}
        p = G.problem(o)
        if p:
            why[p] += 1
            continue
        if V5.V4.shingles(a["prompt"] + " " + a["content"]) & mref:
            why["MMLU overlap"] += 1
            continue
        if near(qs[a["subject"]][int(qid[-2:])]["question"]):
            why["MMLU near-duplicate question"] += 1
            continue
        out.append({"messages": [{"role": "user", "content": a["prompt"]},
                                 {"role": "assistant", "content": a["content"], "thinking": t}],
                    "reasoning_effort": a["effort"],
                    "case_id": f"kimi-{a['subject']}-{hashlib.sha256(a['prompt'].encode()).hexdigest()[:12]}",
                    "kind": "general-kimi", "split": "train", "source_run": SOURCE_RUN, "wrong_vs_gold": []})
    G.write_jl(OUT / "train.jsonl", out)
    print(f"kimi_extra train: {len(out)} rows, efforts {dict(Counter(r['reasoning_effort'] for r in out))}, "
          f"dropped {dict(why)}")


def usage():
    tot = Counter()
    for name in ("questions", "answers", "judge", "rewrite"):
        for d in cache(name)[1].values():
            tot.update({k: v for k, v in (d.get("usage") or {}).items() if isinstance(v, int)})
    print(f"total usage: {dict(tot)}")


def self_check():
    assert len(PLAN) == 14 and Counter(PLAN) == {"low": 3, "medium": 6, "high": 5}
    assert parse_json('```json\n[{"a": 1}]\n```') == [{"a": 1}]
    assert prompt_text({"question": "Q?", "options": ["x", "y", "z", "w"]}).endswith("D. w")
    print("self-check ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="*", default=list(SUBJECTS))
    ap.add_argument("--limit", type=int, default=14, help="questions per subject to answer (smoke test)")
    ap.add_argument("--self-check", action="store_true")
    a = ap.parse_args()
    if a.self_check:
        return self_check()
    llm.keep_alive()
    qs = questions(a.subjects)
    ans, jud = answers(qs, a.limit)
    rw = rewrite(ans, jud, shots(random.Random(SEED)))
    rows(ans, jud, rw, qs)
    usage()


if __name__ == "__main__":
    main()

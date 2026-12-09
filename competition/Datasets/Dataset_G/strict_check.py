"""Strict correctness check of the gpt-oss-extra rows (v6 Bravo, user request 6 Dec): "strictly check all the generated
dataset if the answer is correct". A second model family (Kimi, not gpt-oss) checks every kept row in two calls:

  1. solve   Kimi answers the question itself at effort high, temperature 0, key hidden; a Kimi judge call then
             says whether its answer agrees with the key (catches wrong keys).
  2. audit   Kimi at effort high sees the question, the key, gpt-oss-120b's thinking and answer, and returns JSON:
             key_correct, answer_correct (final answer right and matches the key), reasoning_sound (no wrong step or
             claim the answer relies on), thinking_agrees (the thinking ends at the same answer), note.

A row is flagged if the solve disagrees with the key or any audit field is false; flagged rows are reviewed by hand.
Cached in raw/gptoss_extra/strict_{solve,audit}.jsonl. Prints the flagged rows; writes nothing else.
Run: python -I Datasets/Dataset_G/strict_check.py [--limit 3]
"""
import argparse, importlib.util, json, re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("dataset_g_kimi_extra", HERE / "kimi_extra.py")
K = importlib.util.module_from_spec(spec)
spec.loader.exec_module(K)
G, llm = K.G, K.llm
RAWG, DATA = G.RAW / "gptoss_extra", G.DATA / "gptoss_extra"
MAX_TOKENS = 16000   # Kimi solve and audit; hard_extra.py raises it for its harder questions

AUDIT_PROMPT = """You are a strict exam grader. Check the response below with care; do not trust it or the answer key.
Work the question out yourself first.

Question:
{q}

Answer key (written by another model, may be wrong): {key}

Response thinking:
{t}

Response final answer:
{a}

Return only JSON:
{{"key_correct": true/false (is the answer key itself the correct answer?),
 "answer_correct": true/false (is the response's final answer correct AND the same as the key?),
 "reasoning_sound": true/false (false if the final answer states or relies on any wrong fact, step or calculation),
 "thinking_agrees": true/false (does the thinking reach the same final answer as the final answer?),
 "note": "one sentence; say what is wrong if anything is false"}}"""


def load(f):
    return {d["id"]: d for d in G.jl(f)} if f.exists() else {}


def items(limit):
    keys = {}
    for s, d in K.cache("questions")[1].items():
        for i, q in enumerate(d["questions"]):
            keys[K.prompt_text(q)] = (f"{s}-{i:02d}", q["answer"])
    out = []
    for r in G.jl(DATA / "train.jsonl")[:limit]:
        qid, key = keys[r["messages"][0]["content"]]   # KeyError = row not from the cached questions
        a = r["messages"][1]
        out.append({"id": qid, "prompt": r["messages"][0]["content"], "key": key, "content": a["content"],
                    "thinking": a["thinking"]})
    return out


def solve(it, judge_prompt=None):   # judge_prompt: hard_extra.py's multipart variant
    try:
        s = K.ask([{"role": "user", "content": it["prompt"]}], effort="high", temperature=0, max_tokens=MAX_TOKENS)
        j = K.ask([{"role": "user", "content": (judge_prompt or K.JUDGE_PROMPT).format(q=it["prompt"], key=it["key"], a=s["content"])}],
                  effort="low", max_tokens=4000, temperature=0)
    except (RuntimeError, KeyError, IndexError) as e:
        print(f"  solve {it['id']} failed: {str(e)[:200]}")
        return None
    return {"id": it["id"], "answer": s["content"], "agrees_key": j["content"].upper().startswith("YES"),
            "usage": [s["usage"], j["usage"]]}


def audit(it):
    try:
        r = K.ask([{"role": "user", "content": AUDIT_PROMPT.format(q=it["prompt"], key=it["key"], t=it["thinking"],
                                                                   a=it["content"])}], effort="high", temperature=0, max_tokens=MAX_TOKENS)
        try:
            v = K.parse_json(r["content"])
        except ValueError:   # LaTeX in the note, e.g. "\frac": escape lone backslashes and parse again
            v = K.parse_json(re.sub(r'\\(?![\\"/bfnrtu])', r"\\\\", r["content"]))
        assert all(isinstance(v.get(k), bool) for k in ("key_correct", "answer_correct", "reasoning_sound", "thinking_agrees"))
    except (RuntimeError, KeyError, IndexError, ValueError, AssertionError) as e:
        print(f"  audit {it['id']} failed: {str(e)[:200]}")
        return None
    return {"id": it["id"], **v, "usage": r["usage"]}


def run(fn, name, todo, workers):
    f = RAWG / f"strict_{name}.jsonl"
    done = load(f)
    with ThreadPoolExecutor(workers) as pool:
        for d in pool.map(fn, [it for it in todo if it["id"] not in done]):
            if d:
                done[d["id"]] = d
                K.put(f, d)
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    llm.keep_alive()
    todo = items(a.limit)
    sol, aud = run(solve, "solve", todo, a.workers), run(audit, "audit", todo, a.workers)
    fields = ("key_correct", "answer_correct", "reasoning_sound", "thinking_agrees")
    flagged, missing = [], [it["id"] for it in todo if it["id"] not in sol or it["id"] not in aud]
    for it in todo:
        s, d = sol.get(it["id"]), aud.get(it["id"])
        if s and d and (not s["agrees_key"] or not all(d[k] for k in fields)):
            flagged.append(it["id"])
            print(f"FLAG {it['id']} key {it['key']} | kimi solve agrees with key: {s['agrees_key']} | "
                  + " ".join(f"{k}={d[k]}" for k in fields) + f"\n  note: {d['note']}\n  kimi answer end: "
                  + s["answer"][-200:].replace("\n", " "))
    print(f"checked {len(todo) - len(missing)}/{len(todo)}, flagged {len(flagged)}, missing {missing}")


if __name__ == "__main__":
    main()

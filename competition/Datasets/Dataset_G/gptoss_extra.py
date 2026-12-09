"""gpt-oss-extra (v6 Bravo, user request 6 Dec): the same 140 questions as kimi_extra.py (v6 Alpha), but the answer
and the thinking are gpt-oss-120b's own (user choice after pilot_v6b.py: same family and voice as gpt-oss-20b, but
stronger), so the SFT rows stay close to the base model's own distribution. No Kimi text in the rows.

Steps, each cached in raw/gptoss_extra/ so a rerun only redoes what is missing:
  1. questions  reused from raw/kimi_extra/questions.jsonl (Kimi-written, with answer keys); no new calls.
  2. answers    gpt-oss-120b (OpenRouter) answers each question at the row's own effort (3 low / 6 medium / 5 high
                per subject), temperature 1.0 (user choice, like v4); up to --tries samples until one is judged correct.
  3. judge      gpt-oss-120b checks the answer against the key (kimi_extra.py's judge prompt); wrong answers dropped.
  4. rows       no rewrite: the thinking is gpt-oss-120b's real trace. kimi_extra.py's checks (general.py problems,
                12-word shingles vs MMLU, strict MMLU near-duplicate check).

Run: python -I Datasets/Dataset_G/gptoss_extra.py [--subjects formal_logic] [--limit 2]
"""
import argparse, hashlib, importlib.util, json, sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("dataset_g_kimi_extra", HERE / "kimi_extra.py")
K = importlib.util.module_from_spec(spec)
spec.loader.exec_module(K)
G, V5, llm = K.G, K.V5, K.llm

BASE, MODEL, KEY = "https://openrouter.ai/api/v1", "openai/gpt-oss-120b", "OPENROUTER_API_KEY"
SOURCE_RUN = f"openrouter:{MODEL} (answer, thinking, judge), questions moonshotai/Kimi-K3.1-Pro (Nebius), 2026-12-06"
RAWG, OUT = G.RAW / "gptoss_extra", G.DATA / "gptoss_extra"


def cache(name):
    f = RAWG / f"{name}.jsonl"
    return f, {d["id"]: d for d in G.jl(f)} if f.exists() else {}


def answer(item, temperature=1.0, model=MODEL, max_tokens=16000):
    body = {"model": model, "messages": [{"role": "user", "content": item["prompt"]}], "temperature": temperature,
            "reasoning_effort": item["effort"]}
    if max_tokens:   # None: no cap, the provider's own limit (hard_extra.py)
        body["max_tokens"] = max_tokens
    try:
        r = llm.chat(BASE, llm.key(KEY), body)
        m = r["choices"][0]["message"]
    except (RuntimeError, KeyError, IndexError, TypeError) as e:
        return {**item, "error": str(e)[:200]}
    return {**item, "content": (m.get("content") or "").strip(),
            "reasoning": (m.get("reasoning_content") or m.get("reasoning") or "").strip(),
            "finish": r["choices"][0].get("finish_reason"), "usage": r.get("usage", {}),
            "served_by": r.get("provider")}


def judge(a, prompt=None):
    """prompt: a JUDGE_PROMPT variant (hard_extra.py's multipart one); default kimi_extra's."""
    body = {"model": MODEL, "temperature": 0, "max_tokens": 4000, "reasoning_effort": "low", "messages": [
        {"role": "user", "content": (prompt or K.JUDGE_PROMPT).format(q=a["prompt"], key=a["key"], a=a["content"])}]}
    try:
        r = llm.chat(BASE, llm.key(KEY), body)
    except RuntimeError as e:   # not cached, so the next run judges it again
        print(f"  judge {a['id']} failed: {str(e)[:200]}")
        return None
    c = (r["choices"][0]["message"].get("content") or "").strip()
    return {"id": a["id"], "ok": c.upper().startswith("YES"), "raw": c[:50], "usage": r.get("usage", {})}


def generate(qs, limit, tries, workers):
    """Round t answers every question that has no correct sample yet; answer ids are <question>-t<t>."""
    fa, ans = cache("answers")
    fj, jud = cache("judge")
    for t in range(tries):
        good = {i.rsplit("-t", 1)[0] for i, j in jud.items() if j["ok"]}
        todo = [{"id": f"{s}-{i:02d}-t{t}", "qid": f"{s}-{i:02d}", "subject": s, "effort": K.PLAN[i],
                 "prompt": K.prompt_text(q), "key": q["answer"]}
                for s, lst in qs.items() for i, q in enumerate(lst[:limit])
                if f"{s}-{i:02d}" not in good and f"{s}-{i:02d}-t{t}" not in ans]
        with ThreadPoolExecutor(workers) as pool:
            for a in pool.map(answer, todo):
                if "error" in a:
                    print(f"  {a['id']} failed: {a['error']}")
                    continue
                ans[a["id"]] = a
                K.put(fa, a)
        need = [a for i, a in ans.items() if i not in jud and a.get("content")]
        with ThreadPoolExecutor(workers) as pool:
            for j in pool.map(judge, need):
                if j is None:
                    continue
                jud[j["id"]] = j
                K.put(fj, j)
        ok = len({i.rsplit("-t", 1)[0] for i, j in jud.items() if j["ok"]})
        print(f"round {t}: answered {len(todo)}, questions with a correct answer {ok}/{sum(len(l[:limit]) for l in qs.values())}")
    return ans, jud


def rows(ans, jud, qs):
    mref, near, out, why = V5.mmlu_ref(), K.mmlu_near(), [], Counter()
    # strict_check.py (Kimi re-solve + strict audit): drop rows whose key, answer or reasoning failed it
    sol, aud = cache("strict_solve")[1], cache("strict_audit")[1]
    fails = {i for i, d in aud.items() if not all(d[k] for k in ("key_correct", "answer_correct", "reasoning_sound", "thinking_agrees"))}
    fails |= {i for i, d in sol.items() if not d["agrees_key"]}
    first = {}
    for i in sorted(ans):   # the first correct sample per question
        if jud.get(i, {}).get("ok"):
            first.setdefault(ans[i]["qid"], ans[i])
    why["no correct sample"] = sum(len(l) for l in qs.values()) - len(first)
    for qid, a in sorted(first.items()):
        o = {"user_content": a["prompt"], "assistant_content": a["content"], "assistant_thinking": a["reasoning"],
             "system_reasoning_effort": a["effort"]}
        p = G.problem(o) or ("cut off" if a["finish"] != "stop" else None)
        if p:
            why[p] += 1
            continue
        if V5.V4.shingles(a["prompt"] + " " + a["content"]) & mref:
            why["MMLU overlap"] += 1
            continue
        if near(qs[a["subject"]][int(qid[-2:])]["question"]):
            why["MMLU near-duplicate question"] += 1
            continue
        if qid in fails:
            why["strict check failed"] += 1
            continue
        out.append({"messages": [{"role": "user", "content": a["prompt"]},
                                 {"role": "assistant", "content": a["content"], "thinking": a["reasoning"]}],
                    "reasoning_effort": a["effort"],
                    "case_id": f"gptoss-{a['subject']}-{hashlib.sha256(a['prompt'].encode()).hexdigest()[:12]}",
                    "kind": "general-gptoss", "split": "train", "source_run": SOURCE_RUN, "wrong_vs_gold": []})
    G.write_jl(OUT / "train.jsonl", out)
    tok = {e: sorted(len(r["messages"][1]["thinking"]) // 4 for r in out if r["reasoning_effort"] == e) for e in K.BUDGET}
    print(f"gptoss_extra train: {len(out)} rows, efforts {dict(Counter(r['reasoning_effort'] for r in out))}, "
          f"median thinking tokens {({e: v[len(v) // 2] for e, v in tok.items() if v})}, dropped {dict(why)}")
    usage = Counter()
    for name in ("answers", "judge"):
        for d in cache(name)[1].values():
            usage.update({f"{name}_{k}": v for k, v in (d.get("usage") or {}).items() if isinstance(v, (int, float))})
    print(f"total usage: {dict(usage)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="*", default=list(K.SUBJECTS))
    ap.add_argument("--limit", type=int, default=14, help="questions per subject (smoke test)")
    ap.add_argument("--tries", type=int, default=3, help="samples per question until one is judged correct")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    llm.keep_alive()
    _, done = K.cache("questions")
    qs = {s: done[s]["questions"] for s in a.subjects}
    assert all(len(v) == 14 for v in qs.values()), "kimi_extra questions missing: run kimi_extra.py first"
    ans, jud = generate(qs, a.limit, a.tries, a.workers)
    rows(ans, jud, {s: v[:a.limit] for s, v in qs.items()})


if __name__ == "__main__":
    main()

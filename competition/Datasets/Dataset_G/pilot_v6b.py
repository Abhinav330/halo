"""v6 Bravo pilot (user request 6 Dec): one question, two ways of writing the SFT trace.

  A  Kimi solves at reasoning_effort "high" (temperature 1.0, answer key hidden), then Kimi condenses its own high
     thinking into gpt-oss-20b style (few-shot real gpt-oss traces of the row's effort, temperature 1.0) inside a
     strict length band taken from real gpt-oss medians; out-of-band summaries are retried.
  B-E gpt-oss answers itself at the row's effort, up to 3 tries until judged correct: B 20b t=0.3, C/D/E 120b t=0.3/0.6/1.0.
Both are judged against the key by Kimi (kimi_extra.py's judge). Output: raw/pilot_v6b/<qid>.json

Run: python -I Datasets/Dataset_G/pilot_v6b.py --qid college_physics-04
"""
import argparse, importlib.util, json, random
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("dataset_g_kimi_extra", HERE / "kimi_extra.py")
K = importlib.util.module_from_spec(spec)
spec.loader.exec_module(K)
G = K.G
spec = importlib.util.spec_from_file_location("dataset_g_gptoss_extra", HERE / "gptoss_extra.py")
GO = importlib.util.module_from_spec(spec)
spec.loader.exec_module(GO)

BAND = {"low": (8, 40), "medium": (300, 550), "high": (900, 1600)}   # thinking tokens (chars/4); gpt-oss medians 13/411/1327
OUT = G.RAW / "pilot_v6b"

SUMMARY_PROMPT = """Below are examples of how the model gpt-oss-20b thinks before it answers, at reasoning effort "{effort}".
Study them closely and copy the voice exactly: plain terse sentences, often starting with "We need to", "Let's",
"So", "Compute", working step by step, writing the arithmetic inline, sometimes checking a step ("Check:", "Wait,"),
no headings, no markdown, no bullet lists, no LaTeX blocks, no self-praise.

{examples}

Now condense the following reasoning (written by another model) into how gpt-oss-20b would think through the same
question. Explain each step the way gpt-oss does: say what is needed, write the formula, plug in the numbers, compute,
check the result against the options. Keep the reasoning path and the conclusion of the original; drop repetition,
detours and restarts. Do not mention the other model or that this is a rewrite.

STRICT LENGTH: between {lo_w} and {hi_w} words. Outside this range the output is rejected.
Return only the reasoning, nothing else.

Question:
{q}

Reasoning to condense:
{trace}"""


def words(t):
    return len(t.split())


def part_a(item, shot):
    e, (lo, hi) = item["effort"], BAND[item["effort"]]
    solve = K.ask([{"role": "user", "content": item["prompt"]}], effort="high", temperature=1.0)
    ex = "\n\n".join(f"Example {n + 1}\nQuestion:\n{x['question']}\n\ngpt-oss-20b reasoning:\n{x['thinking']}"
                     for n, x in enumerate(shot[e]))
    body = SUMMARY_PROMPT.format(effort=e, examples=ex, lo_w=round(lo * 0.75), hi_w=round(hi * 0.75),
                                 q=item["prompt"], trace=solve["reasoning"] or solve["content"])
    tries = []
    for _ in range(3):
        r = K.ask([{"role": "user", "content": body}], effort="low", max_tokens=8000, temperature=1.0)
        tries.append({"thinking": r["content"], "tokens": len(r["content"]) // 4, "usage": r["usage"]})
        if lo <= len(r["content"]) // 4 <= hi:
            break
    return {"solve": solve, "summaries": tries, "thinking": tries[-1]["thinking"], "answer": solve["content"],
            "in_band": lo <= tries[-1]["tokens"] <= hi}


def part_gptoss(item, model, temp, tag):
    """gpt-oss answers itself at the row's effort and the given temperature, up to 3 tries."""
    samples = []
    for t in range(3):
        a = GO.answer({**item, "id": f"{item['qid']}-{tag}{t}"}, temperature=temp, model=model)
        samples.append(a)
        if a.get("content") and GO.judge(a)["ok"]:
            return {"model": model, "temperature": temp, "samples": samples, "thinking": a["reasoning"], "answer": a["content"], "ok": True}
    return {"model": model, "temperature": temp, "samples": samples, "thinking": samples[-1].get("reasoning", ""),
            "answer": samples[-1].get("content", ""), "ok": False}


PARTS = {"B": ("openai/gpt-oss-20b", 0.3), "C": ("openai/gpt-oss-120b", 0.3), "D": ("openai/gpt-oss-120b", 0.6), "E": ("openai/gpt-oss-120b", 1.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qid", default="college_physics-04")
    a = ap.parse_args()
    s, i = a.qid.rsplit("-", 1)
    q = K.cache("questions")[1][s]["questions"][int(i)]
    item = {"qid": a.qid, "subject": s, "effort": K.PLAN[int(i)], "prompt": K.prompt_text(q), "key": q["answer"]}
    f = OUT / f"{a.qid}.json"
    res = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"item": item}   # parts already run are kept
    if "A" not in res:
        res["A"] = part_a(item, K.shots(random.Random(K.SEED)))
        res["A"]["ok"] = GO.judge({"id": "A", "prompt": item["prompt"], "key": item["key"],
                                   "content": res["A"]["answer"]})["ok"]
    for tag, (model, temp) in PARTS.items():
        if tag not in res:
            res[tag] = part_gptoss(item, model, temp, tag.lower())
    OUT.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    A = res["A"]
    print(f"QUESTION [{item['effort']}] key {item['key']}\n{item['prompt']}\n")
    print(f"A Kimi high thinking {len(A['solve']['reasoning']) // 4} tok -> summary "
          f"{[t['tokens'] for t in A['summaries']]} tok (band {BAND[item['effort']]}), correct {A['ok']}")
    for tag in PARTS:
        p = res[tag]
        print(f"{tag} {PARTS[tag][0]} t={PARTS[tag][1]} tries {len(p['samples'])}, thinking {len(p['thinking']) // 4} tok, correct {p['ok']}")
    print(f"saved {f}")


if __name__ == "__main__":
    main()


"""Which API settings change how long DeepSeek thinks, and what does that do to the score?

Three train cases, the normal prompt, one setting changed at a time, three repeats each: the repeats show how much the
length varies by luck alone, so a setting only counts if it moves the length by more than that.

    uv run python Datasets/Dataset_C/tune.py --self-test    # free
    uv run python Datasets/Dataset_C/tune.py                # paid (Nebius): 72 calls, about $0.80

Replies, with the settings that made them, go to tune.jsonl. A re-run makes only the missing calls.
"""
import json, statistics as st, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "Examiner"))
import examiner as ex
import llm
import prompt_test as pt

CASES = ("s3333-0001", "s3333-0013", "s3333-0037")    # normal (most common), clean (long thinking), subtle trap (most errors)
REPEATS = 3
BASE = {"temperature": 1.0, "reasoning_effort": "low", "max_tokens": 16000}
effort = lambda n: {"reasoning_effort": None, "chat_template_kwargs": {"thinking": True, "reasoning_effort": n}}
SETTINGS = {                                          # changes to BASE; None takes a field out
    "baseline": {},
    "effort 1": effort(1),
    "effort 100": effort(100),
    "temperature 0.3": {"temperature": 0.3},
    "top_p 0.8": {"top_p": 0.8},
    "budget 3000": {"thinking_token_budget": 3000},
    "budget 1500": {"thinking_token_budget": 1500},
    "thinking off": {"reasoning_effort": "none"},
}


def params(name):
    return {k: v for k, v in {**BASE, **SETTINGS[name]}.items() if v is not None}


def ask(case, name, rep, api_key):
    p = params(name)
    r = llm.chat(pt.URL, api_key, {"model": pt.MODEL, "messages": ex.prompt(case), **p}, timeout=420)
    msg = r["choices"][0]["message"]
    return {"setting": name, "params": p, "case_id": case["case_id"], "rep": rep, "output": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
            "finish_reason": r["choices"][0].get("finish_reason"), "usage": r["usage"]}


def key_of(r):
    return r["setting"], json.dumps(r["params"], sort_keys=True), r["case_id"], r["rep"]


def report(cases, rows):
    print(f"\n{'setting':<17}{'runs':>5}{'thinking':>10}{'shortest':>10}{'longest':>9}  {'per case':<22}{'score':>7}{'valid':>7}"
          f"{'right':>7}{'TP/FP/FN/TN':>15}{'cut':>5}{'clean end':>11}{'cost':>8}")
    for name in SETTINGS:
        mine = [r for r in rows if r["setting"] == name]
        if not mine:
            continue
        think = [pt.thinking_tokens(r) for r in mine]
        per = [round(st.mean(pt.thinking_tokens(r) for r in mine if r["case_id"] == c)) for c in CASES
               if any(r["case_id"] == c for r in mine)]
        res = [ex.score(cases[r["case_id"]], r["output"]) for r in mine]
        s = ex.summarize(res)
        pairs = [(g in ex.FLAGGED, p in ex.FLAGGED) for x in res if x["valid"] for g, p in x["pairs"]]
        conf = "/".join(str(pairs.count(k)) for k in ((True, True), (False, True), (True, False), (False, False)))
        clean = sum(r["reasoning"].rstrip().endswith((".", "!", "?", "}", ")", "`", ":")) for r in mine)
        cost = sum(r["usage"]["prompt_tokens"] * .3 + r["usage"]["completion_tokens"] * 1.2 for r in mine) / 1e6
        print(f"{name:<17}{len(mine):>5}{st.mean(think):>10.0f}{min(think):>10.0f}{max(think):>9.0f}  {' '.join(map(str, per)):<22}"
              f"{s['score']:>7.3f}{s['valid_rate']:>7.2f}{s['accuracy']:>7.3f}{conf:>15}"
              f"{sum(r['finish_reason'] == 'length' for r in mine):>5}{clean:>11}{cost:>8.3f}")
    print("per case = average thinking for", ", ".join(CASES), "; right and TP/FP/FN/TN cover valid reports only;\n"
          "clean end = the thinking ends with a finished sentence")


def self_test(cases):
    assert params("baseline") == BASE
    assert "reasoning_effort" not in params("effort 1") and params("effort 1")["chat_template_kwargs"]["reasoning_effort"] == 1
    assert params("budget 1500") == {**BASE, "thinking_token_budget": 1500}
    sent = []
    usage = {"prompt_tokens": 5, "completion_tokens": 9, "completion_tokens_details": {"reasoning_tokens": 4}}
    llm.chat = lambda url, key, body, timeout: sent.append(body) or {"choices": [{"finish_reason": "stop", "message": {
        "content": json.dumps(ex.gold_report(cases[CASES[0]])), "reasoning_content": "Done."}}], "usage": usage}
    row = ask(cases[CASES[0]], "top_p 0.8", 0, "none")
    assert sent[0]["top_p"] == 0.8 and sent[0]["messages"] == ex.prompt(cases[CASES[0]]) and key_of(json.loads(json.dumps(row))) == key_of(row)
    report(cases, [row])
    print("self-test passed")


def main():
    cases = {c["case_id"]: c for c in ex.read_jsonl(ex.DATASETS / "Dataset_B" / "data" / "train.jsonl") if c["case_id"] in CASES}
    assert len(cases) == len(CASES)
    if "--self-test" in sys.argv:
        return self_test(cases)
    path = HERE / "tune.jsonl"
    rows = ex.read_jsonl(path) if path.exists() else []
    done = set(map(key_of, rows))
    todo = [(cases[c], n, rep) for rep in range(REPEATS) for n in SETTINGS for c in CASES
            if (n, json.dumps(params(n), sort_keys=True), c, rep) not in done]
    print(f"{len(rows)} replies saved before, {len(todo)} calls to make")
    llm.keep_alive()
    api_key, failed = llm.key("NEBIUS_API_KEY"), 0
    with ThreadPoolExecutor(12) as pool, path.open("a", encoding="utf-8", newline="\n") as f:
        for fut in as_completed([pool.submit(ask, *t, api_key) for t in todo]):
            try:
                row = fut.result()
            except (RuntimeError, KeyError, IndexError, TypeError) as e:
                failed += 1
                print("FAILED", str(e)[:200])
                continue
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
    report(cases, rows)
    if failed:
        sys.exit(f"{failed} calls failed; run the same command again")


if __name__ == "__main__":
    main()

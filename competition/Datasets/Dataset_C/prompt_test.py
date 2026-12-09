"""Compare teacher prompts for Dataset C: which one keeps the score with the shortest reasoning?

Every prompt in PROMPTS is the normal Examiner prompt plus some extra lines at the end. All of them get the same 5 train
cases, one per case kind, --repeats times each, with the settings of the DeepSeek baseline. The extra lines are for the
teacher only: Dataset C rows store the normal prompt. Never run this on the test split.

    uv run python Datasets/Dataset_C/prompt_test.py --self-test     # free, no calls
    uv run python Datasets/Dataset_C/prompt_test.py --repeats 1     # paid (Nebius): 35 calls
    uv run python Datasets/Dataset_C/prompt_test.py                 # paid: 3 repeats, 105 calls in total

Replies are saved in prompt_test.jsonl. A re-run makes only the missing calls; a prompt whose text changed runs again.
"""
import argparse, hashlib, json, sys, tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "Examiner"))
import examiner as ex
import llm
import run_eval

URL, MODEL = "https://api.tokenfactory.nebius.com/v1", "deepseek-ai/DeepSeek-V4.1-Flash-1017"
TIMEOUT = 420    # seconds; replies of up to 16,000 tokens take about 4 minutes, and a dead connection should not block for 15
SAMPLING = {"temperature": 1.0, "reasoning_effort": "low"}       # as in the baselines; --effort and --temperature change it
PROMPTS = {
    "current": "",
    "brief": """Keep your reasoning brief. For each requirement, write one short line: ID, the deciding fact, the status.
Do not draft quotes, rationales, remediations or JSON in your reasoning. Do not revisit a decision unless you find a
contradiction. Count the statuses once at the end.""",
    "checklist": """Reason in exactly three steps, then write the report:
1. Facts: in at most 5 short lines, the facts that decide which requirements apply (role, use area, conformity route).
2. Findings: one line per requirement, at most 20 words, as "ID | applies yes/no | deciding fact | status".
3. Counts: the number of findings with each status.
Write nothing else in your reasoning: no restating of the task, no drafts of the report, no second pass.""",
    "analyst": """Think like an experienced analyst who decides quickly. Clear requirements need only a few words. Spend more
words only where two statuses are both plausible, and then settle it in one or two sentences. Write the quotes,
rationales and remediations only in the final report, never in your reasoning.""",
    "visible": """For this task, ignore "Output the JSON object only". Your answer has two parts.
Part 1 is a short analysis in plain text:
- First, at most 4 short lines with the facts that decide which requirements apply (role, use area, conformity route).
- Then one line per requirement, in the order listed, as: ID | deciding fact, at most 20 words | status
- Last, one line with the number of findings for each status.
Then a line with only ===REPORT===
Part 2 is the JSON report. Its statuses and summary must match the analysis. Write nothing after it.""",
    "rich": """For this task, ignore "Output the JSON object only". Your answer has two parts.
Part 1 is an analysis in plain text, without headings:
- First, at most 5 short lines with the facts that decide which requirements apply (role, use area, conformity route).
- Then one line per requirement, in the order listed, as: ID | needs | text | status
  needs: what the requirement asks for, every element of it, in a few words.
  text: what the description says about exactly that, and which element is missing, weaker, or only planned. If it says
  nothing about it, write "silent". At most 45 words; for not_applicable and not_assessable only the reason, in a few words.
- Last, one line with the number of findings for each status.
Decide each status from the needs and text of its line:
- met only if the text shows every element. Reassuring words do not count: look for a limit, an exception, a part left
  out, or something that is only referred to, optional, informal or planned. If there is one, it is a gap.
- gap only if the text itself states something that falls short of this requirement.
- insufficient_information if the requirement applies and the text is silent on it, or shows part of it and says nothing
  about the rest. Silence is never a gap, and a shortfall in a related topic is not a shortfall here.
Then a line with only ===REPORT===
Part 2 is the JSON report. Its statuses and summary must match the analysis. Every evidence is one unbroken passage
copied character for character from the description. Write nothing after the report.""",
    "detailed": """For this task, ignore "Output the JSON object only". Your answer has two parts.
Part 1 is an analysis in plain text, without headings:
- First, at most 5 short lines with the facts that decide which requirements apply (role, use area, conformity route).
- Then one line per requirement, in the order listed, as: ID | what the description shows, and what is missing or weaker
  than the requirement asks, in 20 to 40 words | status
  For not_applicable and not_assessable, only the reason, in at most 12 words.
- Last, one line with the number of findings for each status.
If a requirement applies and the description is silent on it, the status is insufficient_information, not gap.
Then a line with only ===REPORT===
Part 2 is the JSON report, with only the fields shown above. Its statuses and summary must match the analysis. Write
nothing after it.""",
}
# "clear" = "detailed" plus a test for gap. Written after reading the lines DeepSeek got wrong twice on the 20 train cases of pick.py.
PROMPTS["clear"] = PROMPTS["detailed"] + """

How to choose between met, gap and insufficient_information. Check each line against this before you write its status:
- gap needs a sentence in the description that itself states the shortcoming: something is not done, is limited, is
  incomplete, is out of date or is only planned. That sentence is the evidence.
- If your reason is that something "is not described", "is not mentioned" or "only X is described", the description is
  silent on it, and the status is insufficient_information. This also holds when the description covers related topics in
  detail, or lists the contents of a document and the item is not in the list.
- met needs a passage that shows the thing itself. A passage on a related topic is not enough.
- Look for a stated limit before you write met. One stated shortcoming on the point the requirement asks for makes it a
  gap, even if the rest is in place and the tone is confident.
- A requirement with several parts: gap if a shortcoming is stated for any part; met if every part is shown; otherwise
  insufficient_information."""
# "clear63" = "clear" plus the Article 6(3) rule of the gold (Dataset_B/make_cases.applies): the teammate's step 4 (DECISION_LOG §13).
# DeepSeek passed 0 of 4 such cases with "clear". Dataset C's train, retry and eval runs use this prompt.
PROMPTS["clear63"] = PROMPTS["clear"] + """
- Article 6(3): if the description says the provider has assessed and documented that the system is not high-risk (for
  example, it only performs a narrow procedural task and does not profile people), accept that conclusion; do not judge
  whether it is right. Then every requirement for high-risk systems, for their providers and for their deployers is
  not_applicable. Only the requirements that apply because of the Article 6(3) conclusion itself (documenting the
  assessment, registering the system) and the duties of general-purpose AI model providers are still assessed."""
MARK ="===REPORT==="     # "visible", "rich" and "detailed" answers: the analysis before it becomes the student's reasoning


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def messages(case, extra):
    system, user = ex.prompt(case)
    return [system, {**user, "content": f"{user['content']}\n\n{extra}" if extra else user["content"]}]


def thinking_tokens(row):
    """As reported by the API, else estimated from the thinking's share of the text (not every model reports it)."""
    n = (row["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens")
    if n or not row["reasoning"]:
        return n or 0
    return row["usage"]["completion_tokens"] * len(row["reasoning"]) / len(row["reasoning"] + row["output"])


def split(row):
    """(reasoning to train on, its tokens, report). The analysis tokens are estimated from its share of the answer."""
    thinking = thinking_tokens(row)
    analysis, mark, rest = row["output"].partition(MARK)
    if not mark:
        return row["reasoning"], thinking, row["output"]
    answer_tokens = row["usage"]["completion_tokens"] - thinking
    return analysis.strip(), answer_tokens * len(analysis) / len(row["output"]), rest.strip()


def pick(cases):
    """The first case of each kind, so every prompt faces the normal, clean and trap cases."""
    first = {}
    for c in cases:
        first.setdefault(c["kind"], c)
    return list(first.values())


def ask(case, name, rep, api_key):
    r = llm.chat(URL, api_key, {"model": MODEL, "messages": messages(case, PROMPTS[name]), "max_tokens": 16000, **SAMPLING},
                 timeout=TIMEOUT)
    msg = r["choices"][0]["message"]
    return {"prompt": name, "prompt_sha": sha(PROMPTS[name]), "case_id": case["case_id"], "rep": rep,
            "output": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
            "finish_reason": r["choices"][0].get("finish_reason"), "usage": r["usage"]}


def key_of(row):
    return row["prompt"], row["prompt_sha"], row["case_id"], row["rep"]


def run(cases, repeats, path, api_key, workers=8):
    """Make the missing calls, then return the saved rows of this plan."""
    plan = {(n, sha(t), c["case_id"], rep): (c, n, rep) for n, t in PROMPTS.items() for c in cases for rep in range(repeats)}
    rows = ex.read_jsonl(path) if path.exists() else []
    todo = [v for k, v in plan.items() if k not in set(map(key_of, rows))]
    print(f"{len(plan) - len(todo)} replies saved before, {len(todo)} calls to make")
    failed = 0
    with ThreadPoolExecutor(workers) as pool, path.open("a", encoding="utf-8", newline="\n") as f:
        for fut in as_completed([pool.submit(ask, *t, api_key) for t in todo]):
            try:
                row = fut.result()
            except (RuntimeError, KeyError, IndexError, TypeError) as e:
                failed += 1
                print("FAILED", str(e)[:200])
                continue
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
    if failed:
        sys.exit(f"{failed} calls failed; run the same command again before comparing")
    return [r for r in rows if key_of(r) in plan]


def report(cases, rows):
    by_id = {c["case_id"]: c for c in cases}
    print(f"\n{'prompt':<11}{'runs':>5}{'score':>7}{'valid':>7}{'status':>8}{'rules':>7}{'false':>7}{'cut':>5}"
          f"{'reasoning':>11}{'trained':>9}{'output':>8}")
    table = {}
    for name in PROMPTS:
        mine = [r for r in rows if r["prompt"] == name]
        s = ex.summarize([ex.score(by_id[r["case_id"]], split(r)[2]) for r in mine])
        thinking = sum(map(thinking_tokens, mine)) / len(mine)
        trained = sum(split(r)[1] for r in mine) / len(mine)
        tokens = sum(r["usage"]["completion_tokens"] for r in mine) / len(mine)
        table[name] = {"score": s["score"], "reasoning": thinking}
        print(f"{name:<11}{len(mine):>5}{s['score']:>7.3f}{s['valid_rate']:>7.2f}{s['status']:>8.3f}{s['rules']:>7.2f}"
              f"{s['false_assurance']:>7.2f}{sum(r['finish_reason'] == 'length' for r in mine):>5}{thinking:>11.0f}{trained:>9.0f}{tokens:>8.0f}")
    print("reasoning = average reasoning tokens; trained = the part the student would learn as its reasoning; output = average tokens of reasoning plus report; "
          "cut = hit the token limit;\nstatus, rules and false (false assurance) cover valid reports only")
    return table


def self_test(cases):
    """The whole flow with a fake API: gold replies, so every prompt scores 1.0, and a second run makes no calls."""
    assert len({c["kind"] for c in cases}) == len(cases) == 5
    assert messages(cases[0], PROMPTS["current"]) == ex.prompt(cases[0])
    assert messages(cases[0], PROMPTS["brief"])[1]["content"].endswith(PROMPTS["brief"])
    row = {"output": f"a | b | met\n{MARK}\n{{}}", "reasoning": "long",
           "usage": {"completion_tokens": 30, "completion_tokens_details": {"reasoning_tokens": 5}}}
    assert split(row)[0] == "a | b | met" and 0 < split(row)[1] < 25 and split(row)[2] == "{}"
    assert split({**row, "output": "{}"}) == ("long", 5, "{}")
    assert thinking_tokens({"usage": {"completion_tokens": 10}, "reasoning": "abc", "output": "defghi" + "j"}) == 3
    sent = []
    reply = {"choices": [{"message": {"content": f"a | b | met\n{MARK}\n{{}}", "reasoning_content": "long"},
                          "finish_reason": "stop"}], "usage": row["usage"]}
    llm.chat = lambda url, api_key, body: sent.append(body["messages"]) or reply
    a = argparse.Namespace(model="m", base_url="", temperature=1.0, max_tokens=1, reasoning_effort="low", teacher_prompt="detailed")
    rec, err = run_eval.generate(cases[0], a, "none")       # the benchmark sends the same prompt and scores only the report
    assert not err and sent == [messages(cases[0], PROMPTS["detailed"])]
    assert (rec["output"], rec["analysis"], rec["reasoning"]) == ("{}", "a | b | met", "long")
    a.teacher_prompt = None
    rec, err = run_eval.generate(cases[0], a, "none")
    assert sent[1] == ex.prompt(cases[0]) and rec["output"].startswith("a | b") and "analysis" not in rec
    gold = {json.dumps(messages(c, t)): json.dumps(ex.gold_report(c)) for c in cases for t in PROMPTS.values()}
    calls = []

    def fake(url, api_key, body, timeout):
        calls.append(1)
        return {"choices": [{"message": {"content": gold[json.dumps(body["messages"])], "reasoning_content": "abc"},
                             "finish_reason": "stop"}], "usage": {"completion_tokens": 7, "completion_tokens_details": {"reasoning_tokens": 3}}}

    llm.chat = fake
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "out.jsonl"
        for _ in range(2):
            table = report(cases, run(cases, 2, path, "none"))
    assert len(calls) == len(PROMPTS) * 5 * 2, len(calls)
    assert all(t == {"score": 1.0, "reasoning": 3} for t in table.values()), table
    print("self-test passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeats", type=int, default=3, help="runs per prompt and case; one run is mostly noise")
    ap.add_argument("--model", default=MODEL, help="another Nebius model; its replies go to prompt_test_<model>.jsonl")
    ap.add_argument("--effort", type=int, help="DeepSeek V4.1's numeric effort, 1 to 100, instead of low")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--prompts", nargs="+", choices=PROMPTS, help="only these prompts")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    cases = pick(ex.read_jsonl(ex.DATASETS / "Dataset_B" / "data" / "train.jsonl"))
    if a.self_test:
        return self_test(cases)
    tag = "" if a.model == MODEL else f"_{a.model.split('/')[-1]}"      # one file per model and setting
    SAMPLING["temperature"] = a.temperature
    if a.temperature != 1.0:
        tag += f"_temp{a.temperature}"
    if a.effort is not None:
        del SAMPLING["reasoning_effort"]
        SAMPLING["chat_template_kwargs"] = {"thinking": True, "reasoning_effort": a.effort}
        tag += f"_effort{a.effort}"
    path = HERE / f"prompt_test{tag}.jsonl"
    globals().update(MODEL=a.model, PROMPTS={n: PROMPTS[n] for n in a.prompts or PROMPTS})
    llm.keep_alive()
    report(cases, run(cases, a.repeats, path, llm.key("NEBIUS_API_KEY")))


if __name__ == "__main__":
    main()

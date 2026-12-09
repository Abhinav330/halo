"""The one command: run a model on the test cases and score it with the Examiner.

1. Generate: send every case's prompt (examiner.prompt) to an OpenAI-compatible endpoint (vLLM, Nebius, OpenRouter)
   and save the raw replies to Benchmarking/<name>/outputs.jsonl. Re-running resumes; failed calls are retried.
2. Section 1, code checks (free): examiner.py scores status, format and evidence.
3. Section 2, LLM judge (--judge, paid): judge.py grades the status-correct findings pass/fail against the policy.
Everything lands in Benchmarking/<name>/summary.json with the model, sampling and data versions.

    # base model on OpenRouter (paid)
    uv run python Examiner/run_eval.py --name gpt-oss-20b --base_url https://openrouter.ai/api/v1 \\
        --model openai/gpt-oss-20b --api_key_env OPENROUTER_API_KEY --judge
    # trained model served by vLLM
    uv run python Examiner/run_eval.py --name trained --base_url http://localhost:8000/v1 --model trained --judge
    # score saved outputs again (no generation calls)
    uv run python Examiner/run_eval.py --name gpt-oss-20b --score_only
    # serving step: summary recounted from the findings (--recount_summary), here applied to a saved run, no calls
    uv run python Examiner/run_eval.py --name gpt-oss-20b-recount --recount_from gpt-oss-20b
"""
import argparse, datetime, hashlib, json, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import examiner as ex
import judge
import llm

RESULTS = ex.HERE.parent / "Benchmarking"   # one folder per model: outputs with reasoning traces, scores


def teacher():
    """Dataset C's teacher prompts; imported only when used, because prompt_test imports this file."""
    sys.path.insert(0, str(ex.DATASETS / "Dataset_C"))
    import prompt_test
    return prompt_test


def recount_summary(text):
    """Serving step: set the report's summary to the status counts of its own findings, so a miscounted tally does
    not void a report. Anything that is not a JSON object with a findings list is returned unchanged; the Examiner
    still checks everything else (schema, findings, evidence)."""
    m = ex.FENCE.match(text)
    try:
        report = json.loads(m.group(1) if m else text)
    except (json.JSONDecodeError, RecursionError):
        return text
    if not (isinstance(report, dict) and isinstance(report.get("findings"), list)
            and all(isinstance(f, dict) for f in report["findings"])):
        return text
    counts = {s: sum(f.get("status") == s for f in report["findings"]) for s in ex.STATUSES}
    if report.get("summary") == counts:
        return text
    report["summary"] = counts
    return json.dumps(report, ensure_ascii=False)


def recounted(rec):
    """rec with a recounted summary; the model's own reply is kept as raw_output when it changes."""
    new = recount_summary(rec["output"])
    return rec if new == rec["output"] else {**rec, "output": new, "raw_output": rec["output"]}


def generate(case, a, api_key):
    messages = teacher().messages(case, teacher().PROMPTS[a.teacher_prompt]) if a.teacher_prompt else ex.prompt(case)
    body = {"model": a.model, "messages": messages, "temperature": a.temperature, "max_tokens": a.max_tokens}
    if a.reasoning_effort:
        body["reasoning_effort"] = a.reasoning_effort
    if getattr(a, "seed", None) is not None:   # vLLM per-request sampling seed; the judges run 3 seeds
        body["seed"] = a.seed
    try:
        r = llm.chat(a.base_url, api_key, body)
        msg = r["choices"][0]["message"]
    except (RuntimeError, KeyError, IndexError, TypeError) as e:
        return None, f"{case['case_id']}: {str(e)[:200]}"
    rec = {"case_id": case["case_id"], "output": msg.get("content") or "",
           "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
           "finish_reason": r["choices"][0].get("finish_reason"), "usage": r.get("usage")}
    if a.teacher_prompt:            # score only the report; the analysis before it is kept next to it
        analysis, mark, rest = rec["output"].partition(teacher().MARK)
        if mark:
            rec["output"], rec["analysis"] = rest.strip(), analysis.strip()
    return (recounted(rec) if getattr(a, "recount_summary", False) else rec), None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="run folder under Benchmarking/")
    ap.add_argument("--cases", default=str(ex.DATASETS / "Dataset_B" / "data" / "test.jsonl"))
    ap.add_argument("--base_url", help="OpenAI-compatible base URL, ending in /v1")
    ap.add_argument("--model", help="model id at that endpoint")
    ap.add_argument("--api_key_env", help="name of the .env variable holding the key (none for local vLLM)")
    ap.add_argument("--reasoning_effort", default="low", help="'' to leave it out")
    ap.add_argument("--teacher_prompt", help="add these extra lines from Dataset_C/prompt_test.py, e.g. detailed")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max_tokens", type=int, default=16000)
    ap.add_argument("--seed", type=int, help="per-request sampling seed (vLLM); run 0, 1, 2 as the judges do")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, help="only the first N cases (pilot)")
    ap.add_argument("--score_only", action="store_true", help="score the saved outputs, call nothing")
    ap.add_argument("--recount_summary", action="store_true",
                    help="serving step: recount each report's summary from its findings (raw reply kept as raw_output)")
    ap.add_argument("--recount_from", metavar="RUN",
                    help="make --name from RUN's saved outputs with --recount_summary applied, call nothing")
    ap.add_argument("--judge", action="store_true", help="also run section 2, the LLM judge (paid, Nebius)")
    ap.add_argument("--judge_model", default=judge.JUDGE_MODEL)
    ap.add_argument("--control", action="store_true", help="judge also grades rotated findings (2x judge cost)")
    a = ap.parse_args()
    llm.keep_alive()
    case_bytes = Path(a.cases).read_bytes().replace(b"\r\n", b"\n")
    cases = ex.read_jsonl(a.cases)[:a.limit]
    run_dir = RESULTS / a.name
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / "outputs.jsonl"
    meta_path = run_dir / "meta.json"

    if a.recount_from:
        src = RESULTS / a.recount_from
        if out.exists():
            sys.exit(f"{run_dir} already has outputs; use a new --name")
        meta = {**json.loads((src / "meta.json").read_text(encoding="utf-8")),
                "recount_summary": True, "recount_from": a.recount_from}
        meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        with out.open("w", encoding="utf-8", newline="\n") as f:
            for rec in ex.read_jsonl(src / "outputs.jsonl"):
                f.write(json.dumps(recounted(rec), ensure_ascii=False) + "\n")
    elif not a.score_only:
        if not (a.base_url and a.model):
            sys.exit("give --base_url and --model (or --score_only)")
        meta = {"model": a.model, "base_url": a.base_url, "reasoning_effort": a.reasoning_effort,
                "temperature": a.temperature, "max_tokens": a.max_tokens, "cases": Path(a.cases).name,
                "cases_sha256": hashlib.sha256(case_bytes).hexdigest()}
        if a.recount_summary:
            meta["recount_summary"] = True
        if a.seed is not None:   # only when set, so meta of earlier runs still matches
            meta["seed"] = a.seed
        if a.teacher_prompt:
            meta["teacher_prompt"] = a.teacher_prompt
            meta["teacher_prompt_sha"] = teacher().sha(teacher().PROMPTS[a.teacher_prompt])
        if meta_path.exists() and json.loads(meta_path.read_text(encoding="utf-8")) != meta:
            sys.exit(f"{run_dir} was generated with other settings; use a new --name")
        meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        done = {o["case_id"] for o in ex.read_jsonl(out)} if out.exists() else set()
        todo = [c for c in cases if c["case_id"] not in done]
        print(f"{len(done)} outputs saved before, {len(todo)} to generate with {a.model}")
        api_key = llm.key(a.api_key_env) if a.api_key_env else "EMPTY"
        failed = []
        with ThreadPoolExecutor(a.workers) as pool, out.open("a", encoding="utf-8", newline="\n") as f:
            for n, fut in enumerate(as_completed([pool.submit(generate, c, a, api_key) for c in todo]), 1):
                rec, err = fut.result()
                if rec:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
                else:
                    failed.append(err)
                print(f"\r{n}/{len(todo)} generated, {len(failed)} failed", end="", flush=True)
        print()
        for e in failed[:5]:
            print("FAILED", e)
        if failed:
            sys.exit(f"{len(failed)} calls failed; re-run the same command to retry them before scoring")

    if not out.exists():
        sys.exit(f"no outputs in {run_dir}")
    outputs = ex.read_jsonl(out)
    cut = sum(o.get("finish_reason") == "length" for o in outputs)
    summary = {"name": a.name, "date": datetime.date.today().isoformat(),
               "generation": json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None,
               "rulebook_version": "2.0.0", "examiner_version": ex.VERSION, "cut_off_outputs": cut,
               "code": ex.summarize(ex.score_file(cases, out))}
    if a.judge:
        summary["judge"] = judge.run(cases, run_dir, a.judge_model, control=a.control)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    c = summary["code"]
    print(f"{a.name}: score {c['score']} (95% CI {c['score_ci95']})  valid {c['valid_rate']}  "
          f"macro-F1 {c['macro_f1']}  false assurance {c['false_assurance']}"
          + (f"  | judge pass {summary['judge']['pass_rate']}  right-for-right-reason "
             f"{summary['judge']['right_for_right_reason']}" if a.judge and summary["judge"] else ""))
    print(f"written: {run_dir / 'summary.json'}")


if __name__ == "__main__":
    main()

"""Write EXPERIMENTS.md: every saved run with its settings, prompt version, scores, token lengths and cost.

Everything is read from the saved replies and scored again with the Examiner, so failed experiments stay in and no number
is typed by hand. Free, makes no calls. Run it again after every new run:

    uv run python Benchmarking/experiments.py
    uv run python Benchmarking/experiments.py --self-test
    uvx --python 3.12 --with jsonschema --with pyyaml python Benchmarking/experiments.py   # where uv run is too old

Needs Python 3.12 or later, as run_eval.py does: sum() of floats is exact-rounded from 3.12, so an older Python gives
scores and intervals that differ from summary.json in the last digits.
"""
import hashlib, json, re, sys
from pathlib import Path

if sys.version_info < (3, 12):
    sys.exit(f"Python {sys.version.split()[0]}: needs 3.12 or later (see the docstring); with uvx add --python 3.12")

HERE = Path(__file__).resolve().parent
C = HERE.parent / "Datasets" / "Dataset_C"
sys.path[:0] = [str(HERE.parent / "Examiner"), str(C)]
import examiner as ex
import prompt_test as pt

# $ per million tokens (in, out), Nebius, 3 Dec 2026. Models not listed show no cost.
PRICE = {"deepseek-ai/DeepSeek-V4.1-Flash-1017": (.30, 1.20), "zai-org/GLM-5.3-Flash": (.15, .50),
         "thinkingmachines/Inkling-2-Small": (.30, 1.00), "Qwen/Qwen3.8-27B": (.45, 3.00), "openai/gpt-oss-120b": (.15, .60),
         "qwen/qwen4-35b-a3b": (.06, .35),   # the rate OpenRouter billed per request (usage.cost_details), 11 Dec 2026
         "qwen/qwen4-max": (1.425, 4.275), "mistralai/mistral-large-4-0": (.70, 2.10)}   # OpenRouter list prices, 11 Dec 2026; Qwen4-Max was billed $3.419, a little under list (some input cached)
NEBIUS = "https://api.tokenfactory.nebius.com/v1"


def settings_of(name):
    """(model, effort, temperature) of a prompt_test file; prompt_test.py puts every changed setting in the file name."""
    tag = name.removeprefix("prompt_test").removesuffix(".jsonl")
    effort, temp = re.search(r"_effort(\d+)", tag), re.search(r"_temp([\d.]+)", tag)
    model = re.sub(r"_(effort\d+|temp[\d.]+)", "", tag).lstrip("_")
    full = next((m for m in PRICE if m.split("/")[-1] == model), model) if model else pt.MODEL
    return full, effort.group(1) if effort else "low", float(temp.group(1)) if temp else 1.0


def confusion(results):
    """TP, FP, FN, TN over the valid reports; positive = the reader must act (gap or insufficient_information)."""
    pairs = [(g in ex.FLAGGED, p in ex.FLAGGED) for r in results if r["valid"] for g, p in r["pairs"]]
    return [pairs.count(k) for k in ((True, True), (False, True), (True, False), (False, False))]


def measure(cases, rows, model):
    """The metrics of one run. rows: case_id, output (the report), reasoning, usage, finish_reason, analysis_tokens."""
    order = list(cases)                 # the order run_eval.py scores in, so the bootstrap intervals are the same too
    rows = sorted(rows, key=lambda r: order.index(r["case_id"]))
    results = [ex.score(cases[r["case_id"]], r["output"]) for r in rows]
    s, n = ex.summarize(results), len(rows)
    think = [pt.thinking_tokens({**r, "output": r.get("analysis", "") + r["output"]}) for r in rows]
    tin, tout = (sum(r["usage"][k] for r in rows) for k in ("prompt_tokens", "completion_tokens"))
    price = PRICE.get(model)
    return {"n": n, "score": s["score"], "ci": s["score_ci95"], "valid": s["valid_rate"], "acc": s["accuracy"], "f1": s["macro_f1"],
            "rules": s["rules"], "false": s["false_assurance"], "conf": confusion(results), "think": sum(think) / n,
            "think_max": max(think), "analysis": sum(r["analysis_tokens"] for r in rows) / n, "out": tout / n,
            "cut": sum(r["finish_reason"] == "length" for r in rows),
            "cost": (tin * price[0] + tout * price[1]) / 1e6 if price else None}


def analysis_tokens(r):
    if not r.get("analysis"):
        return 0
    visible = r["usage"]["completion_tokens"] - pt.thinking_tokens({**r, "output": r["analysis"] + r["output"]})
    return visible * len(r["analysis"]) / len(r["analysis"] + r["output"])


def benchmarks():
    """One run per folder with outputs.jsonl (made by run_eval.py)."""
    for d in sorted(p.parent for p in HERE.glob("*/outputs.jsonl")):
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        rows = [{**r, "analysis_tokens": analysis_tokens(r)} for r in ex.read_jsonl(d / "outputs.jsonl")]
        if not rows:            # an aborted run (e.g. nemotron-3-ultra): nothing to score
            continue
        split = meta["cases"].removesuffix(".jsonl")
        if meta["cases"] == "retry_cases.jsonl":
            # dsC-c63-retry-*: Dataset_C/build.py rewrites data/clear/retry_cases.jsonl after every run (copies of train
            # cases, in train order), so the file a retry run used is gone. Score its cases from train.jsonl; every case
            # it was given has an output (run_eval.py scores only after every call succeeded).
            done = {r["case_id"] for r in rows}
            cases = {c["case_id"]: c for c in ex.read_jsonl(ex.DATASETS / "Dataset_B" / "data" / "train.jsonl") if c["case_id"] in done}
            split = "train retry"
        else:
            cases = {c["case_id"]: c for c in ex.read_jsonl(ex.DATASETS / "Dataset_B" / "data" / meta["cases"])}
        judge = json.loads((d / "judge.json").read_text(encoding="utf-8")) if (d / "judge.json").exists() else None
        yield {"run": d.name, "model": meta["model"], "host": "Nebius" if meta["base_url"] == NEBIUS else meta["base_url"].split("/")[2],
               "prompt": meta.get("teacher_prompt", "normal"), "sha": meta.get("teacher_prompt_sha", ""), "effort": meta["reasoning_effort"],
               "temp": meta["temperature"], "max": meta["max_tokens"], "split": split, "of": len(cases),
               "judge": judge, "files": f"Benchmarking/{d.name}/", **measure(cases, rows, meta["model"])}


def prompt_tests(pattern="prompt_test*.jsonl"):
    """One run per prompt version in every prompt_test*.jsonl (5 train cases) or in pick_answers.jsonl (20 train cases, twice)."""
    cases = {c["case_id"]: c for c in ex.read_jsonl(ex.DATASETS / "Dataset_B" / "data" / "train.jsonl")}
    for path in sorted(C.glob(pattern)):
        model, effort, temp = settings_of(path.name) if path.name.startswith("prompt_test") else (pt.MODEL, "low", 1.0)
        groups = {}
        for r in ex.read_jsonl(path):
            _, tokens, output = pt.split(r)
            analysis = r["output"].partition(pt.MARK)[0] if pt.MARK in r["output"] else ""
            groups.setdefault((r["prompt"], r["prompt_sha"]), []).append(
                {**r, "output": output, "analysis": analysis, "analysis_tokens": tokens if analysis else 0})
        for (prompt, sha), rows in groups.items():
            yield {"run": f"{path.stem.removeprefix('prompt_test').strip('_') or 'deepseek'} / {prompt}", "model": model, "host": "Nebius",
                   "prompt": "normal" if prompt == "current" else prompt, "sha": "" if prompt == "current" else sha, "effort": effort,
                   "temp": temp, "max": 32000 if path.name.startswith("confirm") else 16000, "split": "train", "of": 5 if path.name.startswith("prompt_test") else 40 if (path.name, prompt) == ("pick_answers.jsonl", "detailed") else 20, "judge": None,
                   "files": f"Datasets/Dataset_C/{path.name}", **measure(cases, rows, model)}


def tuning():
    """One run per setting in tune.jsonl (made by tune.py: 3 train cases, 3 repeats)."""
    path = C / "tune.jsonl"
    groups = {}
    for r in ex.read_jsonl(path) if path.exists() else []:
        groups.setdefault((r["setting"], json.dumps(r["params"], sort_keys=True)), []).append({**r, "analysis_tokens": 0})
    cases = {c["case_id"]: c for c in ex.read_jsonl(ex.DATASETS / "Dataset_B" / "data" / "train.jsonl")}
    for (name, _), rows in groups.items():
        p = rows[0]["params"]
        effort = p.get("reasoning_effort") or p["chat_template_kwargs"]["reasoning_effort"]
        extra = "".join(f", {k} {p[k]}" for k in ("top_p", "thinking_token_budget") if k in p)
        yield {"run": name, "model": pt.MODEL, "host": "Nebius", "prompt": "normal", "sha": "", "effort": f"{effort}{extra}",
               "temp": p["temperature"], "max": p["max_tokens"], "split": "train", "of": 9, "judge": None,
               "files": "Datasets/Dataset_C/tune.jsonl", **measure(cases, rows, pt.MODEL)}


def table(head, rows):
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [head, ["---"] * len(head), *rows])


def section(title, runs):
    runs = sorted(runs, key=lambda r: -r["score"])
    prompt = lambda r: f"{r['prompt']} `{r['sha']}`" if r["sha"] else r["prompt"]
    done = lambda r: str(r["n"]) if r["n"] >= r["of"] else f"**{r['n']} of {r['of']}, unfinished**"
    num = lambda x: f"{x:,.0f}"
    out = [f"## {title}", "### Settings", table(
        ["Run", "Model", "Host", "Prompt", "Effort", "Temp.", "Max tokens", "Split", "Cases", "Files"],
        [[r["run"], r["model"], r["host"], prompt(r), r["effort"], r["temp"], r["max"], r["split"], done(r), f"`{r['files']}`"] for r in runs]),
        "### Scores", table(
        ["Run", "Score (95% CI)", "Valid", "Right statuses", "Macro-F1", "Rules", "False assurance", "TP / FP / FN / TN"],
        [[r["run"], f"{r['score']:.3f} ({r['ci'][0]:.2f} to {r['ci'][1]:.2f})", f"{r['valid']:.0%}", *(
            [f"{r['acc']:.1%}", f"{r['f1']:.3f}", f"{r['rules']:.0%}", f"{r['false']:.1%}", " / ".join(map(str, r["conf"]))]
            if r["valid"] else ["none valid"] * 5)] for r in runs]),
        "### Tokens and cost", table(
        ["Run", "Thinking, average", "Thinking, longest", "Short analysis, average", "Total output, average", "Cut off", "Generation cost"],
        [[r["run"], num(r["think"]), num(r["think_max"]), num(r["analysis"]) if r["analysis"] else "none", num(r["out"]), r["cut"],
          f"${r['cost']:.3f}" if r["cost"] is not None else "not known"] for r in runs])]
    judged = [r for r in runs if r["judge"]]
    if judged:
        out += ["### LLM judge (DeepSeek-V4.1-Flash-1017)", table(
            ["Run", "Pass rate", "Right for the right reason", "Control fail rate", "Reports judged", "Failed calls"],
            [[r["run"], *(f"{r['judge'][k]:.1%}" if r["judge"][k] is not None else "none" for k in
                          ("pass_rate", "right_for_right_reason", "control_fail_rate")), r["judge"]["reports"], len(r["judge"]["errors"])]
             for r in judged])]
    return out


def correction():
    path = C / "correct.jsonl"
    if not path.exists():
        return []
    rows = ex.read_jsonl(path)
    asked, disputed = sum(len(r["new"]) for r in rows), sum(len(r["disputed"]) for r in rows)
    return ["## Correction step (`Datasets/Dataset_C/correct.py`)",
            f"DeepSeek saw the gold status of its wrong `detailed` lines on {len(rows)} train cases and could fix or dispute each one. "
            f"Lines asked: {asked}. Fixed: {asked - disputed}. Disputed: {disputed}. Cases clean enough to keep: "
            f"{sum(r['keep'] for r in rows)} of {len(rows)}. Settings: effort low, temperature 1.0, max tokens 16000."]


def document():
    bench, tests = list(benchmarks()), list(prompt_tests())
    base = hashlib.sha256("\n".join((ex.SYSTEM, ex.STATUS_HELP, ex.RULES_HELP)).encode()).hexdigest()[:12]
    out = ["# Experiment log", "Written by `Benchmarking/experiments.py` from the saved replies. Do not edit it by hand.",
           "\n".join([f"- Examiner version: `{ex.VERSION}`. Normal prompt version: `{base}`. Rulebook 2.0.0, Dataset B v1.0.0.",
                      "- One reply per case, no seed and no top_p sent (so the host's default), except in the settings experiment: "
                      "3 replies per case, and top_p where it is listed.",
                      "- Right statuses, macro-F1, rules, false assurance and TP / FP / FN / TN cover valid reports only. Positive means "
                      "the reader must act: `gap` or `insufficient_information`.",
                      "- Thinking is the host's count, or an estimate from the text length where the host gives none. The short analysis "
                      "is always an estimate.",
                      "- Cost is generation only, at Nebius list prices of 3 Dec 2026. Judge calls and stalled calls are not in it.",
                      "- Test runs are for reporting. Choices are made on train and eval cases."]),
           *section("Benchmarks: the 102 test cases", [r for r in bench if r["split"] == "test"])]
    for split in sorted({r["split"] for r in bench} - {"test"}):
        out += section(f"Benchmarks: {split} cases", [r for r in bench if r["split"] == split])
    out += section("Prompt and setting tests: 5 train cases", tests)
    if tuned := list(tuning()):
        out += section("Settings experiment: 3 train cases, 3 replies each (`Datasets/Dataset_C/tune.py`)", tuned)
    if picked := list(prompt_tests("pick_answers.jsonl")):
        out += section("Answers for the line picker: 20 train cases, `detailed` twice and `clear` once (`Datasets/Dataset_C/pick.py`)", picked)
        rows = ex.read_jsonl(C / "pick.jsonl")
        out.append(table(["Version", "Usable cases", "Right lines", "Cases kept", "Lines swapped"], [
            [v, len(r), f"{sum(x['right'] for x in r)} of {sum(x['lines'] for x in r)}", sum(x["keep"] for x in r), sum(len(x["swapped"]) for x in r)]
            for v in ("first", "better", "swapped") for r in [[x for x in rows if x["version"] == v]]]))
    if confirmed := list(prompt_tests("confirm_answers.jsonl")):
        out += section("Confirmation of `clear`: 20 other train cases (`Datasets/Dataset_C/pick.py --confirm`)", confirmed)
    out += correction()
    out += ["## Prompt versions", "Every version is the normal prompt (`examiner.prompt`) plus the extra lines below at the end. "
            "`normal` adds nothing.", "### normal: system message", f"```text\n{ex.SYSTEM}\n```", "### normal: instructions",
            f"The user message is the requirement list, then this text, then the description.\n\n```text\n{ex.STATUS_HELP}\n\n{ex.RULES_HELP}\n```"]
    out += [f"### {n} `{pt.sha(t)}`\n\n```text\n{t}\n```" for n, t in pt.PROMPTS.items() if t]
    stale = sorted({f"{r['prompt']} `{r['sha']}`" for r in bench + tests if r["sha"] and r["sha"] != pt.sha(pt.PROMPTS.get(r["prompt"], ""))})
    if stale:
        out.append("Used in a run, but the text has changed since: " + ", ".join(stale))
    return "\n\n".join(out) + "\n"


def self_test():
    assert settings_of("prompt_test.jsonl") == (pt.MODEL, "low", 1.0)
    assert settings_of("prompt_test_GLM-5.3-Flash.jsonl") == ("zai-org/GLM-5.3-Flash", "low", 1.0)
    assert settings_of("prompt_test_temp0.6.jsonl") == (pt.MODEL, "low", 0.6)
    assert settings_of("prompt_test_GLM-5.3-Flash_temp0.6_effort25.jsonl") == ("zai-org/GLM-5.3-Flash", "25", 0.6)
    pairs = [("gap", "insufficient_information"), ("met", "gap"), ("gap", "met"), ("met", "not_applicable"), ("met", "met")]
    assert confusion([{"valid": True, "pairs": pairs}, {"valid": False}]) == [1, 1, 1, 2]
    # the log must agree with what run_eval.py wrote
    for r in benchmarks():
        path = HERE / r["run"] / "summary.json"
        s = json.loads(path.read_text(encoding="utf-8"))["code"] if path.exists() else None
        if s and s["reports"] == r["n"]:
            assert abs(s["score"] - r["score"]) < 1e-9 and s["score_ci95"] == r["ci"], r["run"]
    print("self-test passed")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
    else:
        (HERE / "EXPERIMENTS.md").write_text(document(), encoding="utf-8")
        print(f"written: {HERE / 'EXPERIMENTS.md'}")

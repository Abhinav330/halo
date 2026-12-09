"""Do teacher rows fit? For each run folder (Benchmarking/<name>), token lengths of the would-be SFT rows against
the limits that matter:
- training row (prompt + reasoning + answer) <= 32768, the SFT `max_length` (longer rows are dropped by Halo);
- reasoning + answer <= 16000, the eval `max_tokens` the trained student must finish within;
- gpt-oss-20b's 131072 context (never close; reported for completeness).
H200 memory is not checked here: the smoke test runs the longest row.

By default counts come from the API's `usage` (the teacher's tokenizer, close to gpt-oss's but not equal). With
--tokenizer (e.g. openai/gpt-oss-20b, downloads its tokenizer files) rows are rendered through Halo's harmony
template and counted exactly as training sees them.

    python Datasets/Dataset_C/length_check.py Benchmarking/deepseek-V41-Flash-1017 Benchmarking/<medium-run>
"""
import argparse, json, statistics, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "Examiner"))
import examiner as ex
import prompt_test as pt

ROW_LIMIT, GEN_LIMIT, CONTEXT = 32768, 16000, 131072
TEMPLATE = HERE.parents[2] / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja"


def lengths(run_dir, cases, tok):
    """(prompt, generation, row) token counts per output, and how many were cut off."""
    out, cut = [], 0
    for o in ex.read_jsonl(Path(run_dir) / "outputs.jsonl"):
        cut += o.get("finish_reason") == "length"
        if tok is None:
            u = o["usage"]
            g = u["completion_tokens"] - pt.thinking_tokens({**o, "output": o["analysis"] + o["output"]}) if "analysis" in o                 else u["completion_tokens"]          # a `clear` run trains on the analysis; the private reasoning is dropped
            out.append((u["prompt_tokens"], g, u["prompt_tokens"] + g))
            continue
        msgs = ex.prompt(cases[o["case_id"]])
        p = len(tok.apply_chat_template(msgs, chat_template=TEMPLATE.read_text(encoding="utf-8"), tokenize=True))
        full = msgs + [{"role": "assistant", "content": o["output"], "thinking": o.get("analysis", o["reasoning"])}]
        r = len(tok.apply_chat_template(full, chat_template=TEMPLATE.read_text(encoding="utf-8"), tokenize=True))
        out.append((p, r - p, r))
    return out, cut


def stats(xs):
    xs = sorted(xs)
    return f"{statistics.median(xs) / 1000:.1f}k / {xs[int(0.9 * (len(xs) - 1))] / 1000:.1f}k / {xs[-1] / 1000:.1f}k"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--tokenizer", help="HF id or path of the gpt-oss tokenizer for exact counts")
    a = ap.parse_args()
    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
    # every split, so runs on a subset such as Dataset_C's retry_cases.jsonl find their cases too
    cases = {c["case_id"]: c for f in (HERE.parent / "Dataset_B" / "data").glob("*.jsonl") for c in ex.read_jsonl(f)}
    for run in a.runs:
        meta = json.loads((Path(run) / "meta.json").read_text(encoding="utf-8"))
        rows, cut = lengths(run, cases, tok)
        p, g, r = zip(*rows)
        print(f"{Path(run).name} (effort {meta['reasoning_effort']}, max_tokens {meta['max_tokens']}, "
              f"{'exact gpt-oss' if tok else 'teacher-tokenizer'} counts), median / p90 / max:")
        print(f"  prompt {stats(p)}   generation {stats(g)}   row {stats(r)}")
        print(f"  cut off by max_tokens: {cut} of {len(rows)}")
        print(f"  generation > {GEN_LIMIT} (student would not finish in eval): {sum(x > GEN_LIMIT for x in g)}")
        print(f"  row > {ROW_LIMIT} (dropped from SFT): {sum(x > ROW_LIMIT for x in r)}   "
              f"row > {CONTEXT} context: {sum(x > CONTEXT for x in r)}")


if __name__ == "__main__":
    main()

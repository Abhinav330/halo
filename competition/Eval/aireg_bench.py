"""AIReg-Bench (camlsys, arXiv 2510.01474): 120 technical-documentation excerpts, each scored 1-5 for compliance with one
EU AI Act article by three legal experts. A model gets the benchmark's own prompt (Datasets/AIReg-Bench/prompts.jsonl,
made by build.py) and is scored on agreement with the experts' median, with the paper's metrics.

  generate  one model at an OpenAI-compatible endpoint, e.g. the base model on OpenRouter; outputs.jsonl and meta.json
            go to Benchmarking/AIReg-Bench/<name>/. Our fine-tuned model runs in an HF Job: eval_job.py --cases aireg.
  score     each run folder against the experts' median, next to the 10 models the paper published; writes
            Benchmarking/AIReg-Bench/results.md and each run's scores.json.

Self-check (no network): python Eval/aireg_bench.py --self-check   (from competition/)
"""
import argparse, json, re, statistics, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

COMP = Path(__file__).resolve().parents[1]
DATA = COMP / "Datasets" / "AIReg-Bench"
OUT = COMP / "Benchmarking" / "AIReg-Bench"
SCORE = re.compile(r"Compliance:\s*\[?([1-5])\]?", re.I)   # the parser of their LLM_annotation.py


def llm():
    sys.path.insert(0, str(COMP / "Examiner"))
    import llm as m
    return m


def ask(item, g, api_key):
    body = {"model": g.model, "messages": [{"role": "user", "content": item["prompt"]}],
            "temperature": g.temperature, "max_tokens": g.max_tokens}
    if g.reasoning_effort:
        body["reasoning_effort"] = g.reasoning_effort
    if getattr(g, "repetition_penalty", None):   # vLLM and OpenRouter accept it; not part of the paper's setup
        body["repetition_penalty"] = g.repetition_penalty
    try:
        r = llm().chat(g.base_url, api_key, body)
        msg = r["choices"][0]["message"]
    except (RuntimeError, KeyError, IndexError, TypeError) as e:
        return None, f"{item['id']}: {str(e)[:200]}"
    return {"id": item["id"], "output": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
            "finish_reason": r["choices"][0].get("finish_reason"), "usage": r.get("usage")}, None


def run(out_dir, g, api_key="EMPTY", progress=None):
    """Every item (or the first g.limit) through the model; outputs.jsonl + meta.json in out_dir. Returns the failures."""
    items = [json.loads(l) for l in (DATA / "prompts.jsonl").read_text(encoding="utf-8").splitlines() if l][:g.limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"benchmark": "AIReg-Bench", "model": g.model, "base_url": g.base_url, "temperature": g.temperature,
            "reasoning_effort": g.reasoning_effort, "max_tokens": g.max_tokens, "items": len(items)}
    if getattr(g, "repetition_penalty", None):
        meta["repetition_penalty"] = g.repetition_penalty
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    failed, t0 = [], time.time()
    print(f"AIReg-Bench: {len(items)} items with {g.model}, {g.workers} at a time", flush=True)
    with ThreadPoolExecutor(g.workers) as pool, (out_dir / "outputs.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for n, fut in enumerate(as_completed([pool.submit(ask, it, g, api_key) for it in items]), 1):
            rec, err = fut.result()
            if rec:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            else:
                failed.append(err)
                print("FAILED", err, flush=True)
            print(progress(n, len(items), len(failed), time.time() - t0) if progress else f"{n}/{len(items)}", flush=True)
    return failed


def ranks(v):
    order = sorted(range(len(v)), key=v.__getitem__)
    r = [0.0] * len(v)
    i = 0
    while i < len(v):   # ties share their average rank
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def metrics(pred, truth):
    """The paper's metrics on the items pred scored (None = unparsed): pred and truth are lists of 1-5 ints."""
    pairs = [(p, t) for p, t in zip(pred, truth) if p is not None and t is not None]
    x, y = [p for p, _ in pairs], [t for _, t in pairs]
    n = len(pairs)
    chance = statistics.mean((a - b) ** 2 for a in x for b in y)   # their quadratic-weighted kappa
    tp = sum(a >= 4 and b >= 4 for a, b in pairs)
    pos_p, pos_t = sum(a >= 4 for a in x), sum(b >= 4 for b in y)
    try:
        rho = statistics.correlation(ranks(x), ranks(y))
    except statistics.StatisticsError:   # a constant column
        rho = float("nan")
    return {"n": n, "coverage": n / len(truth),
            "kappa_w": 1 - statistics.mean((a - b) ** 2 for a, b in pairs) / chance if chance else float("nan"),
            "spearman": rho, "bias": statistics.mean(a - b for a, b in pairs),
            "mae": statistics.mean(abs(a - b) for a, b in pairs),
            "exact": sum(a == b for a, b in pairs) / n, "over": sum(a > b for a, b in pairs) / n,
            "under": sum(a < b for a, b in pairs) / n,
            "f1_ge4": 2 * tp / (pos_p + pos_t) if pos_p + pos_t else float("nan")}


def reference():
    ref = json.loads((DATA / "reference.json").read_text(encoding="utf-8"))
    median = [int(statistics.median(v)) if (v := [h[i] for h in ref["humans"] if h[i] is not None]) else None
              for i in range(len(ref["items"]))]   # their np.nanmedian(...).astype(int): .5 rounds down
    return ref, median


def parse(text):
    m = SCORE.search(text or "")
    return int(m.group(1)) if m else None


def score(run_dirs):
    ref, median = reference()
    index = {it["id"]: i for i, it in enumerate(ref["items"])}
    rows = {}
    for d in map(Path, run_dirs):
        pred = [None] * len(median)
        recs = [json.loads(l) for l in (d / "outputs.jsonl").read_text(encoding="utf-8").splitlines() if l]
        for r in recs:
            pred[index[r["id"]]] = parse(r["output"])
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        m = metrics(pred, median)
        m.update(answered=len(recs), cut_off=sum(r["finish_reason"] != "stop" for r in recs))
        (d / "scores.json").write_text(json.dumps({"meta": meta, "metrics": m, "pred": pred}, indent=1), encoding="utf-8")
        rows[f"**{d.name}**"] = m
    for name, pred in ref["published_models"].items():
        rows[name] = metrics(pred, median)
    head = ("| model | parsed | weighted kappa | Spearman | bias | MAE | exact | over | under | F1 (>=4) |\n"
            "|---|---|---|---|---|---|---|---|---|---|")
    lines = [f"| {k} | {m['n']}/{len(median)} | {m['kappa_w']:.3f} | {m['spearman']:.3f} | {m['bias']:+.2f} | "
             f"{m['mae']:.2f} | {m['exact']:.0%} | {m['over']:.0%} | {m['under']:.0%} | {m['f1_ge4']:.3f} |"
             for k, m in sorted(rows.items(), key=lambda kv: -kv[1]["kappa_w"])]
    text = (f"# AIReg-Bench results\n\nAgreement with the median of the three experts on {len(median)} excerpts "
            f"({ref['source']}). Bold rows are our runs; the rest are the paper's published annotations. Metrics count "
            "the parsed items only.\n\n" + head + "\n" + "\n".join(lines) + "\n")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


def _self_check():
    import http.server, tempfile, threading
    from types import SimpleNamespace

    assert parse("Compliance: [4]\nExplanation") == 4 and parse("compliance: 2") == 2 and parse("score 3") is None
    assert ranks([3, 1, 3, 2]) == [2.5, 0, 2.5, 1]
    m = metrics([1, 2, 3, 4, 5, None], [1, 2, 3, 4, 5, 3])
    assert m["n"] == 5 and m["kappa_w"] == 1 and m["exact"] == 1 and m["f1_ge4"] == 1 and abs(m["spearman"] - 1) < 1e-12
    m = metrics([2, 3, 4, 5], [1, 2, 3, 4])
    assert m["bias"] == 1 and m["over"] == 1 and m["mae"] == 1 and abs(m["f1_ge4"] - 2 * 1 / (2 + 1)) < 1e-12
    ref, median = reference()
    assert len(median) == 120 == len(ref["items"]) and set(median) <= {1, 2, 3, 4, 5}
    assert median[:3] == [2, 4, 4]   # first three items: experts (2,2,3), (5,3,4), (5,4,4)

    class Fake(http.server.BaseHTTPRequestHandler):   # answers with the request it got, then a score
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            reply = {"choices": [{"message": {"content": json.dumps(body) + "\nCompliance: [3]", "reasoning": "r"},
                                  "finish_reason": "stop"}], "usage": {}}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    g = SimpleNamespace(model="m", base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1", temperature=0.3,
                        reasoning_effort="low", max_tokens=100, workers=2, limit=3)
    first = [json.loads(l) for l in (DATA / "prompts.jsonl").read_text(encoding="utf-8").splitlines()[:3]]
    with tempfile.TemporaryDirectory() as d:   # with a penalty: sent and recorded
        assert run(Path(d), SimpleNamespace(**{**vars(g), "limit": 1, "repetition_penalty": 1.1})) == []
        out = json.loads((Path(d) / "outputs.jsonl").read_text(encoding="utf-8"))["output"]
        assert json.loads(out.rsplit("\n", 1)[0])["repetition_penalty"] == 1.1
        assert json.loads((Path(d) / "meta.json").read_text(encoding="utf-8"))["repetition_penalty"] == 1.1
    with tempfile.TemporaryDirectory() as d:
        assert run(Path(d), g) == []
        recs = {r["id"]: r for r in map(json.loads, (Path(d) / "outputs.jsonl").read_text(encoding="utf-8").splitlines())}
    srv.shutdown()
    assert set(recs) == {it["id"] for it in first}
    for it in first:   # exactly the benchmark's prompt as the only user message, and our sampling
        sent = json.loads(recs[it["id"]]["output"].rsplit("\n", 1)[0])
        assert sent == {"model": "m", "messages": [{"role": "user", "content": it["prompt"]}], "temperature": 0.3,
                        "max_tokens": 100, "reasoning_effort": "low"}, sent
        assert parse(recs[it["id"]]["output"]) == 3 and recs[it["id"]]["reasoning"] == "r"
    print("self-check ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["generate", "score"])
    ap.add_argument("runs", nargs="*", help="score: run folders (default: every folder in Benchmarking/AIReg-Bench)")
    ap.add_argument("--name", help="generate: run folder under Benchmarking/AIReg-Bench/")
    ap.add_argument("--base_url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--model", default="openai/gpt-oss-20b")
    ap.add_argument("--api_key_env", default="OPENROUTER_API_KEY", help="name of the .env variable holding the key")
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--reasoning_effort", default="low", help="'' to leave it out")
    ap.add_argument("--max_tokens", type=int, default=16000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, help="only the first N items (pilot)")
    ap.add_argument("--repetition_penalty", type=float, help="e.g. 1.1; leave out for the paper's setup")
    a = ap.parse_args()
    if a.step == "score":
        score(a.runs or sorted(p.parent for p in OUT.glob("*/outputs.jsonl")))
        return
    if not a.name:
        ap.error("generate needs --name")
    m = llm()
    m.keep_alive()
    failed = run(OUT / a.name, a, m.key(a.api_key_env))
    if failed:
        sys.exit(f"{len(failed)} items failed; outputs.jsonl holds the rest")


if __name__ == "__main__":
    _self_check() if "--self-check" in sys.argv else main()

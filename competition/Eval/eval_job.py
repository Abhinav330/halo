"""Benchmark the SFT run's best checkpoint: two HF Jobs (commands in README.md), then score locally.

  merge     Halo training image, cpu-xl: fold the best checkpoint's adapter into charlie-halo/gpt-oss-20b-BF16 (our own export) with Halo's
            streaming merge and upload the merged model to <repo>/merged/<checkpoint>/.
  generate  stock vLLM image, h200: serve <repo>/merged/<checkpoint> and run every case of --cases (test or eval;
            aireg runs the 120 AIReg-Bench items through Eval/aireg_bench.py instead; mmlu runs Halo's own
            scripts/environments/inference/eval_env.py exam_qa on cais/mmlu, the Examiner README command, from the
            Halo source mounted at /halo, in its own venv, at Halo's sampling defaults: --temperature/--max_tokens/
            --reasoning_effort are not sent, --limit sets --num_examples)
            through Examiner/run_eval.py's generate(), so prompts and sampling are those of every Benchmarking row.
            Prints a progress bar line per finished case and uploads outputs.jsonl, meta.json and vllm.log to
            <repo>/evaluation/<name>/. Several --temperature / --reasoning_effort values make a sweep: the model loads
            once, every combination runs in turn and goes to <repo>/evaluation/<name>-t<T>-<effort>/ as soon as it is
            done (vllm.log stays in <name>/).

--scale S [S ...] (both steps): move the merged model only S of the way from the base to the fine-tune (WiSE-FT
style, against forgetting): LoRA deltas times S, whole trained tensors (embed_tokens, lm_head, router, the router
balancing biases) at base + S * (trained - base). The attention sinks stay neutralized, as trained. Each scale is its
own model, merged/<checkpoint>-s<S>/, evaluated as <name>-s<S>.

The best checkpoint is best_model_checkpoint in the last checkpoint's trainer_state.json (--checkpoint overrides).
Self-check (no GPU, no network): uv run python Eval/eval_job.py --self-check   (from competition/)
"""
import argparse, json, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

COMP = Path(__file__).resolve().parents[1]   # /comp in the jobs, competition/ locally
RUNS = {"v2": "charlie-halo/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v2",   # clear data; the repo without -v2 holds run 6b131b7a, which never trained the analysis
        "v3": "charlie-halo/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v3",   # clear + general rows, router only, lr 5e-5 (DECISION_LOG 5 Dec)
        "v4": "charlie-halo/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v4",   # v3's config on the mix-v4 data (legal rows, low-effort general rows)
        "v5a": "charlie-halo/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v5a",  # mix-v5, router frozen, attention-only LoRA, lr 5e-5
        "v5b": "charlie-halo/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v5b",  # mix-v5, router frozen, attention + experts, lr 2e-5
        "v5c": "charlie-halo/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v5c",  # v4's config on the mix-v5 data
        "v6": "charlie-halo/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v6",  # v5c's config on mix-v6 (v5 + Kimi-extra rows)
        "v6b": "charlie-halo/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v6b",  # v6 Bravo: v5c's config on mix-v6b (v5 + gpt-oss-120b rows)
        "v7": "charlie-halo/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v7"}  # v7 Alpha: v6b's config on mix-v7 (maths high only + hard-extra rows)
REPO = RUNS["v2"]   # set from --run in main()
BASE = "charlie-halo/gpt-oss-20b-BF16"   # our bf16 export of the base training decodes (Train/SFT/export_base.py); MXFP4 experts cannot take the LoRA
HALO_MERGE = "/workspace/scripts/after_training/merge_peft_adapters.py"   # Halo image, PYTHONPATH=/workspace
WORK = Path("/tmp/eval")
PORT = 8000
HALO = Path("/halo")   # mmlu: -v ./halo:/halo/halo:ro -v ./scripts:/halo/scripts:ro
HALO_PY = Path("/tmp/halo-venv/bin/python")
# Halo's locked versions (uv.lock) of its runtime deps; torch from the CPU index: the client needs no GPU
HALO_DEPS = ["torch==2.11.0", "triton==3.6.0", "transformers==5.24.1", "trl==1.14.2", "peft==0.22.0", "accelerate==1.11.0",
             "ray[default]==2.58.0", "datasets==5.0.1", "openai==1.109.1", "pydantic==2.12.3", "backoff==2.2.1",
             "typer==0.25.1", "click==8.5.0", "pandas==2.3.3", "pyarrow==24.0.0", "ruamel-yaml==0.19.1",
             "tabulate==0.9.0", "httpx==0.28.1", "huggingface-hub==1.33.0", "multiprocess==0.70.19",
             "tokenizers==0.23.1", "torchvision==0.26.0", "s3fs==2026.6.0", "boto3==1.43.0", "ddgs==9.14.4",
             "mcp==1.30.0", "faiss-cpu==1.14.2", "sentence-transformers==6.1.0", "wandb==0.25.1", "clearml==2.1.8",
             "liger-kernel==0.8.4", "flash-linear-attention==0.6.0", "fla-core==0.6.0", "bitsandbytes==0.49.2"]   # uv.lock's versions
# shortcut: skips causal-conv1d (CUDA build), gram-newton-schulz (git) and gradio; add one if an import needs it


def halo_venv():
    """Background install of the Halo client venv, so it overlaps the model load."""
    sh = (f"(command -v uv || pip install -q uv) && uv venv -q --python 3.12 {HALO_PY.parents[1]} && "
          f"uv pip install -q --python {HALO_PY} --index-strategy unsafe-best-match "
          f"--extra-index-url https://download.pytorch.org/whl/cpu " + " ".join(f"'{d}'" for d in HALO_DEPS))
    return subprocess.Popen(["bash", "-c", sh])


def run_mmlu(out_dir, served, a):
    cmd = [str(HALO_PY), "scripts/environments/inference/eval_env.py", "--env_type", "exam_qa",
           "--dataset", "cais/mmlu", "--config", "all", "--split", a.cases.removeprefix("mmlu-") if "-" in a.cases else "test", "--prompt_field", "question",
           "--answer_field", "answer", "--context_fields", "choices", "--group_by", "subject",
           "--num_examples", str(a.limit or 0), "--base_url", f"http://localhost:{PORT}/v1", "--model", served,
           "--output_path", str(out_dir / "mmlu.json"), "--max_workers", str(a.workers),
           "--request_timeout", "3600"]   # Halo's 180 s default cuts long answers at 256 in flight: retried from scratch, then scored 0
    print(" ".join(cmd), flush=True)
    with (out_dir / "mmlu.log").open("w", encoding="utf-8") as f:
        proc = subprocess.Popen(cmd, cwd=HALO, env={**__import__("os").environ, "PYTHONPATH": str(HALO)},
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            f.write(line)
            print(line, end="", flush=True)
    return [] if proc.wait() == 0 else [f"eval_env exit {proc.returncode}"]


def run_eval():
    sys.path.insert(0, str(COMP / "Examiner"))
    try:
        import jsonschema  # noqa: F401  the examiner's only non-stdlib import; the stock vLLM image may lack it
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "jsonschema"], check=True)
    import run_eval
    return run_eval


def best_from_state(state):
    return Path(state["best_model_checkpoint"]).name   # "outputs/gpt-oss-20b-lora/checkpoint-75" -> "checkpoint-75"


def best_checkpoint(api):
    from huggingface_hub import hf_hub_download
    last = max(int(f.split("/")[0].split("-")[1]) for f in api.list_repo_files(REPO)
               if f.startswith("checkpoint-") and f.endswith("/trainer_state.json"))
    state = json.loads(Path(hf_hub_download(REPO, f"checkpoint-{last}/trainer_state.json")).read_text(encoding="utf-8"))
    ckpt = best_from_state(state)
    print(f"best checkpoint: {ckpt} (eval_loss {state.get('best_metric')}, read from checkpoint-{last})", flush=True)
    return ckpt


def point_at_base(path, revision):
    """The adapter names the training container's local copy of openai/gpt-oss-20b; point it at the BF16 mirror."""
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg["base_model_name_or_path"], cfg["revision"] = BASE, revision
    path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def tag(ckpt, scale):
    return ckpt if scale == 1 else f"{ckpt}-s{scale:g}"


def scaled_config(cfg, scale):
    """adapter_config.json with every LoRA alpha times scale: PEFT and Halo's expert LoRA multiply a delta by alpha / r."""
    cfg = json.loads(json.dumps(cfg))
    cfg["lora_alpha"] *= scale
    cfg["alpha_pattern"] = {k: v * scale for k, v in (cfg.get("alpha_pattern") or {}).items()}
    if "ep_expert_lora" in cfg:
        cfg["ep_expert_lora"]["lora_alpha"] *= scale
    return cfg


def interpolated(scale):
    """Halo's whole-tensor replacement fold, moved only scale of the way from the base's tensor to the trained one."""
    def replacement(saved, dtype=None):
        def fold(base):
            replacement.folded += 1
            return (base.float() + scale * (saved.float() - base.float())).to(dtype or base.dtype)
        return fold
    replacement.folded = 0   # tensors written; 0 after a merge means Halo never used this fold
    return replacement


def halo_merge(adapter, out, scale):
    """Halo's merge script, run in this process so its whole-tensor fold can be swapped for the interpolated one."""
    import runpy
    from halo.checkpoint.tools import adapter_stream_merge as asm   # the Halo image has PYTHONPATH=/workspace
    trained = asm.__dict__.setdefault("_trained_replacement", asm._replacement)   # Halo's own, kept across scales
    fold = interpolated(scale)
    asm._replacement = trained if scale == 1 else fold
    sys.argv = [HALO_MERGE, "--adapter_dir", str(adapter), "--output_dir", str(out), "--streaming"]
    runpy.run_path(HALO_MERGE, run_name="__main__")
    if scale != 1:   # embed_tokens, lm_head, the routers and their balancing biases
        assert fold.folded, "Halo's merge never called its whole-tensor fold: this image merges differently"
        print(f"interpolated {fold.folded} whole tensors at scale {scale:g}", flush=True)


def merge(a, api):
    import shutil
    from huggingface_hub import snapshot_download
    ckpt = a.checkpoint or best_checkpoint(api)
    # The whole folder: training_provenance.json (neutralized sinks) and the router-bias sidecar are folded in too.
    adapter = Path(snapshot_download(REPO, allow_patterns=[f"{ckpt}/*"], local_dir=WORK / "adapter")) / ckpt
    cfg_path = adapter / "adapter_config.json"
    point_at_base(cfg_path, api.model_info(BASE).sha)
    trained = json.loads(cfg_path.read_text(encoding="utf-8"))
    for scale in a.scale:
        name = tag(ckpt, scale)
        cfg_path.write_text(json.dumps(scaled_config(trained, scale), indent=2), encoding="utf-8")
        out = WORK / "merged" / name
        print(f"=== merging {name} (scale {scale:g})", flush=True)
        halo_merge(adapter, out, scale)
        print(f"uploading {out} to {REPO}/merged/{name}", flush=True)
        api.upload_folder(repo_id=REPO, folder_path=out, path_in_repo=f"merged/{name}",
                          commit_message=f"{ckpt} merged into {BASE}" + ("" if scale == 1 else f" at scale {scale:g}"))
        shutil.rmtree(out)   # ~42 GB each; the job disk holds one at a time
    print("done", flush=True)


def clock(secs):
    return f"{int(secs) // 60}m{int(secs) % 60:02d}s"


def progress(n, total, failed, secs, width=30):
    bar = "#" * (width * n // total)
    return (f"[{bar:.<{width}}] {n}/{total} {n / total:4.0%}  {failed} failed  {clock(secs)} elapsed  "
            f"~{clock(secs / n * (total - n))} left")


def run_cases(cases_path, out_dir, model, base_url, a):
    """run_eval.py's generation loop, writing the same outputs.jsonl and meta.json, with a log-friendly progress bar."""
    re_ = run_eval()
    case_bytes = Path(cases_path).read_bytes().replace(b"\r\n", b"\n")
    cases = re_.ex.read_jsonl(cases_path)[:a.limit]
    g = SimpleNamespace(model=model, base_url=base_url, temperature=a.temperature, max_tokens=a.max_tokens,
                        reasoning_effort=a.reasoning_effort, teacher_prompt=None,
                        recount_summary=a.recount_summary, seed=getattr(a, "seed", None))
    meta = {"model": model, "base_url": base_url, "reasoning_effort": a.reasoning_effort, "temperature": a.temperature,
            "max_tokens": a.max_tokens, "cases": Path(cases_path).name,
            "cases_sha256": re_.hashlib.sha256(case_bytes).hexdigest()}   # run_eval's keys: --score_only accepts it
    if a.recount_summary:
        meta["recount_summary"] = True
    if g.seed is not None:   # as run_eval.py: only when set
        meta["seed"] = g.seed
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    failed, t0 = [], time.time()
    print(f"generating {len(cases)} cases with {model}, {a.workers} at a time", flush=True)
    with ThreadPoolExecutor(a.workers) as pool, (out_dir / "outputs.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for n, fut in enumerate(as_completed([pool.submit(re_.generate, c, g, "EMPTY") for c in cases]), 1):
            rec, err = fut.result()
            if rec:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            else:
                failed.append(err)
                print("FAILED", err, flush=True)
            print(progress(n, len(cases), len(failed), time.time() - t0), flush=True)
    return failed


def wait_for(server, log, timeout=1800):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if server.poll() is not None:
            sys.exit(f"vLLM exited with code {server.returncode}; last lines of its log:\n" +
                     "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]))
        try:
            urllib.request.urlopen(f"http://localhost:{PORT}/health", timeout=5)
            print(f"vLLM ready after {clock(time.time() - t0)}", flush=True)
            return
        except OSError:
            print(f"waiting for vLLM ({clock(time.time() - t0)})", flush=True)
            time.sleep(15)
    sys.exit("vLLM did not start in 30 minutes; see vllm.log in the evaluation folder")


def settings(a, name):
    """(run name, sampling) per --temperature x --reasoning_effort (x --repetition_penalty) combination; one value
    each keeps the plain name."""
    rps = getattr(a, "repetition_penalty", None) or [None]
    seeds = getattr(a, "seed", None) or [None]
    grid = [(t, e, rp, s) for s in seeds for rp in rps for e in a.reasoning_effort for t in a.temperature]
    pick = lambda t, e, rp, s: SimpleNamespace(**{**vars(a), "temperature": t, "reasoning_effort": e,
                                                  "repetition_penalty": rp, "seed": s})
    if len(grid) == 1:
        return [(name, pick(*grid[0]))]
    return [(f"{name}-t{t:g}-{e}" + (f"-rp{rp:g}" if rp else "") + ("" if s is None else f"-s{s}"), pick(t, e, rp, s))
            for t, e, rp, s in grid]


def generate(a, api):
    """Each --scale in turn: its own merged model, served and run through every setting."""
    import shutil
    ckpt = a.checkpoint or best_checkpoint(api)
    split = a.cases.removesuffix(".jsonl")
    failed = []
    for scale in a.scale:
        model = tag(ckpt, scale)
        # aireg: sft-v2-<ckpt>-aireg; Benchmarking/sft-checkpoint-75 is the v1 run
        name = a.name or f"sft-{a.run}-{model}" + ("" if split == "test" else f"-{split}")
        failed += serve_and_run(a, api, model, name)
        shutil.rmtree(WORK / "model", ignore_errors=True)   # ~42 GB per scale
    if failed:
        sys.exit(f"{len(failed)} cases failed (per setting: {sorted(set(r for r, _ in failed))}); outputs.jsonl holds the rest")
    print("done", flush=True)


def serve_and_run(a, api, model, name):
    from huggingface_hub import snapshot_download
    if model == "base":   # --checkpoint base: our BF16 base itself, served the same way (apples-to-apples with the SFT runs)
        model_dir, served = Path(snapshot_download(BASE, local_dir=WORK / "model")), BASE
    else:
        model_dir = Path(snapshot_download(REPO, allow_patterns=[f"merged/{model}/*"], local_dir=WORK / "model")) / "merged" / model
        served = f"{REPO}/merged/{model}"
    if not any(model_dir.glob("*.safetensors")):
        sys.exit(f"no model weights at {served}: run the merge job first")
    out_dir = WORK / name
    out_dir.mkdir(parents=True, exist_ok=True)
    log = out_dir / "vllm.log"
    failed = []
    with log.open("w", encoding="utf-8") as lf:
        server = subprocess.Popen(["vllm", "serve", str(model_dir), "--served-model-name", served, "--port", str(PORT),
                                   "--max-model-len", str(a.max_model_len)], stdout=lf, stderr=subprocess.STDOUT)
        venv = halo_venv() if a.cases.startswith("mmlu") else None
        try:
            wait_for(server, log)
            if venv and venv.wait() != 0:
                sys.exit("Halo venv install failed")
            for run, g in settings(a, name):
                print(f"=== {run}: temperature {g.temperature}, reasoning effort {g.reasoning_effort}, seed {g.seed}", flush=True)
                run_dir = WORK / run
                run_dir.mkdir(parents=True, exist_ok=True)
                if a.cases.startswith("mmlu"):
                    bad = run_mmlu(run_dir, served, a)
                elif a.cases == "aireg":   # AIReg-Bench, the public benchmark: Eval/aireg_bench.py
                    import aireg_bench
                    g.model, g.base_url = served, f"http://localhost:{PORT}/v1"
                    bad = aireg_bench.run(run_dir, g, progress=progress)
                else:
                    bad = run_cases(COMP / "Datasets" / "Dataset_B" / "data" / a.cases, run_dir, served,
                                    f"http://localhost:{PORT}/v1", g)
                failed += [(run, e) for e in bad]
                if run != name:   # sweep: upload each setting as it finishes; the shared vllm.log goes up at the end
                    api.upload_folder(repo_id=REPO, folder_path=run_dir, path_in_repo=f"evaluation/{run}",
                                      commit_message=f"Evaluation outputs: {run}")
        finally:   # upload whatever exists, so a failed start still leaves vllm.log on the Hub
            server.terminate()
            server.wait(60)
            print(f"uploading {out_dir} to {REPO}/evaluation/{name}", flush=True)
            api.upload_folder(repo_id=REPO, folder_path=out_dir, path_in_repo=f"evaluation/{name}",
                              commit_message=f"Evaluation outputs: {name}")
    return failed


def _self_check():
    import http.server, tempfile, threading

    assert best_from_state({"best_model_checkpoint": "outputs/gpt-oss-20b-lora/checkpoint-75"}) == "checkpoint-75"
    assert progress(1, 4, 0, 30) == "[#######.......................] 1/4  25%  0 failed  0m30s elapsed  ~1m30s left"
    assert progress(102, 102, 2, 600).startswith("[" + "#" * 30 + "] 102/102 100%  2 failed")
    one = settings(SimpleNamespace(temperature=[1.0], reasoning_effort=["low"], x=1), "n")
    assert [(r, g.temperature, g.reasoning_effort, g.x) for r, g in one] == [("n", 1.0, "low", 1)]
    grid = settings(SimpleNamespace(temperature=[0.0, 0.3, 0.6, 1.0], reasoning_effort=["low", "medium", "high"]), "n")
    assert [r for r, _ in grid][:5] == ["n-t0-low", "n-t0.3-low", "n-t0.6-low", "n-t1-low", "n-t0-medium"] and len(grid) == 12
    assert all(r == f"n-t{g.temperature:g}-{g.reasoning_effort}" for r, g in grid)
    rp = settings(SimpleNamespace(temperature=[0.3], reasoning_effort=["low"], repetition_penalty=[1.05, 1.15]), "n")
    assert [(r, g.repetition_penalty) for r, g in rp] == [("n-t0.3-low-rp1.05", 1.05), ("n-t0.3-low-rp1.15", 1.15)]
    sd = settings(SimpleNamespace(temperature=[0.3], reasoning_effort=["low"], seed=[0, 1, 2]), "n")
    assert [(r, g.seed) for r, g in sd] == [("n-t0.3-low-s0", 0), ("n-t0.3-low-s1", 1), ("n-t0.3-low-s2", 2)]
    assert [(r, g.seed) for r, g in settings(SimpleNamespace(temperature=[0.3], reasoning_effort=["low"], seed=[7]), "n")] == [("n", 7)]

    # --scale: names, every alpha scaled (the trained config untouched), whole tensors interpolated from the base
    assert [tag("checkpoint-75", s) for s in (1.0, 0.5, 0.25)] == ["checkpoint-75", "checkpoint-75-s0.5", "checkpoint-75-s0.25"]
    trained = {"r": 64, "lora_alpha": 128, "alpha_pattern": {"q_proj": 32}, "ep_expert_lora": {"r": 64, "lora_alpha": 128}}
    half = scaled_config(trained, 0.5)
    assert half == {"r": 64, "lora_alpha": 64, "alpha_pattern": {"q_proj": 16}, "ep_expert_lora": {"r": 64, "lora_alpha": 64}}
    assert trained["lora_alpha"] == 128 and trained["ep_expert_lora"]["lora_alpha"] == 128
    assert scaled_config({"lora_alpha": 16}, 0.25) == {"lora_alpha": 4, "alpha_pattern": {}}

    class T(float):   # a stand-in tensor with what the fold uses
        dtype = None
        def float(self): return T(self)
        def to(self, dtype): return (dtype, float(self))
        __add__ = lambda s, o: T(float(s) + o)
        __sub__ = lambda s, o: T(float(s) - o)
        __rmul__ = lambda s, o: T(o * float(s))
    assert interpolated(0.25)(T(10.0))(T(2.0)) == (None, 4.0)            # 2 + 0.25 * (10 - 2)
    assert interpolated(0.5)(T(10.0), "fp32")(T(2.0)) == ("fp32", 6.0)
    assert interpolated(1.0)(T(10.0))(T(2.0)) == (None, 10.0)

    class Fake(http.server.BaseHTTPRequestHandler):   # an OpenAI-compatible server that echoes the request
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            reply = {"choices": [{"message": {"content": json.dumps(body), "reasoning_content": "think"},
                                  "finish_reason": "stop"}], "usage": {"completion_tokens": 1}}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    a = SimpleNamespace(temperature=1.0, max_tokens=16000, reasoning_effort="low", workers=2, limit=3,
                        recount_summary=False)
    cases = COMP / "Datasets" / "Dataset_B" / "data" / "test.jsonl"
    with tempfile.TemporaryDirectory() as d:
        cfg = Path(d) / "adapter_config.json"
        cfg.write_text(json.dumps({"base_model_name_or_path": "/root/.cache/x", "revision": "abc", "r": 64}))
        point_at_base(cfg, "sha1")
        assert json.loads(cfg.read_text()) == {"base_model_name_or_path": BASE, "revision": "sha1", "r": 64}

        failed = run_cases(cases, Path(d), "m", f"http://127.0.0.1:{srv.server_address[1]}/v1", a)
        recs = run_eval().ex.read_jsonl(Path(d) / "outputs.jsonl")
        meta = json.loads((Path(d) / "meta.json").read_text(encoding="utf-8"))
        sd_dir = Path(d) / "seeded"
        sd_dir.mkdir()
        assert not run_cases(cases, sd_dir, "m", f"http://127.0.0.1:{srv.server_address[1]}/v1",
                             SimpleNamespace(**{**vars(a), "limit": 1, "seed": 1}))
        sd_sent = json.loads(run_eval().ex.read_jsonl(sd_dir / "outputs.jsonl")[0]["output"])
        sd_meta = json.loads((sd_dir / "meta.json").read_text(encoding="utf-8"))
    srv.shutdown()
    assert sd_sent["seed"] == 1 and sd_meta["seed"] == 1, (sd_sent, sd_meta)
    ex = run_eval().ex
    first3 = ex.read_jsonl(cases)[:3]
    assert not failed and len(recs) == 3, (failed, recs)
    assert {r["case_id"] for r in recs} == {c["case_id"] for c in first3}
    assert all(set(r) == {"case_id", "output", "reasoning", "finish_reason", "usage"} for r in recs)
    by_id = {c["case_id"]: c for c in first3}
    for r in recs:   # the request the server got: run_eval's prompt and sampling, exactly
        sent = json.loads(r["output"])
        assert sent == {"model": "m", "messages": ex.prompt(by_id[r["case_id"]]), "temperature": 1.0,
                        "max_tokens": 16000, "reasoning_effort": "low"}, sent
        assert r["reasoning"] == "think" and r["finish_reason"] == "stop"
    assert set(meta) == {"model", "base_url", "reasoning_effort", "temperature", "max_tokens", "cases", "cases_sha256"}

    # serving step --recount_summary: summary set from the findings, fenced or not; anything else untouched
    rc = run_eval().recount_summary
    zero = {s: 0 for s in ex.STATUSES}
    st = ex.STATUSES[0]
    rep = {"summary": {**zero, st: 5}, "findings": [{"status": st}, {"status": st}], "x": 1}
    fixed = json.loads(rc("```json\n" + json.dumps(rep) + "\n```"))
    assert fixed == {**rep, "summary": {**zero, st: 2}} and list(fixed) == ["summary", "findings", "x"], fixed
    assert json.loads(rc(json.dumps({"findings": []}))) == {"findings": [], "summary": zero}
    ok = json.dumps({"summary": {**zero, st: 2}, "findings": [{"status": st}] * 2})
    for t in ("not json", "[1]", '{"findings": 3}', '{"findings": [1]}', ok):
        assert rc(t) == t, t
    print("self-check ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["merge", "generate"])
    ap.add_argument("--run", choices=RUNS, default="v2", help="which SFT run: its model repo and the sft-<run>- name prefix")
    ap.add_argument("--checkpoint", help="e.g. checkpoint-75 (default: the run's best); base = our BF16 base, unmerged (use --name)")
    ap.add_argument("--name", help="evaluation folder name (default: sft-<checkpoint>)")
    ap.add_argument("--cases", default="test.jsonl", choices=["test.jsonl", "eval.jsonl", "fresh.jsonl", "aireg", "mmlu", "mmlu-validation"],
                    help="Dataset_B split (pick sampling settings on eval, report on test; fresh: new cases from make_cases.py, another seed), or aireg: AIReg-Bench, or mmlu: Halo exam_qa on cais/mmlu test (mmlu-validation: its validation split, for selection)")
    ap.add_argument("--temperature", type=float, nargs="+", default=[1.0], help="several values: a sweep")
    ap.add_argument("--max_tokens", type=int, default=16000)
    ap.add_argument("--reasoning_effort", nargs="+", default=["low"], help="several values: a sweep")
    ap.add_argument("--seed", type=int, nargs="+",
                    help="per-request sampling seed, task cases only; several: one run each (judges: 3 seeds)")
    ap.add_argument("--max_model_len", type=int, default=32768)   # prompt (~4k) + max_tokens
    ap.add_argument("--workers", type=int, default=64, help="requests in flight; vLLM batches them")
    ap.add_argument("--limit", type=int, help="only the first N cases (smoke test)")
    ap.add_argument("--recount_summary", action="store_true",
                    help="serving step: recount each report's summary from its findings (Examiner/run_eval.py)")
    ap.add_argument("--repetition_penalty", type=float, nargs="+",
                    help="vLLM repetition penalty, aireg only (Dataset_B's run_eval.py does not send it); several: a sweep")
    ap.add_argument("--scale", type=float, nargs="+", default=[1.0],
                    help="fraction of the fine-tune's change to keep (WiSE-FT); several: one model each")
    a = ap.parse_args()
    global REPO
    REPO = RUNS[a.run]
    if a.name and len(a.scale) > 1:
        ap.error("--name names one model: give one --scale")
    if any(not 0 < s <= 1 for s in a.scale):
        ap.error("--scale takes values in (0, 1]")
    if a.repetition_penalty and a.cases != "aireg":
        ap.error("--repetition_penalty works with --cases aireg only")
    if a.seed and not a.cases.endswith(".jsonl"):   # aireg_bench and Halo's MMLU build their own requests
        ap.error("--seed works with our task cases (test.jsonl, eval.jsonl) only")
    from huggingface_hub import HfApi
    (merge if a.step == "merge" else generate)(a, HfApi())


if __name__ == "__main__":
    _self_check() if "--self-check" in sys.argv else main()

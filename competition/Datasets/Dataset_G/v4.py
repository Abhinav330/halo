"""Dataset G v4: legal / compliance reasoning in other formats + general rows, mostly at low effort, for SFT v4.

Why (DECISION_LOG 5 Dec): v3 carried the gap-report template onto other legal prompts (AIReg-Bench), because the
only legal reasoning it saw was that template and "low" effort meant "task row" (79% of low rows). v4 adds legal
questions in other formats (yes/no on a document vs a rule, exam MCQs, open questions, AI Act questions) and puts
most general rows at low effort. All answers are the base gpt-oss-20b's own (self-distillation); rows with a gold
label keep only correct answers. Run from competition/:

  prompts   (free)  raw/v4_* -> data/legal/prompts.jsonl (prompt, gold label or none, reasoning effort)
  generate  (paid)  the base model answers them through OpenRouter -> data/legal/answers.jsonl (resumes)
  build     (free)  filter + gold check -> data/legal/{train,eval}.jsonl; low-heavy general pick ->
                    data/general_v4/{train,eval}.jsonl
  mix       (free)  Dataset C clear + legal + general, overlap check -> data/mix_v4/; --push publishes (dry run without)

raw/ (gitignored), pinned commits; sha256 of each file:
  v4_legalbench/  huggingface.co/datasets/nguha/legalbench @ daec8237410aa23e3faf4bc41ad8b3a7e1696826
                  task_metadata.json c81ee6d11c64eb8ae515f65cf5d7a9c6678bba5ae8a969ba649f151f8d617235, data/<task>/test.tsv
                  Only tasks whose own license (github.com/HazyResearch/legalbench/tasks/<task>/README.md) is CC BY 4.0
                  or MIT; the OPP-115, privacy_policy_entailment, consumer_contracts_qa and learned_hands tasks are NC.
  v4_lexam/       huggingface.co/datasets/LEXam-Benchmark/LEXam @ 31e57ae395f92ed7284a4c28d278c55da892b898 (CC BY 4.0)
                  mcq_4_choices/test-00000-of-00001.parquet f4c10c4271ca00fc74ff28c88fc6939479635d9ebe7b67ff8d8a28ca46d957e9
                  open_question/dev-00000-of-00001.parquet 95a51415efbf12e5294371e9cc8641df2c8cc917078d8023c997a0f5efe753de
  v4_euaiact/     huggingface.co/datasets/safelegalaidata/eu-ai-act-structured @ 496758fdecd8b30c37f397027cc801f85136548c
                  (CC BY 4.0; the Act consolidated as of 27 July 2026)
                  data/obligations.jsonl eb10d1af9ec4a538ee0ce33b4fd1e1e20a042635e72f854c4594bcff6ad03098
                  data/articles.jsonl 0c5b3bd1067b474c7159d65e632da6ebd9697b2d018cfb43cf56976c48e51eeb
                  data/articles_as_enacted.jsonl c66ce0727bc5ea17fa7b26b125e430ee752b7a7819b3e7628581d802463b21c9
                  data/annexes.jsonl 3dcf10831c5f2472736aece3a299a471e5bdbc2e4b94ba397d6dd2e3dcfdb894
  general rows: the andyrdt rollouts files of general.py.

Self-check (no network): python -I Datasets/Dataset_G/v4.py --self-check
"""
import argparse, ast, csv, hashlib, importlib.util, json, random, re, sys, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMP = HERE.parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


G = load("dataset_g_general", HERE / "general.py")   # -I drops the script dir from sys.path, so no plain import
jl, write_jl = G.jl, G.write_jl
RAW, DATA = G.RAW, G.DATA
LB, LX, AIA = RAW / "v4_legalbench", RAW / "v4_lexam", RAW / "v4_euaiact" / "data"
LEGAL, GEN4, MIX4 = DATA / "legal", DATA / "general_v4", DATA / "mix_v4"
REPO, VERSION = "charlie-halo/halo-eu-ai-act-gap-dataset-sft-mix-v4", "1.0.0"
SEED = 20251206
MEDIUM_SHARE = 0.25   # legal prompts: the rest at low, the effort we serve and AIReg-Bench uses
LB_FAMILIES = {   # task-name prefix: prompts drawn (even over the family's tasks, even over labels where possible)
    "supply_chain_disclosure_": 160,   # does a disclosure meet a stated requirement: closest to our task
    "contract_nli_": 112, "hearsay": 40, "telemarketing_sales_rule": 30, "privacy_policy_qa": 40}
N_LEXAM = {"mcq": 150, "open": 60}
N_AIA = {"actor": 70, "explain": 50, "evidence": 50}
N_LEGAL_EVAL = 30
N_GEN = {"train": 370, "eval": 30}
GEN_SHARES = {"ultrachat": 0.65, "oasst1": 0.20, "gsm8k": 0.10, "mbpp": 0.05}
EFFORT_SHARES = {"low": 0.70, "medium": 0.20, "high": 0.10}   # renormalised over the efforts a source has
ACTORS = ["provider", "deployer", "importer", "distributor", "authorised-representative", "commission", "ai-office",
          "notified-body", "member-state", "market-surveillance-authority", "gpai-provider", "ai-board"]
SHINGLE = 12


def sha(t):
    return hashlib.sha256(t.encode()).hexdigest()[:12]


def final_line(space):
    return f'\n\nEnd your reply with the line "Final answer: X", where X is {", ".join(space[:-1])} or {space[-1]}.'


def parse_final(text):
    """The label after the last 'Final answer:' (markdown stripped), or None."""
    m = re.findall(r"final answer\s*[:\-]\s*\**\s*([A-Za-z]+)", text or "", re.I)
    return m[-1].lower() if m else None


def lb_prompt(instruction, x, space):
    p = instruction.replace("{{text}}", x["text"].strip()).replace("{{question}}", (x.get("question") or "").strip())
    p = re.sub(r"\n(Answer|Label|A):\s*$", "", p.strip())   # completion-style stub; this is a chat prompt
    return p + final_line(space)


def legalbench(rng):
    csv.field_size_limit(10 ** 8)
    meta = json.loads((LB / "task_metadata.json").read_text(encoding="utf-8"))
    out = []
    for fam, want in LB_FAMILIES.items():
        tasks = sorted(t.name for t in (LB / "data").iterdir() if t.name.startswith(fam))
        assert tasks, f"no LegalBench task {fam}* in {LB}"
        for i, t in enumerate(tasks):
            k = want // len(tasks) + (i < want % len(tasks))
            space = meta[t]["answer_space"]
            rows = [x for x in csv.DictReader((LB / "data" / t / "test.tsv").open(encoding="utf-8"), delimiter="\t")
                    if len(lb_prompt(meta[t]["instruction"], x, space)) <= G.MAX_PROMPT_CHARS]
            by = {lab: [x for x in rows if x["answer"] == lab] for lab in space}
            pick = []
            for j, lab in enumerate(sorted(by, key=lambda l: len(by[l]))):   # smallest label first, rest fills up
                n = min(len(by[lab]), (k - len(pick)) // (len(by) - j))
                pick += rng.sample(by[lab], n)
            for x in pick:
                p = lb_prompt(meta[t]["instruction"], x, space)
                out.append({"id": f"lb-{t}-{x['index']}", "source": f"legalbench/{t}", "kind": "legal-legalbench",
                            "prompt": p, "gold": x["answer"].lower(), "license": "MIT" if t == "privacy_policy_qa" else "CC BY 4.0"})
    return out


def lexam(rng):
    import pyarrow.parquet as pq
    mcq = [x for x in pq.read_table(LX / "mcq_4_choices" / "test-00000-of-00001.parquet").to_pylist() if x["language"] == "en"]
    opn = [x for x in pq.read_table(LX / "open_question" / "dev-00000-of-00001.parquet").to_pylist() if x["language"] == "en"]
    out = []
    for x in rng.sample(mcq, N_LEXAM["mcq"]):
        ch = x["choices"] if isinstance(x["choices"], list) else ast.literal_eval(x["choices"])
        assert len(ch) == 4, x["id"]
        p = x["question"].strip() + "\n\n" + "\n".join(f"{l}. {c}" for l, c in zip("ABCD", ch)) + final_line(list("ABCD"))
        out.append({"id": f"lexam-mcq-{x['id']}", "source": f"lexam/mcq/{x['course']}", "kind": "legal-lexam",
                    "prompt": p, "gold": "abcd"[int(x["gold"])], "license": "CC BY 4.0"})
    opn = [x for x in opn if len(x["question"]) <= G.MAX_PROMPT_CHARS]
    for x in rng.sample(opn, min(N_LEXAM["open"], len(opn))):
        out.append({"id": f"lexam-open-{x['id']}", "source": f"lexam/open/{x['course']}", "kind": "legal-lexam",
                    "prompt": x["question"].strip(), "gold": None, "license": "CC BY 4.0"})
    return out


def ai_act(rng):
    """Questions on single provisions of the amended Act, in formats unlike the gap report (no system, no verdict list)."""
    arts = {str(a["article"]): a for a in jl(AIA / "articles.jsonl")}
    obs = jl(AIA / "obligations.jsonl")

    def para(o):
        a = arts.get(str(o["article"]))
        ps = a["paragraphs"] if a and isinstance(a["paragraphs"], list) else []
        hit = [p["text"] for p in ps if str(p.get("number")) == str(o["paragraph"])]
        return (hit[0] if hit else o["quote"].strip('"')).strip()

    def ref(o):
        return f"Article {o['article']}" + (f"({o['paragraph']})" if o["paragraph"] else "")

    out, used = [], set()
    single = [o for o in obs if len(o["actor"]) == 1 and o["actor"][0] in ACTORS]
    for o in rng.sample(single, N_AIA["actor"]):
        gold = o["actor"][0]
        opts = [gold] + rng.sample([a for a in ACTORS if a != gold], 3)
        rng.shuffle(opts)
        p = (f"Under the EU AI Act (as amended), who has to act on this provision of {ref(o)}?\n\n\"{para(o)}\"\n\n"
             + "\n".join(f"{l}. {a.replace('-', ' ')}" for l, a in zip("ABCD", opts)) + final_line(list("ABCD")))
        out.append({"id": f"aia-actor-{o['obligation_id']}", "source": "eu-ai-act-structured/actor", "kind": "legal-aiact",
                    "prompt": p, "gold": "abcd"[opts.index(gold)], "license": "CC BY 4.0"})
        used.add(o["obligation_id"])
    rest = [o for o in obs if o["obligation_id"] not in used]
    doc = [o for o in rest if o["obligation_type"] in ("requirement", "documentation", "data-governance", "record-keeping",
                                                       "transparency", "human-oversight", "risk-management")
           and set(o["actor"]) & {"provider", "deployer"}]
    for o in rng.sample(doc, N_AIA["evidence"]):
        p = (f"A compliance officer asks: what would an AI system's documentation need to show to demonstrate that "
             f"{ref(o)} of the EU AI Act is met? Keep it short and practical.\n\n\"{para(o)}\"")
        out.append({"id": f"aia-evidence-{o['obligation_id']}", "source": "eu-ai-act-structured/evidence",
                    "kind": "legal-aiact", "prompt": p, "gold": None, "license": "CC BY 4.0"})
        used.add(o["obligation_id"])
    for o in rng.sample([o for o in rest if o["obligation_id"] not in used], N_AIA["explain"]):
        p = f"Explain in plain language what {ref(o)} of the EU AI Act says and who it concerns.\n\n\"{para(o)}\""
        out.append({"id": f"aia-explain-{o['obligation_id']}", "source": "eu-ai-act-structured/explain",
                    "kind": "legal-aiact", "prompt": p, "gold": None, "license": "CC BY 4.0"})
    return out


def group(it):
    """legalbench/<task family>, lexam/mcq|open, eu-ai-act-structured/<format>: for counts."""
    src, _, rest = it["source"].partition("/")
    return f"{src}/{rest.split('_')[0] if src == 'legalbench' else rest.split('/')[0]}"


def prompts():
    rng = random.Random(SEED)
    items = legalbench(rng) + lexam(rng) + ai_act(rng)
    for it in items:
        it["effort"] = "medium" if rng.random() < MEDIUM_SHARE else "low"
        assert "<|" not in it["prompt"] and len(it["prompt"]) <= G.MAX_PROMPT_CHARS, it["id"]
    ids = [it["id"] for it in items]
    assert len(ids) == len(set(ids)), "an id twice"
    write_jl(LEGAL / "prompts.jsonl", items)
    print(f"{len(items)} prompts -> {LEGAL / 'prompts.jsonl'}")
    print("  by source:", dict(Counter(group(it) for it in items)))
    print("  with gold:", sum(it["gold"] is not None for it in items), " efforts:", dict(Counter(it["effort"] for it in items)))


def generate(a):
    m = load("examiner_llm", COMP / "Examiner" / "llm.py")
    m.keep_alive()
    key = m.key(a.api_key_env)
    items = jl(LEGAL / "prompts.jsonl")[:a.limit]
    out = LEGAL / "answers.jsonl"
    done = {r["id"] for r in jl(out)} if out.exists() else set()
    todo = [it for it in items if it["id"] not in done]
    (LEGAL / "generate_meta.json").write_text(json.dumps(
        {"model": a.model, "base_url": a.base_url, "temperature": a.temperature, "max_tokens": a.max_tokens,
         "reasoning_effort": "per prompt (low / medium)"}, indent=1), encoding="utf-8")

    def ask(it):
        body = {"model": a.model, "messages": [{"role": "user", "content": it["prompt"]}], "temperature": a.temperature,
                "max_tokens": a.max_tokens, "reasoning_effort": it["effort"]}
        try:
            r = m.chat(a.base_url, key, body)
            msg = r["choices"][0]["message"]
        except (RuntimeError, KeyError, IndexError, TypeError) as e:
            return None, f"{it['id']}: {str(e)[:200]}"
        return {"id": it["id"], "output": msg.get("content") or "",
                "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
                "finish_reason": r["choices"][0].get("finish_reason"), "usage": r.get("usage"),
                "model": r.get("model"), "provider": r.get("provider")}, None

    print(f"{len(todo)} to answer ({len(done)} already in {out.name}) with {a.model}, {a.workers} at a time", flush=True)
    failed, t0 = [], time.time()
    with ThreadPoolExecutor(a.workers) as pool, out.open("a", encoding="utf-8", newline="\n") as f:
        for n, fut in enumerate(as_completed([pool.submit(ask, it) for it in todo]), 1):
            rec, err = fut.result()
            if rec:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            else:
                failed.append(err)
            if n % 25 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}  failed {len(failed)}  {time.time() - t0:.0f}s", flush=True)
    for e in failed:
        print("  failed:", e)
    print("Run generate again to retry the failed ones." if failed else "done.")


def problem(it, ans):
    """Why an answer is unusable, or None: general.py's checks, plus cut-off and wrong-vs-gold."""
    if ans.get("finish_reason") != "stop":
        return f"finish {ans.get('finish_reason')}"
    bad = G.problem({"user_content": it["prompt"], "system_reasoning_effort": it["effort"],
                     "assistant_content": ans["output"], "assistant_thinking": ans["reasoning"]})
    if bad:
        return bad
    if it["gold"] is not None:
        got = parse_final(ans["output"])
        if got is None:
            return "no final answer"
        if got != it["gold"]:
            return "wrong"
    return None


def legal_row(it, ans, split):
    return {"messages": [{"role": "user", "content": it["prompt"]},
                         {"role": "assistant", "content": ans["output"].strip(), "thinking": ans["reasoning"].strip()}],
            "reasoning_effort": it["effort"], "case_id": f"{it['id'][:80]}-{sha(it['prompt'])}", "kind": it["kind"],
            "split": split, "source_run": f"openrouter:{ans.get('model') or 'openai/gpt-oss-20b'}", "wrong_vs_gold": []}


def general_v4(rng):
    """General rows as in general.py, but most at low effort (gsm8k and mbpp have none at low)."""
    import pyarrow.parquet as pq
    total, picked = sum(N_GEN.values()), []
    v3 = {r["case_id"] for s in ("train", "eval") for r in (jl(DATA / "general" / f"{s}.jsonl") if (DATA / "general" / f"{s}.jsonl").exists() else [])}
    for src, share in GEN_SHARES.items():
        by = {}
        for o in pq.read_table(RAW / G.SOURCES[src][0]).to_pylist():
            if not G.problem(o):
                by.setdefault(o["system_reasoning_effort"], []).append(o)
        want, have = round(total * share), [e for e in EFFORT_SHARES if e in by]
        w = sum(EFFORT_SHARES[e] for e in have)
        ks = {e: round(want * EFFORT_SHARES[e] / w) for e in have}
        ks[have[0]] += want - sum(ks.values())
        for e, k in ks.items():
            picked += [(src, o) for o in rng.sample(by[e], k)]
    rng.shuffle(picked)
    rows = {"eval": [G.row(s, o, "eval") for s, o in picked[:N_GEN["eval"]]],
            "train": [G.row(s, o, "train") for s, o in picked[N_GEN["eval"]:]]}
    for s, rs in rows.items():
        write_jl(GEN4 / f"{s}.jsonl", rs)
        print(f"general {s}: {len(rs)} rows, efforts {dict(Counter(r['reasoning_effort'] for r in rs))}, "
              f"kinds {dict(Counter(r['kind'] for r in rs))}, also in v3's general rows {sum(r['case_id'] in v3 for r in rs)}")


def build():
    rng = random.Random(SEED)
    items = {it["id"]: it for it in jl(LEGAL / "prompts.jsonl")}
    answers = jl(LEGAL / "answers.jsonl") if (LEGAL / "answers.jsonl").exists() else []
    why, keep = Counter(), []
    for ans in answers:
        it = items[ans["id"]]
        bad = problem(it, ans)
        why[(group(it), "gold" if it["gold"] is not None else "open", bad or "kept")] += 1
        if not bad:
            keep.append((it, ans))
    print(f"legal answers: {len(answers)} of {len(items)} prompts answered; kept {len(keep)}")
    for k, n in sorted(why.items()):
        print(f"  {k}: {n}")
    rng.shuffle(keep)
    rows = {"eval": [legal_row(it, a, "eval") for it, a in keep[:N_LEGAL_EVAL]],
            "train": [legal_row(it, a, "train") for it, a in keep[N_LEGAL_EVAL:]]}
    for s, rs in rows.items():
        write_jl(LEGAL / f"{s}.jsonl", rs)
        print(f"legal {s}: {len(rs)} rows, efforts {dict(Counter(r['reasoning_effort'] for r in rs))}, "
              f"kinds {dict(Counter(r['kind'] for r in rs))}")
    general_v4(rng)


def shingles(text, n=SHINGLE):
    w = re.findall(r"\w+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def overlap_ref():
    """12-word shingles of AIReg-Bench prompts and our eval/test case documents, minus any that are law text
    (both sides quote the Act; that is not a leak)."""
    law = set()
    for f in ("articles.jsonl", "articles_as_enacted.jsonl", "annexes.jsonl"):
        for r in jl(AIA / f):
            law |= shingles(json.dumps(r, ensure_ascii=False).replace("\\n", " "))
    ref = set()
    for r in jl(COMP / "Datasets" / "AIReg-Bench" / "prompts.jsonl"):
        ref |= shingles(r["prompt"])
    for s in ("eval", "test"):
        for r in jl(COMP / "Datasets" / "Dataset_B" / "data" / f"{s}.jsonl"):
            ref |= shingles(r["description"])
    return ref - law


def mix(push):
    rng = random.Random(SEED)
    new = {s: jl(LEGAL / f"{s}.jsonl") + jl(GEN4 / f"{s}.jsonl") for s in ("train", "eval")}
    ref, dropped = overlap_ref(), []
    for s in new:
        kept = []
        for r in new[s]:
            hit = shingles(r["messages"][0]["content"] + " " + r["messages"][-1]["content"]) & ref
            (dropped if hit else kept).append((r["case_id"], sorted(hit)[:1]) if hit else r)
        new[s] = kept
    print(f"overlap check ({SHINGLE}-word shingles vs AIReg-Bench + our eval/test documents, law text excluded): "
          f"{len(dropped)} rows dropped {dropped[:5]}")
    out = {}
    for s in ("train", "eval", "test"):
        rs = jl(G.CLEAR / f"{s}.jsonl") + new.get(s, [])   # test stays Dataset C's
        rng.shuffle(rs)
        out[s] = rs
    ids = [{r["case_id"] for r in out[s]} for s in out]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]), "an id is in two splits"
    assert all(r["split"] == s for s in out for r in out[s]), "a row is in the wrong split"
    assert all(len(ids[i]) == len(out[s]) for i, s in enumerate(out)), "an id twice in a split"
    for s, rs in out.items():
        write_jl(MIX4 / f"{s}.jsonl", rs)
        low = [r for r in rs if r["reasoning_effort"] == "low"]
        print(f"{s}: {len(rs)} rows, kinds {dict(Counter(r['kind'].split('-')[0] if r['kind'].startswith(('general', 'legal')) else 'task' for r in rs))}, "
              f"low-effort rows {len(low)} of which task {sum(not r['kind'].startswith(('general', 'legal')) for r in low)}")
    files = {f"data/{s}.jsonl": (MIX4 / f"{s}.jsonl").read_bytes() for s in out}
    files["README.md"] = card(out, files).encode("utf-8")
    B = load("dataset_b_hf", COMP / "Datasets" / "Dataset_B" / "HF_dataset_create.py")
    if push:
        B.publish(files, REPO, VERSION, "SFT mix v4")
    else:
        print(files["README.md"].decode() + "\ndry run: nothing uploaded. Use --push to publish.")
    print(f"repo {REPO}  tag v{VERSION}  public")
    for path, b in files.items():
        print(f"  {path}  {len(b):,} bytes  sha256 {hashlib.sha256(b).hexdigest()}")


CARD = """---
pretty_name: EU AI Act Gap Reports + self-distilled legal and general reasoning (SFT mix v4)
language:
- en
license: cc-by-4.0
tags:
- eu-ai-act
- compliance
- legal-reasoning
- reasoning
- self-distillation
- white-circle-halo-competition
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.jsonl
  - split: eval
    path: data/eval.jsonl
  - split: test
    path: data/test.jsonl
- config_name: sft
  data_files:
  - split: train
    path: data/train.jsonl
  - split: validation
    path: data/eval.jsonl
---

# EU AI Act Gap Reports + self-distilled legal and general reasoning (SFT mix v4)

Made for the **White Circle Halo Competition** (track `ft-gpt-oss`) to fine-tune gpt-oss-20b on EU AI Act gap reports
without carrying that report's template onto other legal questions. **Version {version} (frozen):** use the
`v{version}` tag.

| File | Rows | Task rows | Legal rows | General rows | sha256 |
|---|---|---|---|---|---|
{files}

## What is in it

- **Task rows** (`kind` not starting with `general` or `legal`): Dataset C's `clear` rows unchanged,
  [charlie-halo/halo-eu-ai-act-gap-dataset-sft](https://huggingface.co/datasets/charlie-halo/halo-eu-ai-act-gap-dataset-sft)
  `v1.0.0`. Reasoning effort `low`.
- **Legal rows** (`kind` `legal-<source>`): the base gpt-oss-20b's own answers (through OpenRouter, temperature
  {temperature}) to legal prompts in other formats, at effort low or medium (the row's `reasoning_effort`):
  - `legal-legalbench`: yes/no questions from [LegalBench](https://huggingface.co/datasets/nguha/legalbench) tasks
    licensed CC BY 4.0 or MIT only: `supply_chain_disclosure_*`, `contract_nli_*`, `hearsay`,
    `telemarketing_sales_rule` (CC BY 4.0), `privacy_policy_qa` (MIT);
  - `legal-lexam`: English law-exam questions from [LEXam](https://huggingface.co/datasets/LEXam-Benchmark/LEXam)
    (CC BY 4.0): 4-choice MCQs (its test split) and open questions (its dev split);
  - `legal-aiact`: questions on single provisions of the EU AI Act as amended, built from
    [eu-ai-act-structured](https://huggingface.co/datasets/safelegalaidata/eu-ai-act-structured) (CC BY 4.0):
    who must act (4 choices), what documentation would show compliance, and a plain-language explanation.
  Rows with a gold label (LegalBench, LEXam MCQ, AI Act "who") keep only answers whose final line matches it.
  Dropped also: cut-off answers, answers without reasoning, harmony special tokens, repeated loops. Open answers
  are not checked for correctness.
- **General rows** (`kind` `general-<source>`): base gpt-oss-20b answers from
  [andyrdt/gpt-oss-20b-rollouts](https://huggingface.co/datasets/andyrdt/gpt-oss-20b-rollouts) (MIT), as in v1 of
  the mix, but sampled mostly at low effort (low {low}%, medium {medium}%, high {high}% where a source has them;
  gsm8k and mbpp have no low-effort rows).
- Efforts over all rows: {efforts}.
- Overlap check: no legal or general row shares a {shingle}-word run with AIReg-Bench's prompts or with our eval/test
  case documents (runs that are text of the Act itself excluded).
- `test` holds only task rows. Never train or tune on it.

## Limits

- LegalBench is mostly US law; LEXam mostly Swiss and international law. They are there to teach other legal
  formats, not EU facts. LEXam MCQs come from its test split: do not use this mix's model to report on LEXam.
- Open legal answers are the base model's output and are not checked.

## License

CC BY 4.0 for the mix (the task rows are MIT; general rows MIT with their prompts' licences as in v1). Attribution:
Guha et al. 2023, *LegalBench* (and each task's source, listed on its LegalBench page); Fan et al. 2025, *LEXam*;
safelegalaidata, *eu-ai-act-structured*; the EU AI Act text is from EUR-Lex (© European Union). privacy_policy_qa:
Ravichander et al. 2019 (MIT). mbpp: Austin et al. 2021 (CC BY 4.0). The gpt-oss models are Apache-2.0.
"""


def card(out, files):
    kind = lambda r: "general" if r["kind"].startswith("general") else "legal" if r["kind"].startswith("legal") else "task"
    meta = LEGAL / "generate_meta.json"
    temp = json.loads(meta.read_text(encoding="utf-8"))["temperature"] if meta.exists() else "?"
    return CARD.format(
        version=VERSION, temperature=temp, shingle=SHINGLE,
        low=round(EFFORT_SHARES["low"] * 100), medium=round(EFFORT_SHARES["medium"] * 100), high=round(EFFORT_SHARES["high"] * 100),
        files="\n".join(f"| `data/{s}.jsonl` | {len(rs):,} | " + " | ".join(f"{sum(kind(r) == k for r in rs):,}" for k in ("task", "legal", "general"))
                        + f" | `{hashlib.sha256(files[f'data/{s}.jsonl']).hexdigest()}` |" for s, rs in out.items()),
        efforts=", ".join(f"{e} {n}" for e, n in sorted(Counter(r["reasoning_effort"] for rs in out.values() for r in rs).items())))


def self_check():
    assert parse_final("blah\n\n**Final answer:** Yes") == "yes"
    assert parse_final("Final answer: No\n...\nFinal answer - B") == "b"
    assert parse_final("The answer is yes.") is None
    p = lb_prompt("Clause: {{text}}\nQuestion: {{question}}\nLabel:", {"text": " x ", "question": "q?"}, ["Relevant", "Irrelevant"])
    assert p.startswith("Clause: x\nQuestion: q?") and "Label:" not in p and p.endswith('X is Relevant or Irrelevant.'), p
    it = {"id": "lb-t-1", "kind": "legal-legalbench", "prompt": "Is it? " + final_line(["Yes", "No"]), "gold": "yes", "effort": "low"}
    ok = {"output": "It is.\n\nFinal answer: Yes", "reasoning": "Check the clause. It says so.", "finish_reason": "stop"}
    assert problem(it, ok) is None
    assert problem(it, {**ok, "output": "Final answer: No"}) == "wrong"
    assert problem(it, {**ok, "output": "Yes."}) == "no final answer"
    assert problem(it, {**ok, "finish_reason": "length"}) == "finish length"
    assert problem({**it, "gold": None}, {**ok, "output": "Anything."}) is None
    assert problem(it, {**ok, "reasoning": ""}) == "no reasoning"
    r = legal_row(it, ok, "train")
    clear = jl(G.CLEAR / "train.jsonl")[0] if (G.CLEAR / "train.jsonl").exists() else None
    if clear:
        assert set(r) == set(clear), set(r) ^ set(clear)
    assert [m["role"] for m in r["messages"]] == ["user", "assistant"] and r["reasoning_effort"] == "low"
    a = "the provider shall keep the logs automatically generated by the high risk ai system for at least six months"
    assert shingles(a) and not shingles("too short to count")
    assert shingles("x " + a) & shingles(a + " y")
    print("self-check ok" + ("" if clear else " (Dataset C clear rows not built here; column check skipped)"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", nargs="?", choices=("prompts", "generate", "build", "mix"))
    ap.add_argument("--push", action="store_true", help="mix: upload to Hugging Face (default: dry run)")
    ap.add_argument("--model", default="openai/gpt-oss-20b")
    ap.add_argument("--base_url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--api_key_env", default="OPENROUTER_API_KEY")
    ap.add_argument("--temperature", type=float, default=1.0, help="gpt-oss's recommended sampling; rejection-sampled after")
    ap.add_argument("--max_tokens", type=int, default=16000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="generate: only the first N prompts (smoke test)")
    ap.add_argument("--self-check", action="store_true")
    a = ap.parse_args()
    if a.self_check:
        return self_check()
    if a.step == "prompts":
        prompts()
    if a.step == "generate":
        generate(a)
    if a.step == "build":
        build()
    if a.step == "mix":
        mix(a.push)


if __name__ == "__main__":
    main()

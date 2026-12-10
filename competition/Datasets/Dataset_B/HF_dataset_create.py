"""Split dataset_b.jsonl into train/eval/test and publish it as a public Hugging Face dataset
(White Circle Halo Competition).

dataset_b.jsonl (11.9 MB) is not in git; the local copy must match FROZEN_SHA.
Step 1, always: split it by system, 80/10/10, stratified by case kind, seed SEED, and write
data/{train,eval,test}.jsonl next to this script. Same input and seed give the same bytes, and the split
files are committed, so the repo and Hugging Face hold the same data.
Step 2, --push only: upload those files and the card, tag v<VERSION> and check each file's sha256 from a
signed-out download. Without --push it prints the card.
HF_TOKEN is read from the repo-root .env, else from `hf auth login`. A tag that already exists is never moved: bump VERSION instead.
"""
import argparse, hashlib, json, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "dataset_b.jsonl"
FROZEN_SHA = "d6010b592d3364d16c6b44f1b0e04cf14a5b4cba5a831638e82bb0c4da5510cc"   # the frozen 1,016 cases
REPO_ID = "charlie-halo/halo-eu-ai-act-gap-cases"
VERSION = "1.0.0"
SEED = 3333
SPLITS = ("train", "eval", "test")
RULEBOOK = "charlie-halo/eu-ai-act-rulebook"
ENV = HERE.parents[2] / ".env"

YAML = """---
pretty_name: EU AI Act Gap Cases (Dataset B)
language:
- en
license: mit
tags:
- eu-ai-act
- legal
- compliance
- synthetic
- white-circle-halo-competition
size_categories:
- 1K<n<10K
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.jsonl
  - split: eval
    path: data/eval.jsonl
  - split: test
    path: data/test.jsonl
---
"""

CARD = """
# EU AI Act Gap Cases (Dataset B)

This dataset was made for the **White Circle Halo Competition** (track `ft-gpt-oss`). It holds synthetic
descriptions of AI systems, each with a gold EU AI Act gap label for every requirement it names. We use it to
post-train gpt-oss-20b to write a fixed-schema gap report from such a description.

Every requirement ID points at the rulebook, [Dataset A](https://huggingface.co/datasets/{rulebook}) (`v2.0.0`).

**Version {version} (frozen).** Use the `v{version}` tag of this repository to get exactly these files.

| File | Cases | sha256 |
|---|---|---|
{files}

## Splits

{n} cases, one JSON object per line, one AI system per case, so no system is in two splits. The split is 80/10/10,
drawn per case kind with seed `{seed}`, so every split has the same mix of normal, clean and trap cases. The test
split is frozen: we never train or tune on it.

| Case kind | train | eval | test |
|---|---|---|---|
{kinds}

| Gold status | Labels |
|---|---|
{golds}

Fields:

- `case_id`, `system_id`: the case and the system it describes (one case per system).
- `kind`: `normal`, `clean`, or a trap (`trap_biometric`, `trap_planned`, `trap_subtle`) that tests a known way
  to get the classification or the evidence wrong.
- `profile`: the facts of the system (role, Annex III point or Annex I basis, conformity route, GPAI, deployer...).
- `ids`: the requirement IDs this case is scored on.
- `brief`: what the writer was told to do with each topic: `covered`, `shortfall`, `silent`, `partial`, or
  `not_applicable`.
- `leaves`: the requirements whose topic the writer was told about.
- `gold`: the label for every ID in `ids`: `met`, `gap`, `insufficient_information`, `not_applicable` or
  `not_assessable`.
- `style`, `length`: the document type and the target word range the writer was given.
- `description`: the text the model reads.
- `generator`: the writer model, prompt version and prompt hash. (The API token counts were removed before
  publishing.)

## How it was made

- A seeded script (seed `{seed}`) drew each system's facts, the requirement IDs and a brief for each ID. Gold
  labels follow from the facts and the brief by fixed rules, not from a model:
  `covered` → `met`, `shortfall` → `gap`, `silent` / `partial` → `insufficient_information`; requirements that
  do not bind this system → `not_applicable`; requirements that a description cannot settle → `not_assessable`.
- The topic sentence the writer got for each requirement was written by Claude (AI) and then reviewed by a human.
- `{writer}` wrote each description from the facts and briefs (writer styles: {n_styles} document types).
- 1,024 cases were planned. The writer failed on 8, which were dropped, so {n} remain.
- After a hand audit, two label rules were fixed locally without changing any text: a parent requirement now
  binds whenever one of its sub-points does, and the Annex VIII certificate items (A-8, A-9) are `not_applicable`
  unless a notified body is involved.

## Limits

- The descriptions are synthetic. They are not real systems or real compliance documents.
- Labels are statuses only. There are no gold evidence quotes.
- Some labels are noisy:
  - A "silent" topic is sometimes partly implied by the text of a "covered" one.
  - AIA-AVIII-A-3 (authorised representative) is labelled without a fact that settles it.
  - Where A-8 or A-9 was relabelled `not_applicable`, the text may still mention a certificate.
  - In 4 cases (s3333-0139, -0167, -0359, -0777) the writer was told to say nothing about AIA-49-4 while describing AIA-49-4-b.
- The labels are a working aid for training and evaluation, not legal advice.

## License

MIT for the cases and labels. The requirement texts they refer to are in Dataset A, under its own terms.
"""


def load():
    if not DATA.exists():
        sys.exit(f"{DATA} missing. It is not in git; the published splits are at https://huggingface.co/datasets/{REPO_ID}"
                 f" (tag v{VERSION}). This script only needs it to publish a new version.")
    data = DATA.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != FROZEN_SHA:
        sys.exit(f"{DATA.name} does not match FROZEN_SHA; Dataset B is frozen. Change FROZEN_SHA only on purpose.")
    return [json.loads(l) for l in data.decode("utf-8").splitlines()]


def split(recs):
    """80/10/10 by system, per case kind, seeded. Test is cut first."""
    by_kind, out, rng = defaultdict(list), {s: [] for s in SPLITS}, random.Random(SEED)
    for r in sorted(recs, key=lambda r: r["case_id"]):
        by_kind[r["kind"]].append(r)
    for kind in sorted(by_kind):
        rs = by_kind[kind]
        rng.shuffle(rs)
        k = round(len(rs) / 10)
        out["test"] += rs[:k]
        out["eval"] += rs[k:2 * k]
        out["train"] += rs[2 * k:]
    systems = [{r["system_id"] for r in out[s]} for s in SPLITS]
    assert sum(map(len, systems)) == len(set().union(*systems)) == len(recs), "a system is in two splits"
    return {s: sorted(out[s], key=lambda r: r["case_id"]) for s in SPLITS}


def public(r):
    """Drop the API token counts: their type differs between rows, which breaks Arrow loading, and nobody needs them."""
    return {**r, "generator": {k: v for k, v in r["generator"].items() if k != "usage"}}


def jsonl(recs):
    return "".join(json.dumps(public(r), ensure_ascii=False) + "\n" for r in recs).encode("utf-8")


def card(recs, parts, files):
    assert len({r["case_id"] for r in recs}) == len(recs), "duplicate case_id"
    assert all(set(r["gold"]) == set(r["ids"]) for r in recs), "gold does not cover ids"
    kinds = {s: Counter(r["kind"] for r in parts[s]) for s in SPLITS}
    return YAML + CARD.format(
        rulebook=RULEBOOK, version=VERSION, seed=SEED, n=f"{len(recs):,}",
        files="\n".join(f"| `{p}` | {len(parts[s]):,} | `{hashlib.sha256(files[p]).hexdigest()}` |"
                        for s, p in zip(SPLITS, files)),
        kinds="\n".join(f"| `{k}` | " + " | ".join(str(kinds[s][k]) for s in SPLITS) + " |"
                        for k, _ in Counter(r["kind"] for r in recs).most_common()),
        golds="\n".join(f"| `{k}` | {v:,} |" for k, v in Counter(s for r in recs for s in r["gold"].values()).most_common()),
        writer=", ".join(sorted({r["generator"]["model"] for r in recs})),
        n_styles=len({r["style"] for r in recs}))


def hf_token():
    env = dict(re.findall(r"^([A-Z_]+)=(.*)$", ENV.read_text(encoding="utf-8"), re.M)) if ENV.exists() else {}
    token = env.get("HF_TOKEN", "").strip().strip("\"'")
    if not token:  # fall back to `hf auth login`
        from huggingface_hub import get_token
        token = get_token() or sys.exit(f"HF_TOKEN missing in {ENV} and no `hf auth login` token")
    return token


TEST_NOTE = ("- No `test` split here: it held teacher answers on the test split of "
             "[charlie-halo/halo-eu-ai-act-gap-cases](https://huggingface.co/datasets/charlie-halo/halo-eu-ai-act-gap-cases) "
             "and was removed on 8 Dec 2026 so that no training repo carries eval cases. No training run read it.")


def drop_test(files):
    """Training repos never carry Dataset B's test cases (8 Dec): drop data/test.jsonl and every card line naming it.
    The local data/<mix>/test.jsonl files are still written; they only stay off the Hub."""
    files = {p: b for p, b in files.items() if p != "data/test.jsonl"}
    t = files["README.md"].decode("utf-8").replace("  - split: test\n    path: data/test.jsonl\n", "", 1)
    t = "\n".join(l for l in t.split("\n") if not l.startswith("| `data/test.jsonl` |"))
    t = re.sub(r"- `test`(?:[^\n]|\n  )*?Never train or tune on it\.", TEST_NOTE, t)
    t = t.replace("eval and test: not filtered", "eval: not filtered")
    assert "data/test.jsonl" not in t and "Never train or tune on it" not in t, "card still names the test split"
    files["README.md"] = t.encode("utf-8")
    return files


HALO = "https://github.com/whitecircle/halo"
HALO_NOTE = ("> Part of our White Circle Halo Competition entry (track `ft-gpt-oss`), whose models are fine-tuned with "
             f"[Halo]({HALO}). Writeup: [charlie-halo/charlie-eu-ai-act-gap-auditor]"
             "(https://huggingface.co/spaces/charlie-halo/charlie-eu-ai-act-gap-auditor).")


def add_halo_note(files):
    """Every card links Halo (9 Dec): put HALO_NOTE under the card's first # heading if the card lacks the link."""
    t = files["README.md"].decode("utf-8")
    if HALO not in t:
        t = re.sub(r"^(# [^\n]*\n)", lambda m: m.group(1) + "\n" + HALO_NOTE + "\n", t, count=1, flags=re.M)
        assert HALO in t, "card has no # heading to put the Halo note under"
    files["README.md"] = t.encode("utf-8")
    return files


def publish(files, repo_id=REPO_ID, version=VERSION, what="Dataset B"):
    """Also used by Dataset_C/HF_dataset_create.py and the Dataset_G mixes, whose test split drop_test() removes."""
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
    if repo_id != REPO_ID and "data/test.jsonl" in files:
        files = drop_test(files)
        print("data/test.jsonl not uploaded: Dataset B's test cases stay out of training repos")
    files = add_halo_note(files)
    REPO_ID, api, tag = repo_id, HfApi(token=hf_token()), f"v{version}"
    api.create_repo(REPO_ID, repo_type="dataset", private=False, exist_ok=True)
    if tag in {t.name for t in api.list_repo_refs(REPO_ID, repo_type="dataset").tags}:
        sys.exit(f"{REPO_ID} already has tag {tag}; frozen versions are never moved. Bump VERSION.")
    api.create_commit(REPO_ID, repo_type="dataset", commit_message=f"{what} {tag}",
                      operations=[CommitOperationAdd(path, b) for path, b in files.items()])
    api.create_tag(REPO_ID, repo_type="dataset", tag=tag)
    for path, b in files.items():
        got = Path(hf_hub_download(REPO_ID, path, repo_type="dataset", revision=tag, token=False, force_download=True))
        if got.read_bytes() != b:
            sys.exit(f"MISMATCH: signed-out download of {path} at {tag} differs from what was uploaded")
    print(f"published and verified: https://huggingface.co/datasets/{REPO_ID}/tree/{tag}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--push", action="store_true", help="upload to Hugging Face (default: dry run)")
    a = ap.parse_args()
    recs = load()
    parts = split(recs)
    (HERE / "data").mkdir(exist_ok=True)
    for s in SPLITS:  # step 1: write the splits (bytes, LF)
        (HERE / "data" / f"{s}.jsonl").write_bytes(jsonl(parts[s]))
    files = {f"data/{s}.jsonl": (HERE / "data" / f"{s}.jsonl").read_bytes() for s in SPLITS}  # step 2 uploads these
    readme = card(recs, parts, files)
    files["README.md"] = readme.encode("utf-8")
    if a.push:
        publish(files)
    else:
        print(readme + "\ndry run: nothing uploaded. Use --push to publish.")
    print(f"repo {REPO_ID}  tag v{VERSION}  public")
    for path, b in files.items():
        print(f"  {path}  {len(b):,} bytes  sha256 {hashlib.sha256(b).hexdigest()}")


if __name__ == "__main__":
    main()

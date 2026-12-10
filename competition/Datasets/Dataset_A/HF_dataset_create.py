"""Publish Dataset_A.json as a public Hugging Face dataset (White Circle Halo Competition).

Dry run by default: checks the file and prints the card and what would be uploaded.
--push uploads the committed bytes (git show HEAD, LF endings), tags v<version> and checks the hash signed out.
HF_TOKEN is read from the repo-root .env, else from `hf auth login`. A tag that already exists is never moved: bump the version instead.
"""
import argparse, hashlib, json, re, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = "Dataset_A.json"
REPO_ID = "charlie-halo/eu-ai-act-rulebook"
ENV = HERE.parents[2] / ".env"

YAML = """---
pretty_name: EU AI Act Rulebook (Dataset A)
language:
- en
license: other
license_name: eu-legislation-reuse
tags:
- eu-ai-act
- legal
- compliance
- white-circle-halo-competition
size_categories:
- n<1K
configs:
- config_name: requirements
  data_files: Dataset_A.json
  field: requirements
  default: true
- config_name: classification
  data_files: Dataset_A.json
  field: classification
---
"""

CARD = """
# EU AI Act Rulebook (Dataset A)

This dataset was made for the **White Circle Halo Competition** (track `ft-gpt-oss`). It is the rulebook behind our
model, which post-trains gpt-oss-20b to read a description of an AI system and write a fixed-schema EU AI Act gap
report (`met` / `gap` / `insufficient_information` / `not_applicable`, with exact quotes as evidence).

Each requirement has a stable ID. The training cases (Dataset B), the scoring script and the model's reports all
point at these IDs.

**Version {version} (frozen).** Use the `v{version}` tag of this repository to get exactly this file.
`Dataset_A.json` sha256: `{sha}`.

## Contents

| Part | Count |
|---|---|
| `requirements` | {n_req} ({n_assess} assessable) |
| `classification` | {n_cls} (Annex III use cases, Article 6 rules, Annex XIII criteria) |
| `reference_lists` | {n_ref} (Annexes I, II, X, XIV) |

Scope: Articles 4a, 6, 9–15, 17, 26, 27, 43, 47, 49, 53, 60, 72 and Annexes I–XIV of Regulation (EU) 2024/1689,
as amended by the Digital Omnibus on AI.

The file is one JSON object with `meta`, `dates`, `requirements`, `classification` and `reference_lists`. `meta`
documents every field, the scope, the source snapshot hash, the overrides and the open checks.

A requirement looks like this:

```json
{{
 "id": "AIA-13-3-b",
 "article": "Article 13",
 "ref": "3(b)",
 "requirement": "<the provision's text, word for word>",
 "kind": "documentation_item",
 "assessable": true,
 "applies_when": "always",
 "role": "provider",
 "parent": "AIA-13-3"
}}
```

- `id`: position in the Act (`AIA-13-3-b` = Article 13(3)(b), `AIA-AIV-2-a` = Annex IV point 2(a)).
- `kind`: obligation, documentation_item, registration_item, procedure_step, declaration_item, scope_note,
  authority_task or notified_body_task.
- `assessable`: whether a gap report should give this requirement a status.
- `applies_when`: the conditions under which it applies, in the Act's own words.
- `role`: provider, gpai_provider, deployer, authority or notified_body.

## How it was made

- The text was scraped word for word from the [AI Act Explorer](https://artificialintelligenceact.eu/ai-act-explorer/).
  Snapshot HTML sha256: `88abb80ff990d5adcda5a4bdb85d5591f62d637532cee3009ed1dbeca998e54c`.
- `role`, `kind`, `assessable` and `applies_when` are derived from the wording by general rules. No rule names a
  specific ID. Five overrides fix cases the rules get wrong, and each one gives a legal reason (`meta.overrides`).
- The build is reproducible with `dataset_builder.py --check`. The builder will be published with our competition
  code in our public Halo fork.

## Limits

- The AI Act Explorer is not the Official Journal. The entries have not yet been checked against the EUR-Lex
  consolidated text (see `meta.open_checks`).
- The labels are a working aid for training and evaluation, not legal advice.

## License and source

The provision text is from Regulation (EU) 2024/1689 and the Digital Omnibus on AI. EU legislative texts may be
reused under Commission Decision 2011/833/EU. The labels and structure are ours.
"""


def git(*args):
    return subprocess.run(["git", "-C", str(HERE), *args], capture_output=True, check=True).stdout


def committed_bytes(push):
    """The committed file (LF), so the hash matches what git holds. Dry run falls back to the working copy."""
    dirty = git("status", "--porcelain", "--", DATA).strip()
    if not dirty:
        return git("show", f"HEAD:./{DATA}")
    if push:
        sys.exit(f"{DATA} is not committed or has local changes; commit it first, then push.")
    print(f"WARNING: {DATA} is not committed or has local changes; dry run uses the working copy.")
    return (HERE / DATA).read_bytes().replace(b"\r\n", b"\n")


def hf_token():
    env = dict(re.findall(r"^([A-Z_]+)=(.*)$", ENV.read_text(encoding="utf-8"), re.M)) if ENV.exists() else {}
    token = env.get("HF_TOKEN", "").strip().strip("\"'")
    if not token:  # fall back to `hf auth login`
        from huggingface_hub import get_token
        token = get_token() or sys.exit(f"HF_TOKEN missing in {ENV} and no `hf auth login` token")
    return token


def card(data):
    d = json.loads(data)
    reqs = d["requirements"]
    return YAML + CARD.format(version=d["meta"]["version"], sha=hashlib.sha256(data).hexdigest(), n_req=len(reqs),
                              n_assess=sum(r["assessable"] for r in reqs), n_cls=len(d["classification"]),
                              n_ref=len(d["reference_lists"]))


def publish(files, version, sha):
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
    api, tag = HfApi(token=hf_token()), f"v{version}"
    api.create_repo(REPO_ID, repo_type="dataset", private=False, exist_ok=True)
    if tag in {t.name for t in api.list_repo_refs(REPO_ID, repo_type="dataset").tags}:
        sys.exit(f"{REPO_ID} already has tag {tag}; frozen versions are never moved. Bump the version.")
    api.create_commit(REPO_ID, repo_type="dataset", commit_message=f"Dataset A {tag}",
                      operations=[CommitOperationAdd(path, b) for path, b in files.items()])
    api.create_tag(REPO_ID, repo_type="dataset", tag=tag)
    got = Path(hf_hub_download(REPO_ID, DATA, repo_type="dataset", revision=tag, token=False, force_download=True))
    if hashlib.sha256(got.read_bytes()).hexdigest() != sha:
        sys.exit(f"MISMATCH: signed-out download of {tag} does not match {sha}")
    print(f"published and verified: https://huggingface.co/datasets/{REPO_ID}/tree/{tag}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--push", action="store_true", help="upload to Hugging Face (default: dry run)")
    a = ap.parse_args()
    data = committed_bytes(a.push)
    version, sha, readme = json.loads(data)["meta"]["version"], hashlib.sha256(data).hexdigest(), card(data)
    if a.push:
        publish({DATA: data, "README.md": readme.encode("utf-8")}, version, sha)
    else:
        print(readme + "\ndry run: nothing uploaded. Use --push to publish.")
    print(f"repo {REPO_ID}  tag v{version}  public\n  {DATA}  {len(data):,} bytes  sha256 {sha}\n  README.md (card)")


if __name__ == "__main__":
    main()

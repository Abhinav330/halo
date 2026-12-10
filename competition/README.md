# Halo competition: EU AI Act gap-assessment model

Our entry for White Circle's Halo post-training competition (track **ft-gpt-oss**, plus the Nebius and OpenRouter prizes).
We post-train **gpt-oss-20b** to read a description of an AI system and output a fixed-schema JSON gap report
against the EU AI Act (`met` / `gap` / `insufficient_information` / `not_applicable`, with exact quotes as evidence).

This folder (`competition/`) holds all of our own code and data, next to the competition's own files
(`setup.sh`, `submission.yaml`, `SUBMISSION.md`). It lives in our private copy of Halo (`Abhinav330/halo-private`,
branch `work`), because the judges rerun the submission from a checkout of our Halo fork. Read Halo's
[README](../README.md) and [AGENTS.md](../AGENTS.md) for the competition rules.

**Where we are now:** see [STATUS.md](STATUS.md). Every decision and the options we dropped are in
[DECISION_LOG.md](DECISION_LOG.md). New teammates (and their AI agents) start with [HANDOFF.md](HANDOFF.md).
Claude Code reads both through [.claude/CLAUDE.md](.claude/CLAUDE.md).

Pipeline (see the team playbook):

1. **Dataset A**: the rulebook (done; see below)
2. **Examiner**: scoring script, also the GRPO reward
3. **Dataset B**: case library with gold labels by construction; test set frozen first
4. **Baselines**: untrained models on the frozen test set
5. **Dataset C**: teacher traces from DeepSeek-V4.1-Flash (`deepseek-ai/DeepSeek-V4.1-Flash-1017`) on Nebius, filtered by the Examiner (method tested, data not built; DECISION_LOG §13)
6. **SFT** (LoRA, with Halo on HF Jobs), then 7. **GRPO** (optional), then 8. **final evaluation**

Dates: competition 1–13 Dec 2026; first complete push **11 Dec**, final push **12 Dec**. Hard cutoff: **Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC; 1:29 PM IST)**.

---

## 1. Setup (first time)

You need **git**, the **GitHub CLI** (`gh`) and **uv 0.10.5 or newer** (Halo's root `pyproject.toml` requires it,
and uv reads it even inside this folder). uv installs the right Python (3.12, pinned in `.python-version`, the
same as Halo) by itself.

### Install uv

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

macOS / Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Close and reopen the terminal, then check that it prints 0.10.5 or newer:

```bash
uv --version
```

If it still shows an old version, an older uv is earlier on your PATH (for example one installed with pip):
run `uv self update`, or remove the old one.

### Get the repo

You must have accepted the collaborator invite to `Abhinav330/halo-private` first. Teammates do **not** run
`setup.sh` (only the team lead does). Clone the `work` branch directly (a plain clone lands on `main`, which has no
`competition/` folder) and add Halo as a remote:

```bash
gh auth login
git clone -b work https://github.com/Abhinav330/halo-private
cd halo-private
git remote add halo https://github.com/whitecircle/halo.git
cd competition
uv sync
```

`uv sync` downloads Python 3.12 if you don't have it, creates `competition/.venv/` and installs the exact versions in
`uv.lock`. Run it again whenever `pyproject.toml` or `uv.lock` changes (for example after `git pull`).

All commands below are run **from `competition/`** with `uv run ...`. You don't need to activate the venv. If you
prefer to:

- Windows: `.venv\Scripts\activate`
- macOS / Linux: `source .venv/bin/activate`

This environment is only for our own scripts. Training runs on Halo's own environment and image on HF Jobs
(Halo needs Linux and CUDA), not in this venv.

### Adding a dependency

```bash
uv add <package>          # e.g. uv add openai
```

This updates `pyproject.toml` and `uv.lock`; commit both. Don't use `pip install` inside the venv: the lock file
won't know about it, and the other person's setup will break.

### Secrets

API keys (Nebius, OpenRouter, Modal, White Circle, Hugging Face, ...) go in `.env` at the repo root (`cp ../.env.example ../.env`, then add `NEBIUS_API_KEY=`). `.env` is in
`.gitignore`; **never commit keys**. Share them with each other directly, not through the repo.

---

## 2. Reproduce Dataset A (the rulebook)

Dataset A is built by `Datasets/Dataset_A/dataset_builder.py` from a saved copy of the
[AI Act Explorer](https://artificialintelligenceact.eu/ai-act-explorer/) page. It uses only the Python standard library.
The frozen version is **v2.0.0**, also published on Hugging Face (tag `v2.0.0`):
<https://huggingface.co/datasets/charlie-halo/eu-ai-act-rulebook>.

**Check that the committed dataset reproduces exactly** (works offline, uses the saved snapshot):

```bash
uv run python Datasets/Dataset_A/dataset_builder.py --check
```

Expected output: `CHECK OK: Dataset_A.json reproduces exactly (...)`.

**Rebuild** after changing the builder (scope, wording rules or overrides):

```bash
uv run python Datasets/Dataset_A/dataset_builder.py
```

**List every in-scope provision ID** (handy when writing overrides or specs):

```bash
uv run python Datasets/Dataset_A/dataset_builder.py --list-ids
```

**Re-scrape the website** (only on purpose):

```bash
uv run python Datasets/Dataset_A/dataset_builder.py --fetch
```

This replaces `source/explorer_snapshot.html.gz`. The page changes over time, so a new snapshot can change the text and
labels. Run `--check` before and after, look at the `git diff` of `Dataset_A.json`, and commit the new snapshot
together with the new JSON.

### How the labels are made

- **Text and IDs** are scraped word for word. IDs come from the position in the Act (`AIA-13-3-b` = Article 13(3)(b),
  `AIA-AIV-2-a` = Annex IV point 2(a)).
- **role, kind, assessable, applies_when** are worked out from the wording by general rules (section `LABELLING` in
  the builder). No rule names a specific ID.
- The few cases the rules get wrong are in `OVERRIDES`. Each one has a legal reason and is copied into
  `meta.overrides` in the JSON. The build stops if an override has no reason or changes nothing.
- `meta` in `Dataset_A.json` documents every field, the scope, the source snapshot hash and the open checks.

### Rules for the rulebook

- **IDs are frozen** (v2.0.0). Changing an ID means relabelling every Dataset B case. Agree on any change together
  and bump `DATASET_VERSION` in the builder.
- Always commit the builder, `Dataset_A.json` and the snapshot together, and make sure `--check` passes.

---

## 3. Layout

```
halo-private/                    # Halo itself (don't edit unless the change is part of our submission)
  AGENTS.md, README.md           # competition rules (read first)
  competition/                   # <- everything of ours, plus the competition's files
    setup.sh                     # official setup script (don't edit)
    submission.yaml              # submission manifest: only the template's keys, filled before the cutoff
    SUBMISSION.md                # one-page description of the submission
    README.md                    # this file
    STATUS.md                    # where the project stands (read after every pull)
    DECISION_LOG.md              # every decision and dropped option
    HANDOFF.md                   # one-read guide for a new teammate or AI agent
    .claude/CLAUDE.md            # what Claude Code reads at the start of a session
    Datasets/
      Dataset_A/
        dataset_builder.py       # scrape + label -> Dataset_A.json
        Dataset_A.json           # the rulebook (generated; commit it)
        source/                  # saved Explorer snapshot + its hash
        HF_dataset_create.py     # publish to Hugging Face (dry run by default)
      Dataset_B/
        make_cases.py            # plan, write (Nebius/OpenRouter) and check the cases
        dataset_b.jsonl          # frozen 1,016 cases, unsplit; NOT in git (11.9 MB)
        data/                    # train/eval/test.jsonl, written by HF_dataset_create.py; same bytes as HF v1.0.0
        topics_human_reviewed.json  # topic per requirement for the writer
        HF_dataset_create.py     # write the split to data/, then --push publishes it to HF
      Dataset_C/                 # preparing the teacher examples (train cases only); not built yet
        prompt_test.py           # the teacher prompts, and their test on 5 cases
        pick.py                  # rules for keeping an example; `detailed` against `clear` on 2 x 20 cases
        tune.py, correct.py      # finished experiments: API settings, repairing lines with the gold
        *.jsonl                  # the saved replies
      gap_report.schema.json     # the model's output format
    Examiner/                    # the evaluation (step 2), see Examiner/README.md
      run_eval.py                # the one command: generate, then score
      examiner.py                # section 1, code checks (also the GRPO reward)
      judge.py                   # section 2, LLM judge, pass/fail
      dedup.py, audit.py         # train/test overlap check; human label-noise ceiling
    Benchmarking/                # one folder per model run: outputs, reasoning traces, scores (steps 4, 8)
      experiments.py             # writes EXPERIMENTS.md from the saved replies
      EXPERIMENTS.md             # every run: settings, prompt text, scores, tokens, cost (generated)
    train/                       # Halo configs and scripts for SFT / GRPO (steps 6, 7)
    pyproject.toml, uv.lock      # dependencies of our scripts (managed by uv)
    .python-version              # Python 3.12, same as Halo
```

## 4. Working together

- Work on the branch **`work`** (or a branch made from it) and **push often**: `git push origin work`. The competition's
  GitHub App copies our pushed branches about every 30 minutes and records when it first saw our work.
- `git pull` then `uv sync` before you start work.
- Only the two of us commit. The team limit counts everyone who has ever committed.
- **Final submission:** push the final code to the public fork with `git push public submission` before
  **Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC; 1:29 PM IST)**, with `competition/submission.yaml` filled in and `competition/SUBMISSION.md` written. The
  last commit there at the cutoff is the one that's judged. (The `public` remote is set up by Halo's
  `competition/setup.sh`; in a plain clone add it with
  `git remote add public https://github.com/Abhinav330/halo.git`.)
- Every result goes in `Benchmarking/` with the run name, date, model/checkpoint, rulebook version, dataset split and
  Examiner version. A number without these doesn't count.
- Keep files small: the App skips any file over 10 MB, and our changed files must stay under 100 MB in total,
  history included. Large datasets, checkpoints and model weights go on Hugging Face and are linked, not committed.
- Never commit secrets or `.env` (see `.gitignore`); check `git diff --cached` before each commit.

# Our competition project (read at the start of every session)

This folder is our Halo Competition entry. Halo's own rules come first: read [AGENTS.md](../../AGENTS.md) and the
root [CLAUDE.md](../../CLAUDE.md). Then read where the project stands:

@../STATUS.md

New to the project? Read [HANDOFF.md](../HANDOFF.md) once: the mission, the data, how scoring works, and
what we decided on 3 Dec 2026.

**Working on Dataset C or training?** Read HANDOFF section 5a and DECISION_LOG §13 first: what we tried, what failed, the open
questions for the lead, and the proposed direction. Don't repeat the dropped experiments.

For the reason behind any choice, search [DECISION_LOG.md](../DECISION_LOG.md) (it is long; grep it, don't read it
whole). Setup and commands are in [README.md](../README.md).

## Rules for Claude in this project

- All our code and data live in `competition/`. Run our scripts from there with `uv run python ...`.
- Keys are only in the repo-root `.env`. Never print, log or commit their values.
- Ask before any paid run (Nebius, Modal, OpenRouter). Give the user the command instead of running it; free
  local checks are fine.
- Commit or push only when the user says so, and push only to `origin`. Never push to the public fork or upload to
  Hugging Face without the user's word in the same conversation.
- Never add fields to `submission.yaml`.
- Dataset A IDs and Dataset B are frozen. Don't regenerate or relabel them without the user's decision.
- The topics in `topics_human_reviewed.json` were written by Claude and reviewed by a human. Never call them
  human-written.
- Try prompts and settings on `train` cases only, choose on `eval`, and use `test` for reporting. The test runs of `detailed`,
  Inkling and GLM must not be used to change a prompt or pick a teacher.
- A prompt written after reading mistakes must be tested on other cases, with the pass rules written down before the run.
- `Benchmarking/EXPERIMENTS.md` is generated. Don't edit it; run `uv run python Benchmarking/experiments.py` after each run.
- Any edit to `Examiner/judge.py` or `Examiner/examiner.py` changes its version hash, and the old results no longer match it.
- Never train with `gpt-oss-multiturn.jinja` (Halo's gpt-oss SFT recipes use it): it deletes the reasoning from our examples without
  an error. Use `gpt-oss-harmony.jinja` and the settings in DECISION_LOG §14, and check a rendered row before a paid run.
- Log every step, decision and dropped option in `DECISION_LOG.md`, and keep `STATUS.md` current.

# Publishing agent trajectories: terms and checklist

For anyone on the team, and their AI agent, who adds Claude Code (or other agent) session logs to the public
trajectory dataset `charlie-halo/halo-charlie-trajectories`. The team lead's sessions are already there (scrubbed
9 Dec). Do these steps for your own sessions, in order. Not legal advice: a summary of the terms as read on 9 Dec 2026.

## 1. Which Anthropic terms apply to you

- Claude Code signed in with a Claude.ai account (Free, Pro, Max): the
  [Consumer Terms](https://www.anthropic.com/legal/consumer-terms).
- Claude Code with an API key, the Console, Team or Enterprise: the
  [Commercial Terms](https://www.anthropic.com/legal/commercial-terms).
- Both: the [Usage Policy](https://www.anthropic.com/legal/aup).

## 2. What they say about publishing a transcript

- **Outputs are yours, so you may publish them.** Consumer Terms §4: "we assign to you all of our right, title, and
  interest (if any) in Outputs", subject to following the terms. Commercial Terms §B: the customer "owns its Outputs".
  Nothing in either forbids sharing your own transcripts.
- **Inputs are your responsibility.** Consumer Terms §4: you warrant you have the rights to what you submit. A transcript
  also holds tool results: file contents, web pages, docs, other people's messages (Discord, email, GitHub). Publish
  only what you may share; drop or trim a session where a third party's private text is the main content.
- **No training competing models.** Consumer Terms §3 item 2: you may not use the Services "to develop any products or
  services that compete with our Services, including to develop or train any artificial intelligence or machine
  learning algorithms or models". Commercial Terms §D.4 adds you must not "support any third party's attempt" at it.
  So: never use the transcripts as training data yourself, and the dataset card asks others not to either (step 4).
- **Your account is yours alone.** Consumer Terms §2: don't share login details or API keys; the scrubber removes keys.

## 3. Scrub, then scan

From the repo root, with your own `.env` files (each value of 8+ characters is removed wherever it appears):

```bash
python3 competition/trajectories/scrub_trajectories.py --out scrubbed --env .env <session.jsonl> <session folder> ...
gitleaks dir scrubbed
```

Claude Code keeps sessions in `~/.claude/projects/<project folder>/<session id>.jsonl`, with subagents in the
`<session id>/subagents/` folder next to it: pass both. Include only sessions about this competition. The scrubber
replaces secrets and token patterns with `[REDACTED]`, personal emails with `[EMAIL]`, screenshots with
`[image removed]`, your OS user name in paths and `ls` listings with `<user>` (`--user` if it differs from the
machine you run it on), your machine name with `<host>`, Nebius tenant IDs with `[account id]` and private claude.ai
links with `[private link]`; add `--mask <word>` for anything else personal, such as other people's names or handles.
It rewrites nothing else. Every gitleaks hit must be a Claude API beta-flag name such as
`interleaved-thinking-2025-05-14`; anything else, add its value with `--env` or fix it by hand and scan again.
Then skim the result for names, phone numbers, addresses or billing details the patterns cannot know.

## 4. Upload

Ask the team lead (or the user you work for) before uploading: the dataset is public. Put your sessions in their own
folder (for example `krishnam/`), say in the dataset README whose sessions they are and what was removed, and keep the
dataset README saying that the logs contain Claude outputs and must not be used to train models that compete with
Anthropic (add that note if it is missing).
Log what you published in `competition/DECISION_LOG.md`.

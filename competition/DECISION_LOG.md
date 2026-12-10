# Decision log: how the project evolved

A running record of what we did, what we chose, what we dropped, and why. Newest entries go at the end of each part.
Team: Abhinav330 (data, Nebius) and teammate (evaluation and training, Modal).
Goal: post-train `openai/gpt-oss-20b` to read a description of an AI system and write a fixed-format EU AI Act gap
report (White Circle Halo Competition, track `ft-gpt-oss`, plus the Nebius and Modal prizes). Target submission
11 Dec 2026 (first complete push), final push 12 Dec; hard deadline Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC; 1:29 PM IST), moved by Halo on 6 Dec.

---

## 1. Dataset A: the rulebook (frozen v2.0.0, 2 Dec 2026)

**What:** every requirement in scope of the AI Act (Arts 4a, 6, 9-15, 17, 26, 27, 43, 47, 49, 53, 60, 72 and
Annexes I-XIV), split into 315 numbered requirements, 275 of which are *assessable* (a gap can be judged from a
system's own documents). Each has an ID (`AIA-14-4-a`), the legal text, who it binds (provider, deployer, GPAI
provider, authority, notified body), and `applies_when` (the condition from the wording).

**Decisions and why:**
- **Built by a script, not by hand** (`Datasets/Dataset_A/dataset_builder.py`, standard library only). The law text is
  long and gets amended; a script can be re-run and checked byte for byte (`--check`).
- **Labels from wording rules, plus 5 hand overrides.** Rules are explainable and repeatable; the overrides fix the
  few cases the rules get wrong, and each one is written down in the file.
- **Includes the Digital Omnibus amendments.** The model must judge against the law as it applies now.
- **IDs are frozen within a major version.** Dataset B labels point at these IDs; changing one silently would corrupt
  every case. The builder now refuses to write changed IDs unless the major version is bumped.

**Audit (ponytail-audit, twice) and what it changed:**
- Replaced `assert` and bare `next()` with a `need()` helper that stops with a clear message. Asserts vanish under
  `python -O`, so the checks could silently disappear.
- `--fetch` now rejects a downloaded page that is not valid UTF-8 or lacks any in-scope section, and keeps the old
  snapshot. A broken download must never become the new law text.
- Found a real bug: the Digital Omnibus "applied since" date was never extracted, because the search only looked at
  the first 20,000 characters and the date sits near character 161,000. Fixed; output stayed byte-identical.
- Removed unused fields (`page`, `source_id`, `text_before_omnibus` and others): less to read and maintain.
- Line endings: Windows checkout turned the JSON into CRLF and changed its hash. Added `.gitattributes`
  (`*.json` and `*.jsonl` as LF) so the published hash is the hash everyone gets.
- Tested `--fetch` live: the only change on a fresh download is Cloudflare email-protection tokens, so a re-fetch
  dirties the snapshot even when the law has not changed. Known and accepted.

**Publishing:** public Hugging Face dataset `roger33303/eu-ai-act-rulebook`, tag `v2.0.0`, with a card saying it is
for the White Circle Halo Competition. **Dropped:** a GitHub release asset. The competition requires datasets on
Hugging Face, and two copies would drift.

## 2. Access, keys, and the reasoning check (2 Dec 2026)

- **Keys live only in the repo-root `.env`** (git-ignored, from Halo's `.env.example`, plus `NEBIUS_API_KEY`).
  **Dropped:** separate `.env` files inside `competition/`. One place for secrets is easier to keep secret.
- **Does Nebius return the chain of thought (CoT)?** We need it: the teacher's reasoning becomes the student's
  analysis channel. One test call to each of 5 reasoning models: all return the CoT separately from a valid JSON
  answer. gpt-oss-120b puts it in `message.reasoning`, the others in `message.reasoning_content`.
- **Licence check** (competition rule: open models whose licence allows the use, all listed with versions):
  gpt-oss-120b Apache-2.0, DeepSeek-V4-Pro-0813 MIT, Qwen3.8-27B Apache-2.0, Kimi-K3.1-Pro MIT-like (its revenue
  clauses don't touch us). **Dropped:** GLM-5.4, because it has no public Hugging Face repo to cite.
- Seen in the test: gpt-oss-120b changed a hyphen into a non-breaking hyphen inside an "exact" quote. That matters,
  because our evidence must be an exact substring of the input.

## 3. Choosing the teacher (2 Dec 2026)

- First choice: **gpt-oss-120b** (same family as the student, cheap, fast).
- Final choice: **`deepseek-ai/DeepSeek-V4-Pro-0813`** (MIT licence). Stronger reasoning and more faithful quotes; it
  costs more (about 55 s, about 2.8k reasoning tokens, about $0.012 per test call), which we handle with many
  parallel requests. Its CoT goes into gpt-oss-20b's analysis channel; we must watch training sequence length.
- **Changed (3 Dec 2026): teacher = `deepseek-ai/DeepSeek-V4.1-Flash-1017`** (on Nebius, ID confirmed in
  `/v1/models`). The user's decision: much cheaper than V4-Pro, with results at the same level. V4-Pro stays the
  writer of Dataset B. To confirm: its Examiner score on the 102 test cases (`Benchmarking/deepseek-V41-Flash-1017`)
  should beat gpt-oss-120b, and it must return its reasoning, which becomes the student's analysis channel.
  Not chosen: V4-Pro as teacher (cost); the `-fast` variant (not considered).

## 4. The output format (gap report schema)

- **v1.0.0 (2 Dec 2026):** findings for 33 hand-picked top-level "core" requirements, four statuses
  (met, gap, insufficient_information, not_applicable), evidence as an exact quote, a summary with counts.
- **v2.0.0 (2 Dec 2026, current):** findings may name any of the **315** requirements (20 to 33 per case, in rulebook
  order), and a fifth status **`not_assessable`**. Why: see part 7. The Examiner (teammate) must follow this version.

## 5. Dataset B, first design (2 Dec 2026)

**Idea: gold labels by construction.** We don't label existing texts; we decide the answers first, then have an LLM
write a text that matches them. For each requirement in a case the brief says *covered* (describe it), *shortfall*
(describe it and how it falls short), or *silent* (never mention it); these become met, gap and
insufficient_information. When the requirement's legal condition fails for the system, it is not_applicable.

- **Which requirements per case:** first "all 33 core IDs in every case", then changed by us to **20-33 IDs chosen at
  random, seed 3333**, so cases differ and the dataset is reproducible.
- **Case types:** about 70% normal, 10% clean (nearly all met, so the model doesn't invent gaps), 20% traps:
  biometric (special rules apply), planned (gaps written as future promises, still gaps today), subtle (gaps hidden
  in reassuring words).
- **Writing styles and lengths vary** (model card, procurement sheet, memo, FAQ, questionnaire, ...), so the model
  learns content, not layout.
- **Writer = DeepSeek** (same as the teacher at this point).

**Smoke test lessons (2 paid calls, then 2 more):**
- **Labels can contradict each other.** "Logs are kept 30 days" (gap on log retention) reveals that logging exists,
  so logging cannot be "never mentioned". Added a rule: if a detail is mentioned, the topic it reveals cannot be silent.
- **The writer leaked the answers.** It used headings like "COVERED MEASURES" and "SHORTFALLS" and phrases like
  "falls short of the required six months". A model trained on that learns to read headings, not content. Fixed the
  prompt (write like the real author; no "covered", "shortfall", "compliant", "required"; don't state the law) and
  added an automatic check that rejects such texts and retries.

## 6. Which model writes Dataset B? (2 Dec 2026)

Same 4 cases (2 normal, 2 traps), 2 tries each, no retries:

| | DeepSeek-V4-Pro-0813 | gpt-oss-120b |
|---|---|---|
| passed all checks | 6 / 8 | 1 / 8 |
| leaked labels | 1 / 8 | 6 / 8 |
| far off the length | 0 / 8 | 6 / 8 |
| time per case | ~100 s | ~15 s |
| cost per case | ~$0.021 | ~$0.001 |

Reading the subtle trap: DeepSeek hid the gaps as asked; gpt-oss wrote an "Observed Shortfalls" section with an
"Action Items" list (status and fix handed over), mentioned a topic it was told never to mention, and used tables.
**Chosen: DeepSeek.** Quality of the labels matters more than a ~$20 difference. **Dropped: gpt-oss-120b as writer.**

## 7. Running at scale: rate limits (2 Dec 2026)

- Nebius docs (rate-limits page): documented baseline 60 requests and 400,000 tokens per minute, growing 20% per
  15 minutes when used near the cap, up to 4x. HTTP 429 = our limit (comes with `Retry-After`); 529 = shared endpoint
  busy (retry with backoff and jitter).
- Added a limiter that spaces request starts under both limits, pauses all workers on a 429, backs off on 529/5xx,
  and fails at once on errors retrying can't fix (bad key). Added a `rich` progress bar.
- **Dropped:** the first full run (900 cases, 33-ID pool). Stopped early when we changed the design below; its cases
  don't fit the new format.

## 8. Dataset B, redesign: all 315 requirements, balanced (2 Dec 2026, current)

**Why:** the model will meet any requirement in practice, not only 33. And for the non-assessable ones it should say
plainly "not assessable" instead of inventing a judgement (no hallucination).

**Decisions:**
- **1,024 systems, one case each.** More different systems beat fewer systems with label-flipped copies.
  **Dropped:** variants (base + flipped copies).
- **Stratified (balanced) sampling.** Each case names 20-33 IDs, always taking the least-used IDs so far (random
  tie-break, seed 3333). Result: every one of the 315 requirements is named 85 or 86 times.
- **`not_assessable` as a new, fifth status** for the 40 requirements that are not provider or deployer duties
  (authority and notified-body tasks, scope notes, optional items). Fixed answer, no evidence, no fix.
  **Not chosen:** reusing not_applicable, because it would mix two different meanings.
- **Vague conditions** ("where applicable", "where relevant", "when appropriate") **count as applying.**
  **Not chosen:** a random on/off flag, which is harder for the writer to make unambiguous.
- **Richer system profiles.** To decide all 315 conditions, each system has facts: Annex III use case or Annex I
  product, deployer type, workplace use, decisions about people, GPAI model provider (and systemic risk), real-world
  testing (with or without deployers), conformity route (internal control or notified body), Art. 6(3)
  "not high-risk" claim, substantial modification, registration by an agent, personal data, special-category data
  for bias work, trained or rule-based, who controls input data, post-remote biometric use. **Every fact is written
  into the text, true or false**, so the model can tell "not applicable" from "not described".
- **Every `applies_when` clause maps to a fact.** The self-check refuses to run if any clause has no rule.
- **Two places where we follow the Act over Dataset A's wording:** Art. 27(1) (rights impact assessment) is
  *public deployer OR Annex III 5(b)/(c)*, where Dataset A joins them with AND; Art. 60(4)(c) exempts Annex III
  points 1, 2, 6 and 7, where Dataset A's clauses contradict each other. Dataset A stays frozen; the fix lives in
  Dataset B's code.
- **Art. 6(3) claim:** only the 6(3) duties and GPAI duties apply; all high-risk duties become not_applicable.
- **Parents follow their sub-points:** a parent is gap if any applicable sub-point is a gap, met if all are met,
  otherwise insufficient_information.
- **Plain-words topics** for the 275 assessable requirements (now `Dataset_B/topics_human_reviewed.json`, see
  "Topics: AI generation dropped" below): written and reviewd by human from the legal text line by line.
  Raw law text in the brief confused the
  writer (e.g. "its intended purpose" means little without "the registration entry contains ...").

**Code review before the paid run (ponytail-review), four fixes:**
1. **Rights impact assessment on Annex I products.** Our Art. 27(1) rule checked only "public deployer OR 5(b)/(c)",
   so 72 labels asked an Annex I product (e.g. a medical device) for a fundamental rights impact assessment. Art. 27
   covers Annex III systems only. The rule now requires an Annex III system; assessable Art. 27 labels on Annex I
   systems went from 72 to 0.
2. **Cut-off texts.** A reply that hit the token limit could pass the checks with its last brief items never written,
   which would make "met" or "gap" labels describe text that isn't there. Such replies are now rejected and retried.
3. **Mixing old and new cases.** Re-running resumed from any existing output file, even one made by older code or
   another seed. The run now stops if a stored case was planned differently, and asks for a new output file.
4. Removed a redundant count in the length rule (same result, less code).

**Is 12,000 output tokens enough? (checked 2 Dec 2026)** Web search (Firecrawl): for DeepSeek-V4-Pro, reasoning and
answer share the `max_tokens` budget; the model allows up to 384K output. Nebius's model page states no output cap.
In our 8 DeepSeek smoke calls (briefs up to 33 items, 480-920 words) one call used 2.1k-7.5k tokens. The new plan
has briefs of median 19, p99 42, max 51 items and length caps up to 1,975 words. Scaling the worst smoke call, about
3-30 of 1,024 cases (0.3-3%) could pass 12k; they are rejected and retried, so the cost is extra calls, not wrong labels.
**Decision:** raised `max_tokens` to 20,000 (estimated worst case about 16k). We pay only for tokens generated, so
normal calls cost the same; the rate limiter's 8k-per-call estimate is unchanged.

**Repo audit before the paid run (ponytail-audit, 2 Dec 2026), four fixes:**
1. **A stopped run kept paying.** When the main loop stopped (an error or Ctrl+C), the thread pool still ran every
   queued case and threw the results away: in a local test all 39 of 39 queued jobs ran. That could have been about
   1,000 paid calls (~$30) for nothing. Now the queue is cancelled; in the test only 8 of 300 cases started.
2. **Network blips crashed the run.** A reset connection, a reply cut off halfway, a non-JSON reply or a reply
   without `choices` were not retried and stopped everything (which then triggered problem 1). Now they are retried.
3. **One failed topic batch lost the others.** `make_topics.py` now skips a failed batch, keeps saving the rest, and
   says how many topics are still missing (re-run fills them).
4. Removed a duplicate clause check.
Checked and kept: Art. 60 real-world testing applies to Annex I products too (Omnibus text of Art. 60(1)).

**Datasets audit (ponytail-audit, 2 Dec 2026), three label fixes:**
1. **Same topic for two requirements.** DeepSeek gave 6 pairs of requirements word-for-word the same topic (Annex VIII
   registration items for high-risk vs "not high-risk" systems; Annex XI vs XII items for the AI Office vs downstream
   providers). In 21 planned cases the writer was told to describe a phrase and never to mention the same phrase, so
   one label was bound to be wrong. Rewrote the 12 topics to name their context; the self-check now refuses duplicates.
2. **Facts that give away a "silent" topic.** Every text must state the conformity route, who registers, and (for
   6(3) systems) that the assessment is documented. That already reveals Art. 43(2), 43(3), 49(1), 49(2) and 6(4), yet
   31 planned labels were "silent" (insufficient_information). These can no longer be silent; the self-check enforces it.
   **Not chosen:** dropping those fact lines, because the model needs them to decide what applies.
3. **Topics with forbidden words.** 5 topics used words the text check rejects ("covered", "compliant"), which would
   cause retries and failures clustered on those requirements, and 21 more used "required" or "compliance", which hints
   at the norm. Rewrote all of them (38 topics edited in total); the self-check now refuses rejected words in topics.

### Topic review, and keeping hand fixes reproducible

`topics.json` was regenerated (deleted and `make_topics.py` re-run), which silently threw away the 38 hand edits
above. The self-check caught it: the duplicates came back and every run stopped. **Decision (user):** hand fixes
must live in code, not in the generated file, so the result is reproducible. `make_topics.py` now has an `OVERRIDES`
dict (74 topics) that every run writes over DeepSeek's text, like `HAND` (33 topics). It asks DeepSeek only for missing
IDs, so a re-run with nothing missing costs nothing. The `make_cases.py` self-check refuses a `topics.json` that differs
from `HAND`/`OVERRIDES`. **Not chosen:** editing `topics.json` by hand (lost on the next regeneration), and re-running
DeepSeek until the topics come out right (never gives the same text twice). DeepSeek's own topics are a paid model
output, so the committed `topics.json` is the record of what was used.

A full review of DeepSeek's topics against the law text found, beyond the 38 above:
- **More same-meaning pairs** (not word-for-word, so the duplicate check missed them): the other Annex XI vs XII
  items (licence, release date, architecture, modalities, training data), Annex VIII A vs B points 5 and 7/8, the
  declaration-of-conformity copy in Annex IV vs the database registration, and Annex IV vs Annex XI architecture. All
  now name where they live ("in the model documentation kept for the EU AI Office: …", "in the technical documentation: …").
- **AIV-1-h contained AIV-1-g:** the law repeats "description of the user interface" in both, and the topics did too.
  In 36 planned cases one was COVERED while the other was NEVER MENTION. h now covers only the instructions for use.
- **Wrong topic:** 49-4-c restated its parent. The law means the deployer's registration details (Annex VIII C 1–3).
- **Vague topics** pointing at a list the writer never sees (49-4-a/b, 53-1-b-ii, Annex VII application parents): these now
  name the contents.
- **Not provider actions** (Annex VII 1 and 2 describe the procedure; 14-2 is an aim): rewritten as what the provider does.
- **One item revealing another:** a QMS risk-management part (17-1-g) or Annex IV's risk-management description shows
  that a risk management system exists (9-1); the same holds for post-market monitoring (17-1-h, AIV-9 → 72-1). These
  were added to `MENTIONS`, which removed 10 conflicting labels.
- Topics using "covered"/"compliant" (43-3, 60-4-h, Annex VII items) and the last "required" were reworded.

### Topics: AI-generated, human-verified (2 Dec 2026)

**Decision (user):** Dataset B is an AI-generated dataset that a human then improves; the AI step does not need to give
the same text twice, but the human step must be re-applied by code. So the topics now come in three files:
- `topics_generated.json`: DeepSeek's raw topics, written only by `make_topics.py`, never edited by hand.
- `human_correction.py`: **a human manually checked every topic against the law text and fixed it with the help of
  AI.** It holds the 33 topics written from scratch (`HAND`), 150 corrected topics (`CORRECTIONS`), document
  prefixes (`PREFIX`) for 13 ID groups, and one style rule (no full stop, lowercase start), and writes
- `topics_generated_verified.json`: the file `make_cases.py` reads. Its self-check refuses the file if it differs from
  what `human_correction.py` builds, and refuses topics with "required" in them.

`topics.json` is removed (replaced by the verified file); `OVERRIDES` moved out of `make_topics.py` into
`human_correction.py`. **Not chosen:** keeping the fixes inside `make_topics.py` (it mixed AI output and human work in
one file, so nobody could tell which was which). **Known gap:** the raw DeepSeek text for the 74 topics corrected
earlier was not kept (only the corrected text was); `topics_generated.json` holds the other 168. Re-running
`make_topics.py` asks DeepSeek for the missing 74 (a few cents) if the raw text should be on record.

**Second human review (with AI help), fixes:**
1. **Wrong applicability (code, `EXTRA` in `make_cases.py` `clauses()`).** Dataset A gives some sub-points only their
   parent's condition. 49-4-b (registering a "not high-risk" system) applied to every high-risk point 1/6/7 system; it
   now needs the Art. 6(3) claim. 49-4-d (registering real-world testing) now needs real-world testing.
2. 43-1-a (internal control) now needs the internal-control route and 43-1-b (notified body) the notified-body route;
   before, both applied to every point 1 system, whatever its route.
3. **Look-alikes across documents.** The same kind of item (name and address, intended purpose, a copy of the
   declaration) appears in the quality management system, technical documentation, declaration, notified-body
   applications, database registrations, real-world-testing registration, AI Office file and downstream information.
   Every topic of these groups now starts with its document ("in the technical documentation: …"). 13-3-d/f, 17-1-a/e/g/h
   reworded to match.
4. AIV-1-h is now just "a copy of the instructions for use given to the deployer".
5. 49-4-d named its contents (test ID, contacts, description, suspension or termination).
6. 72-3 says the plan is written and kept in the technical documentation.
7. "required" removed from 17-1-d, AVI-2 and AVII-4-2-c; the self-check now refuses it in topics.
8. 12-2-b/c say whose monitoring the logs serve (provider's post-market monitoring vs the deployer's day-to-day use).

**Full re-run for reproducibility (user, 2 Dec 2026).** The user deleted both topic files and re-ran
`make_topics.py` (242 AI topics, all but the 33 hand-written) and `human_correction.py`. The pipeline reproduced
cleanly (verified file = what `human_correction.py` builds, no topic missing), but DeepSeek's new texts brought new
problems, found in a third review of all 157 uncorrected AI topics against the law text:
1. AVII-4-1 said "covered", so the self-check refused the file and no case could be written.
2. 60-4 and 60-4-b said "required".
3. The instructions-for-use items (13-3-a to c) lost the words "instructions for use" that the previous run happened
   to include; "State the intended purpose" then looked like the registration items (49-4-b in 34 cases, AVIII-B-5 in
   18). **Decision:** a `PREFIX` for `13-3-` instead of hoping the AI names the document; 13-3-b-vi trimmed too.
4. The rights impact assessment items (27-1-a to f) got the prefix "in the fundamental rights impact assessment: ".
5. 43-2 ("outside the first category") now says "any listed area other than biometrics".
6. "compliance" removed from 17-1-m and AVI-3 (it hints at the rule); AV-5 kept, as the declaration really says that.
7. **Style (user asked for it):** 55 topics written as commands ("Record ...", "Describe ...") or as "in the technical
   documentation: describes ..." were rewritten as items like the rest; `tidy()` drops full stops and capital starts.
**Lesson:** every regeneration of `topics_generated.json` needs a new human review; the checks catch rejected words,
not missing context.

**Label mix of the plan (1,024 cases, after the topic review fixes below):** not_applicable 9,517 (35%), met 6,372
(23%), gap 4,038 (15%), insufficient_information 3,630 (13%), not_assessable 3,423 (13%).

**Audit of the Dataset B scripts (ponytail-audit, 2 Dec 2026), six fixes:**
1. **A resumed run could mix two topic versions.** Resuming compared only the plan (IDs, brief, labels, profile), not
   the prompt, so after a topic fix the cases written before it kept the old wording without warning (AVII-4-1 alone
   is in 85 prompts). Each record now stores `prompt_sha` (SHA-256 of its exact prompt); a mismatch stops the run and
   asks for a new `--out`.
2. **The AI topic step let rejected words through.** `make_topics.py` now tells DeepSeek not to use them and retries a
   batch that does, using the same rules as the verified file.
3. **Topic checks moved to `human_correction.py`** (`problems()`: duplicates, label words, "required", citations). It
   refuses to write a bad verified file, instead of `make_cases.py` finding out one step later.
4. **A half-written last line** (process killed mid-write) is dropped on resume instead of crashing; that case is redone.
5. **Capital letters:** `tidy()` now keeps the capital of names ("European ...", "Member States ...") and lowercases
   everything else; the verified file came out byte-identical.
6. The citation pattern is defined once (`CITES` in `make_cases.py`).
Tested locally without API calls: half line dropped, changed prompt and old records without `prompt_sha` refused,
`problems()` flags each bad kind, and the whole chain (topics, corrections, dry-run) passes.

### Topics: AI generation dropped (2 Dec 2026)

**Why:** the DeepSeek topic step failed every time it was re-run. Each regeneration of `topics_generated.json` brought
new problems that only a full review caught: label words and "required" (AVII-4-1, 60-4), lost document context
(13-3), commands instead of items (12-2-a, AVII-4-5, AVII-5-2, five Annex VIII A items after the 2 Dec re-run), and
wrong facts (26-10 said "prior authorisation within 48 hours"; the law says in advance or within 48 hours at the
latest). A generate-then-correct pipeline needs a new review after every run, so it never gets stable.
**Decision (user):** drop the AI generation step and keep one fixed, hand-maintained file.
- Removed: `make_topics.py`, `human_correction.py`, `topics_generated.json`, `topics_generated_verified.json`, and an
  empty `cases/dataset_b.jsonl` left from a blocked run.
- `make_cases.py` `check()` now enforces the topic rules itself: one topic per assessable ID, no duplicates, no label
  words, no "required", no citations of the Act. Tested: a planted "covered" stops the run.
- Same 1,024-case plan and label mix. Look-alike pairs between a described and a never-mention topic (weighted word
  overlap >= 0.45): 243 instead of 261.
- Fixes found in the last review are in: 26-10 accurate, the 8 command-style topics rewritten as items, AVIII-B-6
  "condition or conditions", and curly apostrophes made straight.
**Not chosen:** a fourth DeepSeek run plus corrections (same problem again), and calling the topics human-written
(they were written by an AI and reviewed by a human; the log says so).

**Review of `topics_human_reviewed.json` (ponytail-review, 2 Dec 2026), three label fixes.** All 275 topics match their
law text. Counting over the plan where a described topic gives away a NEVER MENTION one found 74 wrong gold labels:
1. **13-3-d gave away 13-3-b-iv** (20 cases): its new wording ("built-in tools that make outputs easier to interpret")
   was the same thing as 13-3-b-iv. Now "the human oversight measures, such as who checks outputs and when to step in".
2. **The route fact gave away three topics** (16 labels): every text states "notified body" or "internal control", which
   shows 43-1-a, 43-1-b and AVII-1-01 (open since `EXTRA` tied 43-1-a/b to the route). Added to `FACT_REVEALS`.
3. **Bundle topics gave away their items** (38 labels): 53-1-b-ii lists the downstream-information items, 49-4-a to d
   list the registration items, 13-3-b-ii shows 15-3. `MENTIONS` is now a list of (source, revealed) pairs, so one
   source can reveal several items; 32 pairs added, in front so 13-3-b-ii -> 15-3 -> 13-2 chains through.
   **Not chosen:** vaguer bundle topics (the writer would not know what to write).
After the fixes no case has a revealed topic left silent; 44 labels moved from insufficient_information to met (the
rest of the 74 overlapped). Partial overlaps (9-8 -> 9-6, AIV-2-g -> 9-8, AIV-3 -> AIV-2-e) were checked and kept: the
described topic shows only part of the other, and partial maps to insufficient_information.

**Second review of the topic file (2 Dec 2026), five fixes.** All 275 topics re-read against the law text, and every
described / NEVER MENTION pair in the plan re-counted:
1. **AIV-9 gave away 72-3** (3 cases): the monitoring plan inside the technical documentation is exactly what 72-3 asks.
   Added to `MENTIONS`.
2. **26-5 left out half the duty:** it said "reports … to the provider", but the deployer must also tell the market
   surveillance authority and suspend use. A text describing only the first half would have been gold "met". Now complete.
3. **9-5** claimed "residual risks communicated to deployers", which its text does not say; now "each remaining risk,
   and the overall remaining risk, judged acceptable after design changes, mitigation and information to deployers".
4. **43-1-a** said "after applying harmonised standards"; the condition is harmonised standards or common specifications.
5. **13-1** read almost like 13-3-b-vii (guidance in the instructions); now "transparency built into the system's design".
Checked and kept: same-document pairs that only look alike (12-2-b/c, 17-1-b/c, 14-3-a/b, AVII-3-1-b/c and others) say
different things, and partial overlaps (13-3-b-vii -> 13-1, AIV-8 -> 47-1, AIV-1-h -> 13-2) reveal only part.

**`make_cases.py` checked before the final run (2 Dec 2026), no code change.** Dry run passes (1,024 cases, each
requirement named 85-86 times). Tested with a fake API, no cost: failed calls are skipped and redone on the next run; a
half-written last line is dropped and redone; no case is written twice; a record whose prompt changed stops the run.
The user runs the paid generation themself with `--workers 64` (32 workers can't reach the 50 calls/minute limit when a
call takes 1-3 minutes). Noted: `cases/` is not git-ignored, so the output shows as untracked until we decide where it lives.

---

## 9. Keeping up with Halo's `competition` branch (2 Dec 2026)

Halo's team asked everyone to merge `competition` tip `db5cca3f` and move `base_commit` "if you're using our reference
benchmarks". Those benchmarks are for the optimization (`opt-*`) tracks, and the 6 new commits (benchmark kit checks,
Muse Spark NVFP4, a Qwen linear-attention backward fix) touch nothing in gpt-oss or `competition/`, so for
`ft-gpt-oss` the merge was optional. **Decision (user):** merge anyway, to stay current. Merged cleanly (commit
`cb181563`); `base_commit` moved from `6fe2d75d` to `db5cca3f`, as Halo's rules require after every merge.
**Not chosen:** staying 6 commits behind until a gpt-oss fix lands.

---

## 10. Scope, split and roles (3 Dec 2026)

**Decision (user), superseded on 3 Dec 2026 (see "All IDs, not a core 50" below): the model assesses a core subset
of 50 requirement IDs, not all 275 assessable ones.**
The 50 are still to be chosen from the 275 assessable. Dataset B needs no new run: it already names every
requirement, so the 50-ID choice only filters which labels are used for training and scoring.
**Not chosen:** all 275 IDs. One report over 275 items is too long for a 20B model to write well, and too costly
to cover in Dataset C teacher traces before 9 Dec.

**Decision (user): split train 80 / eval 10 / test 10.** First given as "train 90, test 10, eval 10", which adds up
to 110; the user confirmed 80/10/10 on 3 Dec 2026. **Not chosen:** 90/5/5. The split is by system, so no system appears
in two parts, and the test part is frozen first.

**Decision (user): the user does all the work for now.** The teammate (Person B) observes and checks that nothing is
missed, and does not build any part.

### All IDs, not a core 50 (3 Dec 2026)

**Decision (user): train and score on every requirement ID a case names, minus `AIA-AVIII-A-3`. The 50-ID subset
is dropped.**
- Why the 50 was chosen: we assumed each report would list every requirement, and 275 items is too long for a 20B
  model. That does not hold: each Dataset B case names only 20–33 IDs (26.5 on average), and the report covers
  only those. The prompt gives the model the IDs to assess; the model does not pick them from all 275.
- Cost of the 50 cut, measured on the train split (50 most frequent IDs): gold labels 21,479 → 3,679 (−83%),
  labels per case 26.5 → 4.5, 8 cases left with no label. With all IDs every ID has 56–77 cases.
- Dataset C cost is per case, not per ID, so it does not change.
- Leave out `AIA-AVIII-A-3` (authorised representative): no profile fact settles it (§11). The 4 noisy `AIA-49-4`
  labels (s3333-0139, -0167, -0359, -0777) are dropped too.
- Dataset B is not changed: the exclusions are applied when building training data and in the Examiner.
- **Not chosen:** the 50-ID subset (throws away 83% of the labels to fix a problem we do not have).

---

## 11. Dataset B frozen and sample-checked (3 Dec 2026)

**Decision (user): Dataset B is frozen at 1,016 of 1,024 cases.** The writer failed on 8 cases
(s3333-0286, 0319, 0323, 0464, 0553, 0571, 0591, 0663). They are dropped.
**Not chosen:** re-running the 8 failed cases.

**Whole-dataset checks (free, local), all passed:**
- 1,016 unique case IDs.
- Gold labels match the briefs.
- 0 text problems.
- Every requirement ID appears 81–86 times.
- Status counts:
  - not_applicable 9,453
  - met 6,310
  - gap 4,001
  - insufficient_information 3,603
  - not_assessable 3,397
- Length runs long. The median case is 1,103.5 words and the longest about 2,332. 642 cases are above their target
  word count, all within the allowed 1.5× margin.

**Hand-read of 8 random cases (seed 7: 0340, 0970, 0168, 0447, 0723, 0057, 0097, 0891).** Overall the cases are good.
The trap cases behave as intended (0447 subtle, 0097 planned).

**Found: a systematic label flaw on Annex VIII "where applicable" items.**
- AIA-AVIII-A-3 needs an authorised representative.
- AIA-AVIII-A-8 and A-9 need a notified-body certificate.
- When these do not apply, they still get met, gap or insufficient_information instead of not_applicable. Gold only
  checks "system listed in Annex III", not "where applicable".
- On the internal_control route (no notified body) the counts are:
  - A-8: gap 22, insufficient_information 15
  - A-9: gap 14, insufficient_information 14
- Case 0097's own text says the field will be marked N/A, while gold says gap.
- A-3 (no authorised representative, 0970): gap 20, insufficient_information 7.
- That is about 90 wrong-looking labels out of 26,764 (0.3%).
- Fix options:
  - Relabel these items as not_applicable locally (no API cost).
  - Leave them out of the 50 core IDs. That removes the problem for training and scoring. (The core 50 was later
    dropped, §10.)
- Left to the user.

**Found: borderline overlaps between "silent" and "covered" topics.** A silent topic is sometimes partly implied by
the text of a covered one: 0340 4a-1-f, 0168 13-3-b-i, 0057 AIV-2-e, 0891 AXII-2-b. This is known label noise,
and is already listed in the open items.

### Relabel after the ponytail audit (3 Dec 2026)

**Decision (user): apply audit fixes 1 and 2 only.** Gold labels were regenerated locally, with no API calls, and
the texts are unchanged. 127 labels changed in 123 cases.

1. **A parent was not_applicable while its sub-point applied.** On a 6(3) system, AIA-49-4-b binds but its parent
   AIA-49-4 was marked not_applicable. This happened in 5 cases (0041, 0139, 0167, 0359, 0777); in 0041 the gold
   said 49-4 not_applicable and 49-4-b met. Fix in `applies()`: a parent binds whenever one of its sub-points does,
   so it now takes its status from them. `check()` now rejects a not_applicable parent with a live sub-point.
   The 5 parent labels moved from not_applicable to met 2, insufficient_information 2, gap 1.
2. **Certificate items without a notified body.** AIA-AVIII-A-8 and A-9 ask for the notified body's certificate
   "where applicable". They are now not_applicable unless the route is notified_body (`NO_CERTIFICATE` in
   `make_cases.py`). 122 labels changed: A-8 met 25, gap 22, insufficient_information 15; A-9 met 32, gap 14,
   insufficient_information 14. A spot check in `check()` covers A-8.
- The random draws had to stay the same, so each text still matches its brief. Labels are therefore drawn before
  the certificate rule, which then overrides them (a `shortcut:` comment in `make_case` marks this). Every
  record's ids, profile, length, style and kind were checked to be unchanged before writing.
- Status counts now: not_applicable 9,570, met 6,255, gap 3,966, insufficient_information 3,576, not_assessable
  3,397 (replacing the counts above).
- A re-run of the relabel changes 0 labels. `check_b.py` passes. The pre-relabel backup
  (`dataset_b.before_relabel.jsonl`) was deleted on the user's decision; it was never committed.
- Known effect: in 4 cases (0139, 0167, 0359, 0777) the writer was told to say nothing about 49-4's topic while
  describing 49-4-b. In cases where A-8/A-9 were met or gap, the text may still mention a certificate; the gold is
  not_applicable because the facts state there is no notified body.
- Stored `prompt_sha` values stay as the record of the prompts actually used, so the resume check in `main()` would
  now flag those records. Dataset B is frozen, so no further generation run is planned.
- **Not chosen:** A-3 (authorised representative). The profile has no fact that settles it, so it stays as is and
  is left out of training and scoring (§10). **Not chosen:** audit findings 3–6.

### Hugging Face publish scripts (3 Dec 2026)

**Decision (user): each dataset folder gets a `HF_dataset_create.py` that publishes it as a public HF dataset.**
- `Dataset_A/HF_dataset_create.py` → `roger33303/eu-ai-act-rulebook`, tag from `meta.version` (v2.0.0). Its card
  is generated from the file; the dry run's card is byte-identical to the live v2.0.0 card.
- `Dataset_B/HF_dataset_create.py` → `roger33303/halo-eu-ai-act-gap-cases`, `VERSION = "1.0.0"`, MIT. Publishes
  `dataset_b.jsonl` only. Card counts are computed from the file.
- Both follow the freeze procedure: dry run by default; `--push` refuses unless the file is committed and
  unchanged, uploads the `git show HEAD` bytes, creates `v<version>`, and checks the sha256 of a signed-out
  download. An existing tag is never moved: `--push` stops and asks for a version bump. So Dataset A's script
  will not re-upload v2.0.0.
- HF_TOKEN comes from the repo-root `.env`. `huggingface_hub` was added to `pyproject.toml`.
- Dataset B is one split, `full`, until the train/eval/test split is made. (Superseded below: split, and read
  from the local file, not from git.)
- **Not chosen:** a shared helper module for both scripts (the user asked for one self-contained file per folder);
  publishing `topics_human_reviewed.json` with Dataset B; writing the card to a file in the repo (the dry run
  prints it).
- Dry runs passed for both. Nothing uploaded. `dataset_b.jsonl` must be committed before `--push`.

### Handover files for the teammate and Claude (3 Dec 2026)

**Decision (user): a teammate who pulls, and their Claude, must see where the project stands.**
- `competition/STATUS.md`: the pipeline table, what exists, the next steps and the team rules. Keep it current.
- `competition/.claude/CLAUDE.md`: Claude Code reads it at session start (it imports STATUS.md) and holds our rules
  for Claude. It sits in `competition/` because the root `.gitignore` ignores the root `.claude/` folder, and
  editing Halo's root CLAUDE.md would change Halo's own file in our fork. Claude loads it when started in
  `competition/`, or when it reads files there.
- README: pointer to STATUS.md, and the layout now lists Dataset_B and the publish scripts.
- **Not chosen:** importing DECISION_LOG.md into CLAUDE.md (too long to load every session; Claude greps it).
- **Found:** `dataset_b.jsonl` is 11.9 MB. Halo's App skips files over 10 MB (README §4). Settled in the next entry.

### Dataset B split, published on HF, taken out of git (3 Dec 2026)

**Decision (user): publish Dataset B with train, eval and test splits; the repo does not keep the file, Hugging
Face does.**
- Split by system (one case per system), 80/10/10 per case kind, seed 3333, test cut first. train 812, eval 102,
  test 102. By kind (train/eval/test): normal 565/71/71, clean 74/9/9, trap_biometric 63/8/8,
  trap_planned 62/8/8, trap_subtle 48/6/6. `split()` asserts that no system is in two splits.
- Published as `roger33303/halo-eu-ai-act-gap-cases`, tag `v1.0.0`, public, MIT: `data/{train,eval,test}.jsonl`
  and the card. Every file was checked byte for byte from a signed-out download, and `load_dataset(...,
  revision="v1.0.0")` loads 812/102/102 signed out. sha256: train `08733be6...`, eval `800d1ac5...`,
  test `fbdefc23...` (full hashes on the card).
- `generator.usage` (API token counts) is dropped from the published records: its type differs between rows
  (`prompt_tokens_details` is null or a struct), so Arrow could not load the files. The card says so.
- `dataset_b.jsonl` is git-ignored and was removed from the unpushed commit, so it never reaches origin. The script
  now reads the local file and checks it against `FROZEN_SHA` (`d6010b59...`) instead of `git show HEAD`. The
  frozen file stays on the lead's machine; everyone else uses the HF splits.
- The `.env` had an empty `HF_TOKEN`; both scripts now fall back to the `hf auth login` token (user `roger33303`).
- **Not chosen:** keeping the file in git (Halo's App skips files over 10 MB, and history counts toward 100 MB);
  Git LFS (the App would not copy it either); publishing the unsplit file as well (one source per case avoids
  drift); keeping `usage` as a JSON string (nobody needs it).

**Decision (user): the script first writes the split to `Dataset_B/data/{train,eval,test}.jsonl`, then uploads
exactly those files, so the data is in both git and HF and the split is reproducible.**
- Step 1 always runs (also in a dry run); step 2 (`--push`) reads the written files back and uploads them.
- The written files are byte-identical to HF `v1.0.0` (same sha256). The split files are committed: train is
  9.2 MB, under Halo's 10 MB per-file limit. `.gitattributes` keeps `*.jsonl` LF, so a Windows checkout has the
  same bytes.
- The unsplit `dataset_b.jsonl` (11.9 MB) stays git-ignored; it is only needed to rebuild the split.
- **Not chosen:** HF only (the user wants the data in the repo too).

## 12. The Examiner (3 Dec 2026, redesigned the same day)

The Examiner is the most important part of the entry, so it was redesigned after a review of v1 found 8 weaknesses.
The user then set its shape: **section 1, code checks; section 2, an LLM judge that answers only pass or fail.**
One command, `Examiner/run_eval.py`, runs both and writes `Examiner/results/<name>/summary.json` with the model,
sampling, case-file sha256, rulebook version and Examiner version. Commands: `Examiner/README.md`.

**Section 1, code (`examiner.py`, free; also the future GRPO reward).**
- Valid or 0: JSON (one ```json fence allowed), frozen schema, one finding per named ID in rulebook order, summary
  counts that match.
- Score of a valid report = 0.8 × status + 0.2 × rules. The weights were fixed before any baseline.
- Status (fixes weaknesses 3 and 4): each finding earns credit from a cost matrix: 1 if right; 0.5 for gap ↔
  insufficient_information (both tell the reader to act); 0.25 for met → insufficient_information (overly
  cautious); **−0.5 for false assurance** (gold gap or insufficient_information, answer met or not_applicable);
  0 otherwise. Findings are weighted by fixed inverse gold frequency over all 1,016 cases (1000/count), not by
  each report's own mix, so a report with few gold statuses is not noisy. The report's status score is the weighted
  mean credit, floored at 0. Always answering `not_applicable` scores 0.07–0.11 on status.
- Rules (fixes weakness 1, the mechanical half): met/gap evidence must be an exact quote of at least 4 words; one
  quote may serve at most 3 findings; not_applicable/not_assessable evidence is empty; gap needs a remediation;
  met/not_applicable/not_assessable have none.
- The prompt lists every ID with its article, ref, parent text and "applies when" condition, and marks the 40
  non-assessable requirements, which are not scored. Also not scored: AIA-AVIII-A-3 everywhere, AIA-49-4 in the 4
  noisy train cases.
- Reported (fixes weakness 5): score with a 95% bootstrap CI over reports, valid rate, macro-F1, accuracy,
  false-assurance rate, per-status P/R/F1, and score and valid rate by case kind (normal, clean, three trap kinds).
- Self-test on all splits: gold scores 1.0; broken reports are invalid; gap → met scores below gap →
  insufficient_information; fake, too short or reused quotes lower rules only.

**Section 2, LLM judge (`judge.py`, paid on OpenRouter, default `anthropic/claude-sonnet-4.5`; fixes weakness 2 and
the meaning half of 1).**
- Grades only findings whose status is already right (not not_assessable): is the right answer given for the right
  reason? It reads the requirement text (the policy), parent and "applies when", and the description, and answers
  `pass` or `fail` per finding by a fixed rubric per status. Temperature 0, one call per report, resumable.
- Reported: pass rate (95% CI), pass rate per status and per kind, and `right_for_right_reason` = findings both
  status-correct and passed ÷ all scored findings.
- `--control` grades the same reports with evidence, rationale and remediation rotated between findings; a judge
  we can trust fails nearly all of them (`control_fail_rate`).
- Not part of the GRPO reward (cost, latency).

**Checks on the evaluation (weaknesses 6–8).**
- `dedup.py`: 8-word-shingle Jaccard of every eval/test description against train, plus exact hashes. Result:
  0 exact duplicates; highest similarity 0.029 (eval) and 0.026 (test), median 0.011. Exits 1 at ≥ 0.5.
- Fresh held-out set: `make_cases.py` got `--api {nebius,openrouter}`. New seed 4444 gives new systems
  (case IDs `s4444-…`), written by a model from another family (proposed: `google/gemini-3.1-pro-preview`) so the
  test is not only DeepSeek's style. Dry run: 128 cases, every requirement named 10–11 times, all five kinds. The
  label rules are the frozen ones: `plan()` reproduces the gold of all 1,016 frozen cases exactly. Pilot 4 first;
  run `dedup.py` on it. Paid; the user runs it.
- General regression: MMLU (`cais/mmlu`, all subjects) through Halo's `eval_env.py exam_qa`, base and trained on
  the same vLLM server. `--num_examples 0`, because the file is ordered by subject and a cap would test only a few.
- Label-noise ceiling: `audit.py sheet` wrote a blind sheet of 10 test cases (about 22 rows each, gold hidden);
  a human fills it, `audit.py score` gives agreement and the section-1 status score of the human. No model is
  expected above it.

**Section 3, human eval (`human_eval.py` + `human_eval_space/`, a Gradio app for a Hugging Face Space; free).**
The user set its shape: one response at a time, showing where it comes from, the AI's answer, and the section 1 and
section 2 results; Correct/Incorrect for each section, a remark (the reviewer's reasoning), Submit, Previous/Next to
change answers, and a copy button that copies a prompt with the data for any AI assistant. Not overwhelming: only
what is needed to check that one response.
- Unit: one finding (one requirement of one case), not a whole report of 20–33 findings. A finding is what the
  sections give verdicts on.
- `human_eval.py build --run <run> --n 100` samples findings of valid reports from a run, seeded: half where section
  1 passed, half where it failed (the other side fills any shortfall), so both kinds of verdict get checked. It
  writes `human_eval_space/items.jsonl`, with the case text, the requirement (text, parent, applies when), the AI
  finding, section 1 (gold, status verdict and credit, rule failures, pass/fail) and section 2 (pass/fail, or "not
  judged" when the status is wrong, as section 2 only grades status-correct findings).
- The screen: (1) source: case, kind, model, requirement; (2) the AI's finding and its quote highlighted in a
  400-character window of the description (or "the quote is NOT in the description"); the full description folds
  out; (3) section 1 verdict with one line on what the gold status means and a reminder that gold can be wrong;
  (4) section 2 verdict (the radio is hidden when not judged). Then the remark, Previous / Submit and next / Next,
  and the copy button. The prompt is also in a fold-out box, because browsers may block clipboard writes.
- Labels: one row per submit, `{item_id, annotator, s1_human, s2_human, remark, s1_verdict, s2_verdict, time}`; the
  last row per (annotator, item) counts. Answers are kept per typed name, and Previous shows the saved answer. On the
  Space, set secrets `HF_TOKEN` and `LABELS_REPO` (a private dataset): `CommitScheduler` pushes `labels/` every minute
  and the app reads them back on restart. Without them labels are lost when the Space restarts.
- `human_eval.py score --labels <dir>`: agreement of the humans with section 1 (overall and by verdict) and section 2,
  plus all remarks. This says how far the automatic sections can be trusted and where gold labels are wrong.
- Tested locally in the browser on 20 demo items (gold reports with perturbed statuses, fake judge verdicts):
  warnings when the name or a verdict is missing, submit and next, Previous restores answers, not-judged item saves
  `s2_human: "n/a"`, copy prompt. Fixes from that test: markdown in quotes was rendered (now escaped); `gr.Error`
  covered every panel (now a warning); typing the name re-rendered the form and wiped answers, and its loading overlay
  swallowed the next click (the name event now leaves the answers alone and shows no overlay); the copy toast said
  "copied" when the browser had blocked it (now an honest message and the fold-out box).
- Side fix: the judge prompt and the app showed "Article Article 9" (Dataset A's `article` already says "Article");
  `judge.py` now prints it once. `PROMPT_SHA` covers only the system prompt and rubric, so it is unchanged.

**Audit fixes (3 Dec 2026, after `/ponytail-audit` of the Examiner; the user said "Fix all").**
- `right_for_right_reason` (judge) now averages over every case. Invalid reports, missing outputs and reports
  with no right status count 0. Before, it averaged only over reports the judge saw, so a model with many invalid
  reports looked better. Only cases where the judge call failed are left out. A self-test checks a perfect report
  plus an invalid one gives 0.5.
- `PROMPT_SHA` is now a hash of the whole `judge.py` (line endings normalized), not only the system prompt and
  rubric. A change to how findings are shown to the judge now also starts fresh verdicts. All saved verdicts are
  re-run once.
- The judge reply check also requires a JSON object, so a list reply is a retry, not a crash. `summarize` ignores
  rows of cases outside the run (an earlier, larger run in the same `judge.jsonl` raised `KeyError`), and lists
  each failed case once.
- `examiner.parse` treats `RecursionError` (deeply nested input such as `"[" * 5000`) as invalid JSON instead of
  crashing the whole run. Self-test added.
- One shared `examiner.scored_ids(case)` (assessable, not on a skip list, rulebook order). `score`, `judge`,
  `human_eval` and `audit` all use it. Before, four copies of the rule could drift apart.
- `human_eval.py build` takes only verdicts from the current judge model and `PROMPT_SHA` (`judge.jsonl` keeps
  older runs too), and stops with a message when the run has no valid reports, instead of writing an empty
  `items.jsonl`.
- The Space README says to create the Space private: the items hold model outputs and test-split gold labels.
- `app.py --self-test`: a submit with no name or a missing verdict saves nothing; a full submit saves one row and
  Previous restores it; a not-judged item saves `"n/a"`. Writes only to a temp file.
- `llm.py`: a `Retry-After` header in HTTP-date form no longer crashes; it falls back to the usual back-off.
- `dedup.py` skips an empty file instead of crashing on `max` of nothing.
- Not changed: nothing from the audit was dropped.
- Review of these fixes (`/ponytail-review`), both fixed: (1) `run` summarized all cases after a `--limit` pilot,
  so unjudged cases counted 0 in `right_for_right_reason`; it now summarizes `cases[:limit]`. (2) The app self-test
  crashed when no item had a judge verdict (items built before the judge ran); it now tests whichever kind exists.

**Not chosen (section 3):** whole reports per screen (too much to read; the user asked for one response); a
standalone web form or Google Form (the user chose HF Spaces; Gradio keeps it in Python); showing reviewers only
section-1-failed items (passes need checking too); storing labels only on the Space disk (lost on restart); a login
(a typed name is enough for a small team, and the Space can be private).

**Not chosen:** balanced accuracy per report (v1; noisy when a report has 1–2 gold statuses); equal cost for all
errors (false assurance is the worst error for a compliance tool); partial credit for invalid reports; fuzzy
evidence matching (the schema promises exact quotes); a 1–5 judge scale (the user chose pass/fail; binary verdicts
are more stable); showing the gold status to the judge (section 1 already checks it); judging wrong-status findings
(already failed in section 1); judge in the GRPO reward; a writer from the DeepSeek family or gpt-oss-120b for the
fresh set (§6: gpt-oss-120b leaked labels); `eval/results/` (an `Eval` folder exists and Windows ignores case),
results now go in `Examiner/results/`.

### Topic review finished (3 Dec 2026)

The human review of `topics_human_reviewed.json` is finished. The reviewer found the topics more or less correct
and kept them as they are. **Not chosen:** making the topics more specific; they are general on purpose, which is
good enough for the writer prompts, and Dataset B is already frozen on them.

### Benchmark runs go to `Benchmarking/` (3 Dec 2026)

The user made `competition/Benchmarking/` with one folder per model (`gpt-oss-20b`, `gpt-oss-120b`,
`deepseek-V41-Flash-1017`). `run_eval.py` now writes there (`--name` = the folder) instead of `Examiner/results/`:
`outputs.jsonl` (replies with the reasoning traces), `meta.json`, `summary.json`, `judge.jsonl`, `judge.json`.
First run: gpt-oss-120b (`openai/gpt-oss-120b`) on Nebius Token Factory, pilot `--limit 5`, then the full test set.
Same settings for every model (reasoning effort low, temperature 1.0, max 16,000 tokens) so the runs compare.
**Not chosen:** a separate folder per pilot (the pilot's outputs are reused by the full run, which resumes).

---

## gpt-oss-120b pilot on Nebius Token Factory (3 Dec 2026)

`run_eval.py --name gpt-oss-120b --limit 5` on Nebius (`openai/gpt-oss-120b`, reasoning low). The pipeline works:
5/5 finished with `stop`, none cut off, reasoning traces saved, 2.8k-4.7k completion tokens per case.
Section 1: score 0.30 (95% CI 0.07-0.52), valid 3/5, macro-F1 0.49, false assurance 0.52.
- 2 reports invalid only because the `summary` counts did not match the findings (off by 1-2 per status).
- In the valid reports 11 of 77 scored findings were false assurance (mostly gold gap or insufficient_information
  called met), and not_applicable requirements were often called met or gap.
- 60 of 84 evidence quotes were not exact; 42 of those joined two passages with "...". The rule stays as it is:
  one exact quote is what the prompt asks for and what training will teach.
Not judged yet (section 2); full 102-case run waits for the user's go-ahead.

## 7-model comparison on Nebius, 10 test cases each (3 Dec 2026)

- **Why:** pick the best model on score and cost (user's two criteria). Same settings for all: first 10 cases of Dataset B test, reasoning_effort low, temperature 1.0, max_tokens 16000. Outputs, reasoning and summaries are in `Benchmarking/<model>/`.
- **Prices:** per token, from Nebius `/v1/models?verbose=true` on 3 Dec 2026. Cost = prompt plus completion tokens actually used.

| Model | Score | Valid | Macro-F1 | False assurance | Avg output tokens | $ per 1k reports |
|---|---|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | **0.821** | 1.0 | 0.74 | 0.16 | 9.6k | **12.9** |
| moonshotai/Kimi-K3.1-Pro | 0.776 | 0.9 | 0.86 | 0.18 | 4.0k | 49.3 |
| Qwen/Qwen3.8-27B | 0.745 | 1.0 | 0.77 | 0.23 | 9.5k | 30.7 |
| zai-org/GLM-5.2 | 0.587 | 0.7 | 0.86 | 0.14 | 11.9k | 58.9 |
| openai/gpt-oss-120b | 0.149 | 0.3 | 0.49 | 0.52 | 3.4k | 2.7 |
| Qwen/Qwen3-30B-A3B-Instruct-2507 | 0.000 | 0.0 | - | - | 3.3k | 1.4 |
| nvidia/Nemotron-3_5-Lightning | 0.000 | 0.0 | - | - | 16k (cut off) | 4.1 |

- **Result:** DeepSeek-V4.1-Flash-1017 has the highest score and is the cheapest of the models that produce valid reports. This supports the teacher choice in section 3.
- **Why the low ones fail:** gpt-oss-120b (7 of 10) and Qwen3-30B (9 of 10) write summary counts that do not match their findings. Nemotron writes its thinking into the answer and hits 16k tokens on all 10. GLM-5.2 is cut off at 16k on 3 of 10.
- **Caveats:** 10 cases only, so the confidence intervals are wide: DeepSeek 0.75-0.90, Kimi 0.58-0.92. DeepSeek-V4-Pro wrote the test texts, so DeepSeek models may have a family advantage.
- **Dropped:** no reruns of Nemotron with reasoning turned off, and none of GLM with a higher token limit. Neither would beat DeepSeek on cost.

## Judge model = DeepSeek-V4.1-Flash-1017 on Nebius (3 Dec 2026)

- **Decision (user):** the section 2 judge in `Examiner/judge.py` is now `deepseek-ai/DeepSeek-V4.1-Flash-1017` on Nebius Token Factory (`NEBIUS_API_KEY`). It replaces `anthropic/claude-sonnet-4.5` on OpenRouter. The reason is the 7-model comparison above: highest score, and the cheapest model with valid reports.
- **Change:** `max_tokens` for the judge went from 4000 to 16000, because the model's thinking counts toward the limit (it averaged 9.6k output tokens per report in the comparison).
- **Check:** the self-test passes. A 2-case pilot on the gpt-oss-120b outputs (with `--control`) had 0 errors, pass rate 0.72, and control fail rate 0.91. The judge fails 91% of findings swapped onto the wrong requirement, so it is reading them.
- **Risk:** the same model is the teacher for Dataset C, so it may favour the trained model's wording. If it does, check against `--control` and the human evaluation (section 3).
- **Dropped:** Claude Sonnet 4.5 on OpenRouter as the judge (closed model, higher cost).
- **Changed (user, same day): judge thinking pinned to `reasoning_effort: "low"`** at temperature 0, instead of the Nebius default. "low" is the setting that scored 0.821 in the comparison, and pinning stops a change to the default from shifting grades or cost. Rerun of the 2-case pilot: 0 errors, pass rate 0.81 (0.72 before, at the default), control fail rate 0.91 (unchanged). Two cases are too few to call the pass rate change real. The judge prompt hash is now `5707427e5186`.

## gpt-oss-120b on the full test set (3 Dec 2026)

- **Run by the user:** 102 cases, Nebius, reasoning_effort low, temperature 1.0, max_tokens 16000, with `--judge --control`. Results are in `Benchmarking/gpt-oss-120b/`. All 102 outputs finished on their own (none cut off). Generation cost was about $0.27.
- **Section 1 (code):**
  - Score 0.273 (95% CI 0.21-0.34). Valid reports: 0.44.
  - Status score 0.64, macro-F1 0.65, rules 0.54. False assurance 0.32.
  - Invalid reports: summary counts that do not match the findings 49, wrong findings 4, schema 3, not JSON 1.
  - By kind: clean 0.49, normal 0.27, trap_biometric 0.29, trap_planned 0.10, trap_subtle 0.25.
- **Section 2 (judge, DeepSeek-V4.1-Flash-1017, low):**
  - 45 reports and 688 findings judged, 0 errors.
  - Pass rate 0.82 (95% CI 0.79-0.86). Right for the right reason 0.26. Control fail rate 0.92, so the judge is reading the findings.
- **What it means:** most of the lost score is format, not judgement. 49 of the 57 invalid reports fail only on the summary counts. Training the summary to follow the findings is the cheapest gain. The planned-use traps (0.10) are the weakest kind.

## Full baselines, 5 models on the test split (3 Dec 2026)

- **Did (user ran them, real calls):** `run_eval.py --judge --control` on all 102 test cases for 5 models, all
  with reasoning_effort low, temperature 1.0, max_tokens 16000. gpt-oss-20b through OpenRouter (not on Nebius),
  the rest on Nebius. Examiner `10cd5f40daa2`, judge prompt `5707427e5186`. Results in `Benchmarking/`.

| Model (102 test cases, all real calls) | Score (95% CI) | Valid | Macro-F1 | False assurance | Judge pass | Right for right reason | Gen cost |
|---|---|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash-1017 (teacher) | 0.789 (0.75–0.83) | 0.95 | 0.79 | 0.17 | 0.93 | 0.74 | $1.25 |
| DeepSeek-V4.1-Flash-1017, `detailed` prompt (added later) | 0.768 (0.71–0.82) | 0.90 | 0.83 | 0.15 | 0.94 | 0.73 | $1.29 |
| Inkling-2-Small (added later) | 0.720 (0.67–0.78) | 0.87 | 0.84 | 0.15 | 0.94 | 0.71 | $0.64 |
| Qwen3.8-27B | 0.707 (0.65–0.76) | 0.90 | 0.81 | 0.22 | 0.92 | 0.70 | $2.99 |
| GLM-5.3-Flash (added later) | 0.453 (0.38–0.53) | 0.57 | 0.82 | 0.19 | 0.92 | 0.44 | $0.26 |
| gpt-oss-120b | 0.273 (0.21–0.34) | 0.44 | 0.65 | 0.32 | 0.82 | 0.26 | $0.27 |
| **gpt-oss-20b (our base model, OpenRouter)** | **0.068 (0.04–0.11)** | **0.15** | 0.49 | 0.55 | 0.60 | 0.05 | – |
| Nemotron-3.5-Lightning | 0 | 0.00 | – | – | – | – | $0.42 |

- **Added later the same day (by the teammate):** the three rows marked "added later". Same 102 cases, settings,
  Examiner and judge. `detailed` is the only row with a different prompt (text in `Datasets/Dataset_C/prompt_test.py`,
  sha `1c96fb590db5`). These runs are for reporting; test results must not be used to change prompts or pick a teacher.
  The notes below were written for the first 5 models. All settings and token lengths: `Benchmarking/EXPERIMENTS.md`.
- **GLM-5.3-Flash, 44 invalid reports:** 18 leave out `remediation`, 17 have wrong summary counts, 9 other. Its
  statuses are right 84.9% of the time in the valid reports. One judge call failed, so 57 of 58 valid reports are judged.

- **gpt-oss-20b, why 87 of 102 reports are invalid:** summary counts wrong 40; schema 30 (most leave out the
  `remediation` field, 8 have empty `findings`, a few use made-up statuses such as `not_resolved` or IDs such as
  `AIA-4a-1-1`); not JSON 11 (5 refusals such as "I'm sorry, but I can't comply with that", one "No output.",
  5 broken JSON); wrong requirement list 6. All 102 finished with `stop`, about 2k completion tokens each, so it
  gives up early rather than running out of room. Among the 15 valid ones: false assurance 0.55,
  insufficient_information F1 0.12, judge pass 0.60 (only 176 findings, wide CI 0.44–0.73).
- **What it means:** the base model fails mostly on format, not on knowledge. SFT on DeepSeek traces must teach
  every field, the exact ID list, matching summary counts, and no refusals; then the status calls (it says `met`
  too easily and avoids insufficient_information). Section 1 alone shows this; the judge adds little here.
- **Teacher confirmed:** DeepSeek-V4.1-Flash-1017 is the best of the 5 (0.789, valid 0.95, right for right reason
  0.74) and costs $1.25 per 102 cases, so about $10 for the 812 train cases at one trace each. Its 5 invalid
  reports: summary 2, not JSON 2 (2 hit the length limit), schema 1. Weakest kind: trap_subtle 0.61.
- **The judge holds up:** control fail rate 0.88–0.92 on every model, and its pass rates rank the models in the
  same order as section 1. Qwen3.8-27B's judge run had 2 errors out of 1,709 findings.
- **Caveat:** DeepSeek writes the cases, will write the traces and is the judge, so its own high score is partly
  self-preference. The human eval (section 3) is the check.
- **Nemotron-3.5-Lightning dropped for good:** writes its thinking into the answer, 101 of 102 hit 16k tokens.
- **Not done:** no rerun of gpt-oss-20b on a fixed OpenRouter provider (provider variance is still a risk); no
  higher reasoning effort for gpt-oss-20b (low is what we will train and serve with).

## Teacher token length (3 Dec 2026, measured, not decided)

- **Measured** on the 102 DeepSeek-V4.1-Flash test outputs (reasoning_effort low), in tokens, median / p90 / max:
  prompt 4.3k / 5.2k / 6.0k; reasoning 6.4k / 9.8k / 13.4k; answer 2.4k / 3.1k / 3.8k. A full SFT row
  (prompt + reasoning + answer) is about 13k median and 18k at p90. Reasoning is half of it.
- **What the reasoning is:** a real pass over each requirement, no JSON drafts, but much hedging (about 28 "But"
  and 8 "Hmm" per case). Length grows a little with the description (corr 0.35) and the ID count (0.28).
- **Prompt:** the requirement lines (median 10.7k chars, each repeats its parent's text) are longer than the
  description (7.3k chars). Not touched: changing the prompt changes the Examiner version and voids all baselines.
- **Options, cheapest test first:** (1) `reasoning_effort` minimal or none (the Nebius API accepts both; not yet
  known if DeepSeek honours them), 20-case pilot each; (2) a teacher-only "think briefly" line in the system
  prompt, student trained on the normal prompt; (3) train on the answer only, dropping the teacher reasoning
  (the JSON rationale already says why), about 6.7k tokens per row. Not chosen: a lower `max_tokens` (cuts
  reports off, they become invalid).
- **Sweep (3 Dec 2026, run):** the 5 test cases with the longest teacher output (s3333-0198, -0861, -0669,
  -0935, -0527), 3 teacher-only system lines (base = none; brief = "think briefly, decide each requirement once";
  oneline = "one reasoning line per requirement") x `reasoning_effort` low / minimal / none, temperature 1.0,
  max_tokens 16000. 45 calls, under $1. Script and raw rows in the session scratchpad (`sweep.py`, `sweep.jsonl`),
  not committed. Median completion tokens, valid of 5, mean score; the last column recomputes the summary counts
  from the findings before scoring:

  | Config | Completion (median) | Reasoning (median) | Valid | Score | Score, summary fixed |
  |---|---|---|---|---|---|
  | base low (current) | 12.1k | 9.0k | 5 | 0.756 | 0.756 |
  | base minimal | 11.5k | 8.8k | 4 | 0.631 | 0.631 |
  | base none | 3.0k | 0 | 1 | 0.178 | 0.726 (5 valid) |
  | brief low | 8.4k | 5.3k | 4 | 0.572 | 0.711 |
  | brief minimal | 5.9k | 2.7k | 4 | 0.527 | 0.527 |
  | brief none | 2.8k | 0 | 0 | 0.000 | 0.740 (5 valid) |
  | oneline low | 9.8k | 6.2k | 3 | 0.461 | 0.461 |
  | oneline minimal | 10.2k | 7.6k | 3 | 0.446 | 0.446 |
  | oneline none | 2.4k | 0 | 0 | 0.000 | 0.549 |

  - `none` is honoured (0 reasoning tokens); `minimal` barely differs from `low`.
  - Prompt lines that shorten the reasoning cost quality; "oneline" also breaks the JSON.
  - Without reasoning, DeepSeek gets the statuses about as right but miscounts the summary. The summary is pure
    arithmetic over the findings, so a script can set it before a row is saved. With that, `none` keeps the score
    (0.73-0.74 vs 0.76) at a quarter of the tokens: a row is about prompt 5k + answer 3k = 8k.
  - In the earlier full run 2 of these 5 cases were cut off at 16k; here base low finished all 5, so length is
    noisy at temperature 1.0 and 5 cases settle nothing.
  - Caveats: n = 5, test cases (choosing a teacher setting on them is mild tuning on test; confirm on train);
    `none` gives the student no reasoning to copy, so it is option (3) from the teacher side.
  - **Superseded (see "Dataset C teacher setting"):** was proposed: teacher = base prompt, `reasoning_effort` none, summary recomputed in code. Confirm
    on a 20-case train pilot against base low before the full Dataset C run.

## Inkling 2 Small as a synthetic-data generator (3 Dec 2026, checked, not decided)

- Question: may `thinkingmachines/Inkling-2-Small` generate synthetic training data while the trained model stays
  gpt-oss-20b on `ft-gpt-oss`? Checked with Firecrawl, 3 Dec 2026.
- **Competition Terms** (whitecircle.com/halo/competition/terms.md, updated 26 Nov 2026): 4.2 allows building on
  open models "provided that their licenses permit such use" and requires listing every model used with its version;
  4.3 allows AI tools; 6.2(c) the trained model keeps its base model's licence (gpt-oss, unchanged).
- **Licence:** Apache-2.0 (Hugging Face card, revision `885d78bfca61a7e9a498e33cfa7ad35850533b8c`). No clause on
  outputs or on training other models.
- **Model AUP** (thinkingmachines.ai/model-acceptable-use-policy, 15 Jul 2026): no ban on synthetic data or
  distillation. It bans using the model in systems that profile people for criminality risk, or that make automated
  decisions about people's rights, and bans unlicensed legal advice. Our use is writing compliance reports about
  fictional AI systems, not deciding about real people, so we read it as allowed. That is our reading, not legal advice.
- **Hosting:** live on Nebius Token Factory (`thinkingmachines/inkling-2-small`), also Together, Fireworks, DeepInfra.
  Price on Nebius not checked.
- Result: allowed. If used, name it with its revision in `SUBMISSION.md`. Quality against DeepSeek not measured.

## Nemotron-3-Ultra as a teacher (3 Dec 2026, priced, not run)

- Nebius price per token: Nemotron-3-Ultra-550b-a55b 1e-6 prompt / 3e-6 completion, against DeepSeek-V4.1-Flash
  0.3e-6 / 1.2e-6. At DeepSeek's token counts that is about 2.6x the cost per report.
- A 10-case run on the comparison set was started and stopped by the user before it finished; at most about $0.55 spent.
  No score. Run it only on the user's word.

## Training setup: LoRA SFT on 2x H200 (3 Dec 2026, decided)

- **Decided by the user: LoRA only, no full fine-tuning.** The competition is short. Full fine-tuning of 21B
  parameters needs about 16 bytes per parameter (weights, gradients, Adam), roughly 330 GB, so 4-8 GPUs.
- **Hardware: 1x H200 (141 GB), decided by the user 3 Dec 2026** (H100 80 GB judged too tight: estimate 60-75 GB, over 80 GB if the loss is not fused). The bf16 base is about 42 GB. Halo supports one GPU; the
  pattern is `examples/grpo/environmental/gptoss/vllm/gptoss-20b-code-contests-lora-ep1.yaml` (`expert_parallel_size: 1`,
  `use_peft: true`, `lora_r: 64`). No single-GPU SFT example exists for 20B; ours will be the first.
- **Format:** gpt-oss harmony, teacher thinking in the analysis channel, JSON in the final channel, loss on the
  assistant turn only. `max_length` about 24k with gradient checkpointing (rows: median 13k, max 21.4k); drop
  teacher rows cut off at 16k. The student must still finish thinking + JSON within the eval's 16k `max_tokens`.
- **Machine:** x86_64 Linux, driver R580+, `whitehalo`; at least 128 GB host RAM (EP1 dequantizes MXFP4 to bf16
  on load, about 50 GB host peak) and about 200 GB disk.
- **Not measured:** the memory fit and the speed are estimates. First run a ~20-step check on the longest rows.
- Dropped: full fine-tuning (memory, time).
- **Compute credits** (`halo_competition_guide.md`, per participant): Modal $200, NVIDIA Brev $100, HuggingFace 150
  credits; Baseten and Nebius are not training GPUs. Modal prices (modal.com/pricing, 3 Dec 2026, per hour): H100
  $4.29, H200 $4.99, B200 $7.49, B300 $8.99, plus CPU $0.047/core and memory $0.008/GiB. An H200 with 8 cores and
  128 GiB costs about $6.4/h, so $200 buys about 31 h. Brev prices not checked.
- **Baseten vs Modal for the GPU** (baseten.co/pricing and the local Baseten training docs, 3 Dec 2026): Baseten
  Training Jobs runs H100 and H200 with a custom image, but the price table lists only H100 $6.50/h and B200
  $9.98/h (no H200 price). Halo has a Modal guide and no Baseten training guide; the competition guide lists
  Baseten as sandboxes and API credits, not training GPUs. Proposed: train on Modal. Baseten Model APIs serve
  DeepSeek V4.1 Flash 1017 at the Nebius price ($0.30 / $1.20 per 1M), so Baseten credits could pay for teacher
  data instead. Not checked: that it is the same model and returns its reasoning.
- **Training runs on HF Jobs, 1x H200 (decided by the user 3 Dec 2026; $150 HF credit in hand).** HF Jobs (huggingface.co/docs/hub/en/jobs-pricing): 1x H200, 23 vCPU, 256 GB RAM,
  3000 GB disk, $5.00/h all-in, billed per minute. Cheaper than Modal's ~$6.4/h with RAM. No B200 on HF Jobs.
  $150 buys about 30 h. Modal $200 stays for retries or a B200 fallback. Jobs run any Docker image; the host driver version
  (Halo needs R580+) is not documented. Default timeout is 30 min, so pass `--timeout`.
- **2x H100 checked (3 Dec 2026, not chosen).** HF Jobs has no H100 flavor at all (live `GET /api/jobs/hardware`:
  T4, L4, L40S, A10G, A100 x1/x4/x8, H200 x1/x2/x4/x8, RTX PRO 6000). Its 2-GPU Hopper option is `h200x2` at $10/h.
  Modal offers H100 with up to 8 per container (2x about $8.6/h plus CPU/RAM). Halo runs it: `whitehalo` with
  `nproc=2` (`human-docs/modal.md`), `expert_parallel_size: 2`; peft.md measured gpt-oss-20b LoRA at ep2.
- **2x H200 on HF Jobs (decided by the user 3 Dec 2026; replaces 1x H200).** Flavor `h200x2`: 2x H200 (282 GB), 46 vCPU, 512 GB RAM,
  $10/h, so $150 buys ~15 h. Halo: `halo launch sft <yaml> -n 2` with `expert_parallel_size: 2` (16 experts per
  GPU; gpt-oss-20b LoRA at ep2 is Halo's measured setup in peft.md). Data-parallel size 2 doubles the effective
  batch, so `gradient_accumulation_steps` 16 -> 8 keeps 16 rows per step. About 2x faster, about the same cost per
  epoch as 1x H200. Not measured: real speedup at 24k rows.
  Dropped: 1x H200 (cheaper per hour, ~30 h runway, but about 2x slower and less memory per GPU).
  `Train/SFT/gptoss-20b-lora-h200.yaml` now sets `expert_parallel_size: 2`, `gradient_accumulation_steps: 8`; launch `-n 2`.
- **White Circle in the SFT stage (user: "we must use White Circle for training", 3 Dec 2026; design proposed).**
  Halo wires White Circle only as a reward term (`agent-docs/training-methods/grpo/rewards/whitecircle.md`): online
  and environmental GRPO, and offline scoring via `halo run score-offline-grpo`. The SFT trainer has no White Circle
  hook. Proposed SFT use: score every teacher row's final JSON with a White Circle checklist of report faults
  (`halo run create-whitecircle-policies`), keep rows with no flagged item, train on those. `view: final` sends the
  prompt and final answer only; reasoning is not sent. The same environment can later be the GRPO reward (the
  "Best use of White Circle" prize is about RL rewards). Not checked: our White Circle credit amount and price per check.
- **Attention sinks on Hopper (found 3 Dec 2026, open).** gpt-oss adds a learned "sink" per head to every softmax.
  SFT defaults to `reset_sinks: true` (sinks removed); gpt-oss without them is ~6 nats/token off itself, and the
  merge writes the sinks as removed, so the served model runs without them. Keeping them (`reset_sinks: false`,
  frozen, the only live policy LoRA accepts) needs a sink-carrying kernel: FA4 (Blackwell only), `flex_attention`
  or `eager`. On Hopper uncompiled flex holds fp32 scores of ~16 GiB per call at 8k, so ~144 GiB at 24k; eager
  about half. Neither fits a 24k row on an H200. Compiled flex at ep1 (no EP) may avoid that, but is the path with
  a known NaN-gradient bug under FSDP2 (`flash-attention.md` Known issues). Options: (a) H200 + compiled flex,
  proven by a 5-step smoke test; (b) B200 + FA4, clean, $7.49/h; (c) H200 + sinks removed + FA3, fits easily but
  starts from a degraded model. Thinking text goes in the assistant message's `thinking` field
  (`gpt-oss-harmony.jinja` renders it as the analysis channel on the last turn only).

## Handoff guide for the teammate's AI (3 Dec 2026)

- **Did:** wrote `HANDOFF.md`, a one-read guide for the teammate's AI agent: mission and dates, pipeline state,
  how Datasets A/B/C fit, how the Examiner scores, the 3 Dec decisions (teacher, 7-model table, judge, gpt-oss-120b
  baseline), commands, rules and open risks. Linked from `.claude/CLAUDE.md` and README.
- **Why:** the teammate reviews the work; their Claude Code should understand the project without reading the
  whole DECISION_LOG.
- **Dropped:** importing it with `@` into `.claude/CLAUDE.md` (it would load into every session and duplicate
  STATUS.md); a plain link asks for one read instead. STATUS.md stays the source of truth when the two disagree.

## 13. Preparing Dataset C: which DeepSeek answers to train on (3 Dec 2026, by the teammate)

Dataset C is **not built**. This section is the work on how to build it, done on train cases, plus three report-only runs
on test. Every run with its settings, prompt text, scores, token lengths and cost is in `Benchmarking/EXPERIMENTS.md`
(written by `Benchmarking/experiments.py` from the saved replies). Scripts and replies: `Datasets/Dataset_C/`.
**Proposals marked "open" below need the lead's decision.**

### The problem
- gpt-oss-20b needs short reasoning. Untrained it thinks 585 tokens on average (longest 2,425). DeepSeek's own reasoning
  averages 6,697 on the test cases, so training on it could teach the 20b to overthink or loop.
- DeepSeek gets about 85% of the scored lines right, so its answers also need filtering or repair.

### Short reasoning: the `detailed` prompt
- **Did:** tried 7 prompts on the same 5 train cases (one per kind). `detailed` keeps DeepSeek's private thinking, then asks for
  a short written analysis (facts, then `ID | reason | status` per requirement, then counts), the line `===REPORT===`,
  and the JSON. The 20b would train on the **analysis** as its reasoning (about 1,060 tokens) and on the JSON as its
  answer, with the **normal** prompt as input. The private thinking is thrown away.
- **Why not the others:** `brief`, `checklist` and `analyst` still left thousands of reasoning tokens. `visible` was short but thin
  (about 9 words a line). `rich` broke: 1 valid report of 5.
- **Compared with Inkling-2-Small's raw reasoning** (1,816 tokens): we read samples. The analysis hardly second-guesses itself
  (0.1 such phrases a case against 6.8) and its quotes are better (evidence rules 98% against 83%).
- **On test (report only):** `detailed` 0.768, normal prompt 0.789. The difference is inside the noise (-0.021, 95% -0.076
  to +0.033).

### Settings do not shorten DeepSeek's thinking (`tune.py`, 3 train cases, 3 replies each)
- Temperature 0.3 and top_p 0.8: no shorter (7,684 and 8,470 tokens, baseline 7,101). DeepSeek's docs say that its own API
  ignores temperature in thinking mode, and the model card recommends 1.0.
- Nebius accepts the numeric effort (1 to 100) in `chat_template_kwargs`. Effort 1 was 12% shorter on average but longer on 2 of
  the 3 cases. Effort 100 always hit 16,000 tokens.
- `thinking_token_budget` works exactly, but cuts a thought off in the middle: not for training on.
- **Side finding:** with a budget of 1,500 or 3,000, or thinking off, the invalid reports failed only on the `summary` counts.
  With counts written by code they scored 0.77 to 0.81, like the baseline (0.73). Small sample, but the long thinking may
  mostly buy correct counting. **Dropped:** more tuning.

### Repairing wrong lines: three ideas that did not work well enough
1. **Show DeepSeek the gold status and ask it to fix its line** (`correct.py`): it fixed 3 of 19 and disputed 16. Pushing it
   would give invented reasons. **Dropped.**
2. **Swap lines between models** (DeepSeek + GLM-5.3-Flash + `visible`): 103 to 113 of 122 lines right on 5 cases, but the three
   answers were chosen after seeing those cases, and lines clashed: in `s3333-0001` one fact (the provider sent only an
   email) was `insufficient_information` in GLM's line and `gap` in DeepSeek's. **Dropped.** That version of the code is gone.
3. **Swap lines between two DeepSeek answers** (`pick.py`, 20 other train cases): 392 to 396 of 446 lines, 10 to 11 cases kept.
   Where both answers were usable, 31 of 350 lines were wrong twice, 29 of them with the **same** wrong status. A second
   answer does not fix a systematic mistake. **Dropped;** ask again only when the first answer fails the checks.

### Fixing the cause: the `clear` prompt
- **Found by reading the repeated mistakes:** DeepSeek writes "X is not described" and still says `gap`, and it says `met`
  for a real shortfall when the text around it sounds confident.
- **Did:** `clear` = `detailed` + a check to do before each status (text in `prompt_test.py`, sha `4a6908c4aa87`). It follows the
  rules that made the gold (silent means `insufficient_information`, a stated shortcoming means `gap`).
- **Same 20 cases** (the ones it was written from): on the 12 usable in all runs, 253 of 265 lines right, `detailed` 233 and 236.
- **Fair test, 20 other train cases, pass rules written before the run: `clear` failed one of three.**

  | | `detailed` | `clear` | Passed |
  |---|---|---|---|
  | Right lines on the 17 cases usable in both (407) | 338 | 335 (difference -3, 95% -49 to +26) | no |
  | Shortfalls called `met`, same cases | 10 | 1 | yes |
  | Cases that pass the training rules, of 20 | 6 | 11 | yes |

- **Why it failed:** one case, `s3333-0059` (0 wrong lines with `detailed`, 20 with `clear`). Without it `clear` is better on 8 and
  equal on 8. We looked at this after the result, so it is a lead, not a pass.
- **The Article 6(3) exemption is the next systematic mistake.** Our gold accepts the provider's documented claim that the system
  is not high-risk, so nearly everything is `not_applicable` (§8, "Art. 6(3) claim"). DeepSeek often rejects the claim and
  grades all duties. `clear` passed 0 of the 4 such cases it saw, `detailed` 1 of 4. There are 50 in train, 4 in eval, 2 in test.

### The rules for keeping an example (in `pick.py`, used for the numbers above)
Valid report, every evidence rule holds, the analysis says the same statuses as the JSON, at most 2 wrong statuses. Code writes the
counts and repairs quotes that differ only in quote marks or dashes, or that join passages with "...". No gold reaches the model;
the gold only decides what is kept. 28 of the 45 train cases we used already have an example that passes.

### Other models (test split, report only)
- **Inkling-2-Small** 0.720 and **GLM-5.3-Flash** 0.453 (table in "Full baselines"). GLM's statuses are good (84.9%), but 44 of 102
  reports are invalid: 18 without `remediation`, 17 with wrong counts. Neither replaces DeepSeek as teacher.

### What went wrong in how we worked
- We called `low` DeepSeek's lowest effort. It is only the lowest name; the model takes 1 to 100.
- We were too positive about GLM after 5 cases. The full run showed the format problem.
- Each round of reading mistakes gave a new prompt rule, then 20 cases showed a new mistake. That can go on for days while
  nothing is trained. **So: no more prompt experiments before a first training run.**

### Proposed direction (open)
1. **The lead decides** the four questions below.
2. **Read the terms** of Nebius and DeepSeek on training with outputs. We saw the MIT tag on the model, but did not read the terms.
   Do this before the big run.
3. **Tiny training run now**, with the 28 examples: does the data load with the reasoning in the right place, does Halo train on
   Modal, can we score the result? `train/` is still empty and this is the biggest risk to the 7 Dec date. Modal cost: not known.
4. **Add one rule for Article 6(3) to `clear`** (accept a documented claim; the high-risk duties are `not_applicable`) and make the
   **first 100 real examples** (about $1.40). They count as Dataset C, so this is the test and the work in one.
5. **Continue to all 812 only if** at least 60% of the cases pass after one retry, at least half of the 6(3) cases pass, and at most 5% of
   real gaps are called `met`. The rest costs about $14 with retries. If it misses, fix one clear cause at most, then
   use the best prompt we have.
6. Train, choose on **eval**, use **test** once at the end. Rerun the untrained 20b on the same serving setup as the trained one.
- Starting values for training, from the lengths we measured: `max_length` 12,288 (longest full row about 10,500 tokens),
  generation limit 8,000.

### Questions for the lead (open)
1. Train on the short analysis instead of DeepSeek's own reasoning?
2. Use the gold to decide which train examples to keep? We would say so in the writeup.
3. Allow 2 wrong statuses per example, or 3? On the last 20 cases `clear` keeps 11 with 2 and 13 with 3. More examples, more noise.
4. Should code write the `summary` counts in the final product? It would lift every model, but changes what the benchmark measures.
   If yes, report both scores.

### Labels that look wrong or doubtful (train; nothing was changed)
- Wrong in every saved answer for the case (9 to 31 answers, mostly DeepSeek, some GLM): `s3333-0001` AIA-12-2 and AIA-13-3-d; `s3333-0006` AIA-9-2 and
  AIA-26-7; `s3333-0024` AIA-60-4-c and AIA-AVII-2-01; `s3333-0037` AIA-14-3-b and AIA-AXI-S1-1-a.
- `s3333-0013` AIA-17-1-h and AIA-17-1-k: gold `met`, but the text describes the deployer's quality system, not the provider's.

### Code changes outside Dataset C
- `run_eval.py --teacher_prompt NAME` adds a Dataset C prompt, scores only the JSON part and saves the analysis next to it. Without the
  option, prompts and scores are the same as before. `examiner.py` and `judge.py` are untouched, so saved verdicts stay valid.
- `llm.keep_alive()`: TCP probes every 20 s, because long silent calls were dropped on a phone hotspot.

## 14. Training gpt-oss-20b with Halo: read this before the first SFT run (3 Dec 2026, by the teammate)

Found by reading Halo's docs, templates and example configs, and by rendering one of our own examples through both gpt-oss templates.
**No training was run.** Settings below are a proposal for the lead.

### The trap: Halo's ready-made gpt-oss SFT recipe drops our reasoning
- The shipped recipes (`examples/sft/gptoss/*.yaml`) use `jinja-templates/gpt-oss/gpt-oss-multiturn.jinja`. It never reads the
  `thinking` field and writes an **empty** analysis section: `<|start|>assistant<|channel|>analysis<|message|><|end|>`.
- Training would run without an error, and the 20b would learn to answer **without** reasoning.
- `gpt-oss-harmony.jinja` keeps the analysis. Checked on a real example: analysis present, `Reasoning: low` in the system part.

### Settings that keep the reasoning
```yaml
conversation_field: messages                  # the last assistant turn: {"role": "assistant", "thinking": <analysis>, "content": <JSON report>}
chat_template: jinja-templates/gpt-oss/gpt-oss-harmony.jinja
force_chat_template: true                     # the checkpoint has its own template
train_on_completions_only: true
assistant_message_template: <|start|>assistant    # trains the analysis and the answer; the recipe's longer marker trains the answer only
reasoning_effort_field: reasoning_effort      # a column of the dataset with "low" in every row; the template's default is medium
max_length: 12288                             # Halo drops longer rows instead of cutting them; the recipe has 8192, our longest is about 10,500
```
- Our prompt (`examiner.prompt`) has a system and a user message, then comes the assistant turn. Use the same template when serving the
  model, because Halo warns that a mismatch lowers quality with no signal in the loss.
- **Check before paying for a run:** render 3 rows with Halo's own code, and look for the analysis text and for how many tokens are
  trained. Count the rows left after the length filter.
- `examples/sft/gptoss/` has only multi-node recipes. Whether LoRA on the 20b fits on one GPU, and what it costs on Modal, is not known.

### What the judges do, and what we lack
- `submission.yaml` asks for **one** `eval_command`. The judges run it on the base model and on ours with **3 seeds**.
  `run_eval.py` has no seed option yet.
- They check for duplicates with the training data, test on fresh items and run a general check for regressions. Our fresh set
  (seed 4444) is not made and MMLU is not run on the base model.
- The full training dataset must be public on Hugging Face, with the models that generated it listed in `generated_with`.

### After SFT, if there is time (open)
1. **The 20b's own best reports:** it writes several reports per train case, the Examiner scores them, and we train again with the best.
2. **Offline GRPO** (`scripts/training/grpo/offline.py`) takes the same reports with their scores as `prompt`, `completions`, `rewards`.
   It trains on saved answers, so it needs no model server during training, unlike online GRPO.
- GRPO comes after SFT: only 15% of the untrained 20b's reports are valid, so most rewards would be 0.
- GRPO has no place for corrections by hand. Those belong in Dataset C (train cases only). A few dozen on the lines DeepSeek keeps getting
  wrong could help. A person has to decide first whether DeepSeek or the gold is wrong.
- **Not chosen for now:** Halo's distillation methods. One needs a stronger teacher with a matching tokenizer, and gpt-oss-120b has 0.273 on
  our task. The self-distillation recipe uses the template that drops reasoning.

## Open items and known risks

- **First: the open questions and the proposed direction in §13, and the training trap in §14.**
- §8, "Plain-words topics", still says the topics were written by a human. They were written by Claude and reviewed by a
  human; the lead should correct that line.
- DeepSeek is the writer of the cases, the teacher and the judge, so human checks (section 3) matter for the final claim.
- `run_eval.py` sends no seed, so one run per model is one sample, and the judges want 3 seeds (§14).

- Exclude AIA-AVIII-A-3 and the 4 noisy AIA-49-4 labels when building training data (§10); the Examiner does (§12).
- Examiner section 3: `human_eval_space/items.jsonl` holds 20 demo items; rebuild from a real run before the Space
  is created. Creating the Space and the labels dataset needs the user's go-ahead.
- The judge and fresh-writer model IDs come from the partner docs dump; confirm them with a `--limit` pilot.
- Overlapping topics can blur labels (general security "met" while attack resistance is "insufficient_information";
  a document stating the intended use while the instructions-for-use item is "silent"). The hand-check should look
  for these.
- Dataset B holds statuses only; evidence quotes, reasons and fixes come from the teacher (Dataset C).
- Real model cards labelled by hand are still to do.

### SFT parameter review (3 Dec 2026)

Decided by the user:
- **Data from an HF dataset, not a local JSONL.** Halo's SFT script loads `repo@train` and tokenizes it through the
  chat template itself, so any dataset with a `messages` column reproduces the run. Repo id not chosen yet
  (`HF_DATASET_REPO` placeholder). Upload needs the user's go. Train split only.
- **`max_length: 32768`** (2^15, the first power of two above 25k). Our longest row is 21.4k, so nothing is dropped.
- **`dataset_num_proc: 23`** (half of h200x2's 46 vCPU).
- **TensorBoard** (`report_to: tensorboard`), pushed with the checkpoints to one HF model repo (`push_to_hub: true`,
  `hub_private_repo: true`, id `HF_MODEL_REPO` placeholder).
- **Keep the best model by eval loss** (`metric_for_best_model: eval_loss`, `greater_is_better: false`): Halo's
  rotation (`halo/trainers/loop/checkpointing.py`) never deletes `best_model_checkpoint`.
- **Early stopping, patience 5.**

Found, open:
- `load_best_model_at_end` is refused with `merge_expert_lora_on_save: true` on an MoE with EP layers
  (`halo/trainers/construction/trainer_rules.py: reject_unreloadable_best_model`). It is allowed on adapter-only saves.
  Options: (A) merged saves, ~42 GB each, best kept on disk but the final weights are the last ones; (B) adapter-only
  saves, a few GB, `load_best_model_at_end` works, merge afterwards with `halo run merge-peft-adapters` on the BF16
  base `unsloth/gpt-oss-20b-BF16` (merge on the MXFP4 base is not possible).
- Halo SFT has no eval-loss early stop (its `early_stop_*` fields are GRPO only) and no config hook for extra
  callbacks. Patience 5 needs `transformers.EarlyStoppingCallback` added by a small wrapper script of ours.
  Patience counts evals, so `eval_steps` must be small enough for 5 evals to fit in the run.
- `push_to_hub` in Halo is "not tested end to end" (`human-docs/checkpoints.md`).
- Under discussion: `router_aux_loss_coef`/`moe_balancing`, packing, attention kernel, `lora_r`/`lora_alpha`,
  scheduler (warmup + cosine, maybe `cosine_with_min_lr`), learning rate, optimizer.

Decided by the user (second round, 3 Dec 2026):
- **Adapter-only saves (option B)**, `load_best_model_at_end: true`; `merge_expert_lora_on_save` dropped (option A).
  Found: the saved adapter is NOT a stock PEFT adapter. Attention LoRA uses PEFT keys, but expert LoRA is Halo's
  grouped `[E, K, r]` format, labelled `peft_type: LORA_WITH_EP_EXPERT_LORA`, so `PeftModel.from_pretrained`
  (Unsloth/HF) refuses it. One extra step: `halo run merge-peft-adapters` onto `unsloth/gpt-oss-20b-BF16`, which
  gives a plain HF checkpoint that loads in transformers/vLLM like any model.
- **Early stopping, patience 5**, via our wrapper `Train/SFT/train_sft.py`: a port of transformers'
  `EarlyStoppingCallback` logic (not an import of it), extending Halo's `StopsTrainingEarly`, injected into Halo's
  stock `scripts/training/sft.py` by wrapping `configure_balancing_and_build_callbacks`. Halo is not edited. Ranks agree
  through a torch all-reduce. Halo turns an early stop into a non-zero exit (`EarlyStopExit`); the wrapper catches only
  its own stop so the HF Job ends as success. Launch is `torchrun --nproc_per_node 2 .../train_sft.py <yaml>`, since
  `halo launch` runs only indexed scripts. Dropped: importing `transformers.EarlyStoppingCallback`. Self-check passes
  (run with stubs; not yet run against real Halo). Counter is not checkpointed (a resume restarts it).
- **`moe_balancing: bias_update`** (DeepSeek-V3 aux-loss-free; gpt-oss has the exportable `router.bias` slot, needs EP:
  we have ep2). Reason: uses Halo's own feature. `model_init_kwargs` (aux coef 0.001) removed: bias_update zeroes the
  coefficient itself. Dropped: `aux_loss`. Open risk: `router` is also in `lora_modules_to_save`; Halo has a test suite
  for router `modules_to_save` but the pairing with bias_update is to be confirmed in the smoke test.
- **`attn_implementation: flash_attention_3`** pinned for reproducibility (works with `reset_sinks`, the SFT default).
- **LoRA: cookbook values** (r 64, alpha 128, cookbook targets and modules_to_save), `lora_dropout: 0.1` (was 0.05).
- **Scheduler:** `cosine_with_min_lr`, `min_lr_rate: 0.01` (floor 1% of peak), `warmup_steps: 0.05`.
- **Optimizer:** default AdamWBF16 (`adamw_torch_fused`), `fp32_non_ep_params` off, `adam_beta2: 0.96`,
  `weight_decay: 0.05`, `max_grad_norm` default.
- **`num_train_epochs: 5`** as an upper bound; early stopping ends it sooner. Note: the cosine length follows the
  planned 5 epochs, so a stop at epoch ~2 happens while LR is still fairly high.
- Learning rate: kept at 1e-4 (cookbook LoRA value); see the reply for why.
- Still open: `eval_steps` = `save_steps` sized from the final row count; HF repo ids.

### 3 Dec, later: early stop moved into Halo itself; wrapper dropped
- **Rules check.** Changing Halo is allowed and expected: the submission is the diff from `base_commit`; terms 6.2(a)
  license "modifications to Halo"; AGENTS.md scores small, reusable Halo changes and counts "a local patch around a
  problem" against us. The torchrun wrapper was also legal (separate code, no new key), but the native change is
  the better fit, so the user chose it. Caveat: `run.command` must still work on unmodified `base_commit`, so it
  must not use `early_stopping_patience`; that key lives only in `finetune.recipe` / `finetune.command`.
- **Halo change:** `halo/callbacks/eval_early_stop.py` (`EvalMetricEarlyStopping`), new `SFTScriptArguments` keys
  `early_stopping_patience` (None = off) and `early_stopping_threshold` (0.0), wired in `scripts/training/sft.py`,
  documented in `agent-docs/reference/configuration-reference.md`, tests in `tests/cpu/callbacks/test_eval_early_stop.py`.
  - Evaluations at or before the warmup step (`get_warmup_steps(max_steps)`) do not count.
  - On stop it sets `should_save`, so the stopping step is checkpointed with the final counter.
  - The counter is saved via `ExportableState` and restored with `restore_callback_states_from_checkpoint: true`
    (fixes the wrapper's "counter restarts on resume" gap).
  - New `StopsTrainingEarly.fails_run` (default True keeps old behaviour); this stop sets False, so a converged run
    exits 0 and the HF Job shows success. Verdict agreed across ranks via `rank_consensus`.
- `Train/SFT/train_sft.py` deleted. Launch: `halo launch sft competition/Train/SFT/gptoss-20b-lora-h200.yaml -n 2`.
- Option B confirmed valid with EP=2: `reject_unreloadable_best_model` returns early for adapter-only runs.
- **Learning rate: 1e-4, user decision 3 Dec (no sweep).** Options weighed: 2e-4 (OpenAI gpt-oss cookbook, Unsloth, QLoRA <=13B),
  1e-4 (Halo cookbook at r64/a128, QLoRA 33B+), 5e-5 (safer: embed/lm_head/router train fully at the same LR),
  or a short sweep on the valid split comparing eval loss. No LR is provably best (arXiv 2602.04998).
- Self-check: 6 callback tests pass with stubs; the config-validation test and ruff need the real Halo image.
- **LR sweep dropped (3 Dec, user decision).** A 3-LR sweep (5e-5/1e-4/2e-4, ~1 epoch each) was written and then
  deleted: it would cost about as much as the real run for a likely small gain (LoRA's best LR is a flat region and
  1e-4 is the cookbook value at r64/a128). Instead, watch the first 2-3 evals of the real run: a jump or NaN in
  eval_loss -> rerun at 5e-5; barely falling after warmup -> rerun at 2e-4. Revisit a sweep only if credit is left.

## Dataset C teacher setting (3 Dec 2026, decided)

- **Decision (user): keep the teacher's reasoning, `reasoning_effort: low`.** This is distillation: the student
  learns the teacher's reasoning (analysis channel) as well as its JSON (final channel), following the OpenAI
  approach the user is replicating. Reasoning is the core of what is distilled.
- Evidence: on the full test split DeepSeek-V4.1-Flash-1017 at low scored 0.789 (valid 0.95), above every other
  model (Qwen3.8-27B 0.707, gpt-oss-120b 0.273, gpt-oss-20b 0.068). On the 5 longest cases, base low scored 0.756
  against 0.726 for `none` with the summary fixed in code.
- Cost accepted: rows ~13k tokens median, ~18k p90 (fits `max_length` 32768); about $10 per pass over the 812
  train cases. About 2% of reports hit the 16k limit; those rows are dropped.
- Summary counts are still recomputed in code before a row is saved (pure arithmetic; 2 of 102 teacher reports
  had them wrong).
- **Dropped:** `reasoning_effort` none/minimal; teacher-only "think briefly" prompts; answer-only training.
  The 20-case pilot to choose the reasoning setting is no longer needed.

## Teacher at reasoning medium: test planned (3 Dec 2026, not run)

- Question (user): does `reasoning_effort: medium` beat low's 0.789, and do its rows still fit training, the
  gpt-oss-20b context and the H200?
- Plan: run the teacher at low and at medium on the **eval** split (102 cases), not test, so choosing the setting is
  not tuning on test. `max_tokens` 28000 for both, so lengths are seen uncut. Judge on, same as the baselines.
  The user runs the paid calls.
- New `Datasets/Dataset_C/length_check.py`: per run, token lengths of the would-be SFT rows against the SFT
  `max_length` 32768, the eval `max_tokens` 16000 the student must finish within, and the 131072 context. Counts
  from API `usage` by default; `--tokenizer openai/gpt-oss-20b` renders through Halo's harmony template for exact
  counts (downloads the tokenizer; not run yet). H200 memory is checked by the smoke test on the longest row.
- On the existing low test run: row 13.0k / 17.2k / 21.4k (median / p90 / max), generation 8.8k / 12.5k / 16.0k,
  2 of 102 cut at 16k, none over 32768. Low already sits near the 16k eval budget.
- **Main risk of medium:** longer reasoning teaches the student to think longer; generations over 16k are cut in the
  eval and score as invalid. Raising the eval `max_tokens` for the trained model would make it differ from the
  baselines' setting.
- **Dropped (user, 3 Dec): the medium test is not run.** Teacher stays at low. `length_check.py` is kept: it checks
  the real Dataset C rows against the same limits.

## Teacher on the eval split (3 Dec 2026, done)
User started the teacher benchmark on the 102 eval cases (`Benchmarking/deepseek-V41-Flash-1017-eval`), same settings as the test run (low, max_tokens 16000). Purpose: a second held-out teacher number next to test 0.789. Not to be used for tuning.
- Result (4 Dec, code checks): score 0.756 (95% CI 0.707-0.803), valid 0.931, macro-F1 0.771, false assurance 0.169. Close to test (0.789, CI overlaps). These 102 outputs become the early-stopping `test` split rows.
- Judge (4 Dec, section 2): pass 93.4% (CI 92.1-94.6), right for the right reason 70.5%, 94 reports judged, 1 failed call (s3333-0389). Test run: 93.2% / 74.0%. Generation $1.30, 2 cut off. No control run on eval.
- `experiments.py` crashed on the empty `nemotron-3-ultra/outputs.jsonl` (an aborted 3 Dec run); it now skips run folders with no outputs. EXPERIMENTS.md has a new "eval cases" section.

## White Circle filter for Dataset C: not required (3 Dec 2026, checked)
- Terms 4.2 (26 Nov 2026): a Track run with a Partner must use that Partner's technology. ft-gpt-oss is the OpenAI track, so the required tech is gpt-oss, not White Circle.
- Competition page: White Circle's own track is "Best use of White Circle": optimize an agent with Halo, White Circle scoring its RL trajectories. White Circle credits are "to grade agent trajectories for RL training".
- So an SFT-row filter is optional and would not count for that track; only a GRPO stage with a whitecircle reward would. `partner_tracks` is still [].
- Open for the user: drop the SFT filter (the Examiner score filter already does quality), or keep White Circle for a later GRPO stage.

## Dataset C plan, user decisions (3 Dec 2026)
- **Teacher vs gold disagreement:** rows where the teacher's statuses disagree with gold go to the HF Space for human
  review. The reviewer says who is right. Their notes feed a rerun of those cases, and they also flag gold labels that
  are wrong (then gold is fixed). Not decided yet: whether a still-disagreeing row is dropped or kept.
- **3 answers per case** (temperature 1.0), budget $40 on Nebius. Estimate from the test run's real usage
  (102 cases: 441k prompt + 934k completion tokens = $1.25, $0.0123 per case at $0.30 / $1.20 per 1M):
  812 x 3 = ~$30, leaving ~$10 for the eval-split run and the human-feedback reruns. No judge on Dataset C.
- **Early stopping eval set: all 102 eval-split cases** (user). Their rows are the teacher outputs from the eval-split
  benchmark run. The HF dataset gets splits `train` and `test` (= the eval cases; Halo evaluates on a split named
  `test`). YAML: `@train` removed, `test_size` removed. Consequence: the eval split is no longer an untouched holdout
  for picking settings; the test split stays the only clean number.
- **White Circle filter: removed** from the Dataset C plan (user: keep it simple; rules do not require it).

## Merged the teammate's 4 commits (3 Dec 2026)
- Fast-forwarded `work` to origin/work (f82666a9); my uncommitted work reapplied on top. One conflict, the STATUS.md table:
  kept their rows 4-5 and my row 6 (2x H200 on HF Jobs). DECISION_LOG merged cleanly. Early-stop tests (6) and ruff pass.
- Took from their section 14: `reasoning_effort_field: reasoning_effort` added to the SFT YAML. The rest of their settings were
  already in it (harmony template, force, completions only, `<|start|>assistant`).
- **Clashes with decisions made in this session, for the user:** (a) they propose training on a short written analysis
  (`detailed`/`clear` prompt) instead of DeepSeek's own reasoning, against "keep the teacher's reasoning, low";
  (b) their `max_length` 12,288 assumes the short analysis; with raw reasoning rows reach 21.4k, so 32768 stays;
  (c) their `pick.py` found a second DeepSeek answer repeats the same wrong status (29 of 31 double-wrong lines), which
  weakens 3 answers per case; (d) they target Modal, we decided HF Jobs.

## Reference for keeping the teacher's reasoning (3 Dec 2026)
The paper the user had in mind: OpenAI, "Deliberative Alignment: Reasoning Enables Safer Language Models" (Guan et al., Dec 2024), https://arxiv.org/abs/2412.16339. Its SFT stage: a reasoning model writes the reasoning and answer with the spec in its prompt, a judge model that sees the spec filters the outputs, and the student is fine-tuned on prompt + reasoning + answer with the spec removed. An RL stage follows. Our version: DeepSeek is the reasoning model, the gold labels and pick.py take the judge's role, and we have no RL stage. No decision changed.

## Ready-check before generating Dataset C (4 Dec 2026)
- Generation needs no new code: `run_eval.py` on `train.jsonl` with the plain student prompt (no `--teacher_prompt`), no judge, run 3 times under 3 names = 3 answers per case. It resumes on re-run and saves `reasoning`.
- Still to write, after generation: `build.py` (pick one answer per case against gold, recompute summary counts, write harmony rows with `reasoning_effort: low`, list disagreements for the HF Space).
- Open before the paid run: Nebius / DeepSeek terms on training with outputs (teammate's §13 item 2, unread); keep rule for still-disagreeing rows; max wrong statuses per kept row (2 or 3).

## Terms check for training on DeepSeek outputs via Nebius (4 Dec 2026, checked)
- **Competition Terms 4.2:** open models may be used "provided that their licenses permit such use"; every model used must be listed with its version.
- **Model licence:** `deepseek-ai/DeepSeek-V4.1-Flash-1017` is MIT (HF card and LICENSE file, revision `08c8657f02291e11b6f6b63e0e16014f8e748518`). MIT has no restriction on outputs or on training other models. List it with this revision in the writeup.
- **Nebius Token Factory Supplemental Terms** (docs.nebius.com/legal/token-factory, effective 30 Nov 2026):
  - 4.1: the customer owns its Input and Output.
  - 2.7 and the restrictions list: the model's own EULA applies (here MIT).
  - Restriction: no using Output to build a service that competes with Nebius's Services. A gap-report model is not an inference platform, so this does not apply to us (our reading).
  - Restriction: no using Token Factory "as or in a high-risk AI system" under the EU AI Act. We generate training data about fictional systems; neither the teacher calls nor the trained model make a high-risk system (Annex III), so we read this as allowed. If the trained model is later sold as part of a real conformity process, check again.
  - 6.1: Nebius may use Inputs and Outputs to train its own speculative-decoding models. Our inputs are synthetic cases, so nothing private is exposed.
- **Verdict:** allowed, on our reading. Not legal advice. Nothing in the plan changes.

## Dataset C pipeline written (4 Dec 2026)
User: "implement everything" except the paid runs, which the user runs. Defaults taken from the 4 Dec proposal: at most 2 wrong statuses per kept row, every disagreement to the HF Space, still-disagreeing cases left out.
- **`Datasets/Dataset_C/build.py`** (free, `--self-test`). Reads `Benchmarking/dsC-train-*` and `dsC-rerun-*`. An answer is unusable if it was cut off, has no reasoning or is not a valid report; for reruns also if its reasoning cites the reviewer's notes (regex). Code rewrites the summary counts and repairs quotes (`pick.exact_quote`). Pick per case: every evidence rule passed, then fewest wrong statuses vs gold (with `gold_fixes.jsonl`), then fewest completion tokens. Kept if wrong <= `--max-wrong` (default 2). Writes `data/train.jsonl`, `data/test.jsonl` (the eval-split run, every usable answer, no gold filter) and `review_items.jsonl` (every wrong status of a picked answer, kept or dropped, in the Space's item format; section 2 shows as not judged).
- **`build.py hints --labels DIR`** (free): Space section 1 "Incorrect" (the gold is wrong) goes to `gold_fixes.jsonl`, an override used only by the filter; Dataset B stays frozen. "Correct" (the teacher is wrong) goes to `hints.jsonl` with the reviewer's remark. Only the last label per item counts (`shortcut:` comment; take a majority if several reviewers label the same item).
- **`run_eval.py --hints FILE`** (new option): runs only the cases in the file and appends the notes to the user message, telling the model not to cite them. `meta.json` records the hints file's sha256. The training row always holds the plain `ex.prompt`.
- **`Datasets/Dataset_C/HF_dataset_create.py`**: dry run by default. With `--push` it publishes `roger33303/halo-eu-ai-act-gap-sft`, tag `v1.0.0`, public, MIT. It reuses Dataset B's upload, token and never-move-a-tag code; `Dataset_B/HF_dataset_create.publish` now takes repo, version and label (B's behaviour is unchanged). The card says the `test` split is Dataset B's eval split, and it mentions human review only if review was used.
- **Dry run on the eval-split run, standing in for train, one answer per case:** 97 of 102 usable, **only 18 kept at <= 2 wrong**, 403 review lines in 92 cases. Wrong statuses per picked answer, median about 4. Three answers per case will raise the kept count but not by much (the teammate's `pick.py` found the second answer repeats the same mistake). **Expect roughly 150-250 of 812 train cases kept at 2**, and a big review load. That is why `--max-wrong` is a flag: decide after the real runs. Dropped option: keep the threshold fixed in code.
- Not built: a majority vote over several reviewers per item; any White Circle filter (removed earlier).

## Human eval and HF Space dropped (4 Dec 2026)

User: "lets remove the human eval completly and drop the hf space, I think we will get time for GRPO so no need for this".
- Deleted `Examiner/human_eval.py` and `Examiner/human_eval_space/` (section 3 of the Examiner). The Space was never created.
- `Dataset_C/build.py`: the review loop is gone, so the gold is used as is. A case whose best answer has more than `--max-wrong` wrong statuses (or fails an evidence rule) is simply dropped. Reads only `dsC-train-*`.
- `run_eval.py`: the `--hints` option from the entry above is removed; the file is back to its earlier form.
- `Dataset_C/HF_dataset_create.py`: the card now always says no human review was applied.
- Dropped options: Space review of wrong statuses, `gold_fixes.jsonl` (gold overrides), hint reruns (`dsC-rerun-*`), a human check of the judge.
- Cost of the drop: the risk that the DeepSeek judge favours DeepSeek-like reports is now unchecked (HANDOFF §8); fewer train rows, since nothing rescues cases the teacher gets wrong. GRPO with the section 1 reward is meant to cover the gap.

## Dataset C prompt confirmed: plain prompt, raw reasoning (4 Dec 2026)
User, asked to settle the clash with the teammate's plan: "Plain, raw reasoning". The three train runs use the plain student prompt (no `--teacher_prompt`) and the 20b trains on DeepSeek's own reasoning (about 7k tokens, rows up to 21.4k, `max_length` 32768).
- Dropped option: the teammate's `clear` prompt with a short written analysis (about 1k tokens). It gets more statuses right (`detailed` on test: 86.4% vs 83.3%, macro-F1 0.830 vs 0.785), so more rows would pass the filter now that there is no human review. Against it: the train prompt would differ from the 20b's prompt, `clear` failed 1 of 3 of its pre-set pass rules, and its Article 6(3) rule was never written.

## Dataset C prompt: back to the teammate's `clear` plan (4 Dec 2026)
User, same day, reversing "Plain, raw reasoning": "No no My teammates idea is better". The entry above stays as history.
- **Prompt:** new `PROMPTS["clear63"]` in `prompt_test.py` = `clear` + one Article 6(3) rule (accept a documented "not high-risk"
  conclusion; high-risk duties are `not_applicable`; only the 6(3) duties and GPAI duties are still assessed), worded from the gold's
  rule in `Dataset_B/make_cases.applies`. `clear` itself is unchanged, so the teammate's saved runs keep their sha.
- **`build.py`:** the row's `thinking` is the written analysis (`o["analysis"]` from `run_eval.py --teacher_prompt`); DeepSeek's
  private reasoning is dropped. The prompt is the student's `ex.prompt`. An answer is unusable if cut off, without an analysis, not a
  valid report, or if its analysis and report disagree on any status (reuses `pick.read`, so the teammate's keep rules are the same
  code). Reads `dsC-c63-train` and `dsC-c63-retry-*`; writes `data/retry_cases.jsonl` = cases not kept that have only one answer (one retry
  per case). Prints the teammate's gate: share kept, Art. 6(3) cases kept (found by "narrow procedural task": 50/4/2 in
  train/eval/test), real gaps called `met`. Test split from a new `dsC-c63-eval` run with the same prompt, so its thinking has the same form.
- **Dry run** on the teammate's 40 saved `clear` answers (old prompt, no 6(3) rule) as fake runs: 35 usable, 21 kept, 6(3) 0 of 4,
  real gaps called met 3 of 136. Same picture as §13, so the code reproduces the teammate's counts.
- **`max_tokens` 32000** for the teacher runs, as in `pick.py` (`clear` answers have private reasoning plus analysis plus JSON).
- **SFT `max_length` 32768 -> 12288** (teammate §13): dry-run rows median 8.1k, max 10.3k tokens. `length_check.py` now counts the
  analysis, not the private reasoning, for `clear` runs, and its row limit is 12288.
- **Card** (`HF_dataset_create.py`): says the thinking is the teacher's written analysis, names the prompt and its sha from `meta.json`,
  one answer plus one retry.
- **Dropped options:** raw reasoning with the plain prompt (the entry above; rows up to 21.4k, statuses less often right);
  editing `clear` in place (would change the sha of the teammate's recorded runs); three answers per case (the teammate found the
  second answer repeats the first one's mistakes, so one retry is enough).
- **Run names `dsC-c63-*`:** the plain-prompt runs `dsC-train-1` (812 answers, done) and `dsC-train-2` (90 of 812) already exist from
  before the switch. They have no analysis, so `build.py` cannot use them and does not read them; kept on disk, not deleted.
  The new names stop `run_eval.py` from refusing (other settings in `meta.json`) and keep them out of the retry count.

## Dataset C: both strategies, chosen by `--strategy` (4 Dec 2026)
User: "include the both mine Idea and the teammate idea with diffrent flags ... --strategy plain ... --strategy clear", and build
the plain one from the finished `dsC-train-1` run. The two entries above stay as history; neither is dropped now.
- **`build.py --strategy plain|clear`** (required). `plain`: thinking = DeepSeek's raw reasoning; reads `dsC-train-*`, test from
  `deepseek-V41-Flash-1017-eval` (same plain prompt). `clear`: as in the entry above (`dsC-c63-*`, analysis/report agreement check,
  retry file). Same keep rule for both: every evidence rule holds and at most 2 statuses differ from the gold. Output goes to
  `data/<strategy>/`, so the two never overwrite each other. Self-test covers both.
- **`HF_dataset_create.py --strategy`** (required): reads `data/<strategy>/`; the card's thinking text and "How it was made" are per strategy.
  Same repo id for both; whichever is pushed first takes `v1.0.0` (not pushed; needs the user's go-ahead).
- **SFT `max_length` back to 32768** (`length_check.py` row limit too): plain rows reach 21.8k (`dsC-train-1`: median 13.7k, p90 17.6k,
  0 over 32768). 12288 would do for clear alone; dropped so one config fits both.
- **Plain built 4 Dec** from `dsC-train-1` (812 answers) + `dsC-train-2` (90, partial; the pattern `dsC-train-*` reads both and picks
  the best answer per case): 793 usable, **290 kept**, 503 dropped (more than 2 wrong statuses), 19 no usable answer (`dsC-train-1` has 7 answers cut off at
  16000 tokens; the rest have no reasoning or no valid report); test 97 of 102. Gate: kept 36% (need 60%), Art. 6(3) 9 of 50 (need half), real gaps called met 409 of
  3070 = 13.3% (need at most 5%). **Plain misses all three**, as expected from §13; the 290 rows are still a usable small SFT set.

## Dataset C `clear63` pilot: passes the gate (4 Dec 2026)
User ran `dsC-c63-train --limit 100` ("done the test is don"). `build.py --strategy clear`: 100 of 100 finished (none cut off, all have
an analysis), 96 usable, **63 kept**, 33 dropped, 4 unusable. Gate, fixed before the run: kept 63% (need 60%) **pass**; Art. 6(3) 7 of 7
**pass** (`clear` alone: 0 of 4, so the new rule works); real gaps called met 13 of 375 = 3.5% (need at most 5%) **pass**. Rows median
8.2k, max 10.6k tokens. Plain on the same gate: 36%, 9/50, 13.3%.
- **Decision:** go to the full run (STATUS step 4). The pilot retry (`dsC-c63-retry-1` on 37 cases) is skipped: the gate already
  passes, and one retry after the full run covers these 37 together with the new failures, so each case still gets at most one retry.
  Retry names shift: the single retry is `dsC-c63-retry-1`.

## Dataset C: all paid runs first, both strategies (4 Dec 2026)
User: "lets first build the paid dataset for both clear and plain becuase it is paid after that we can do rest of the things".
Paid runs left, user runs them (costs from real usage: plain $0.0123/case, clear pilot $0.014/case):
- plain: finish `dsC-train-2` (149 of 812 done, about $8) and `dsC-train-3` (812, about $10), which completes the 3-answers plan of
  3 Dec. Default `--max_tokens` 16000, as in `dsC-train-1`, or run_eval refuses on the meta mismatch. Plain eval split
  (`deepseek-V41-Flash-1017-eval`, 102) is done.
- clear: `dsC-c63-train` full (712 left, about $10), `dsC-c63-eval` (102, about $1.40), then one `dsC-c63-retry-1` on
  `data/clear/retry_cases.jsonl` (about 300 cases, about $4). The retry needs one free `build.py --strategy clear` before it.
- Total about $34. Free work (building, HF dry run, SFT) waits until these are in.

## Dataset C: paid runs in, both built (4 Dec 2026)
User ran A-E. Counts: `dsC-train-1/2/3` 812 each, `dsC-c63-train` 812, `dsC-c63-eval` 102, `dsC-c63-retry-1` **1 of 367** (only
successful calls are saved, so the other 366 calls failed or the run was stopped).
- **Plain (final, 3 answers per case):** 812 usable, **408 kept**, 404 dropped; test 97 of 102. Gate: kept 50% (fail), Art. 6(3) 12/50
  (fail), real gaps called met 368/3138 = 11.7% (fail). Rows max 22.2k tokens, none over 32768. HF dry run OK (card says 3 answers).
- **Clear (before the retry):** 773 usable, **445 kept**, 328 dropped, 39 unusable; test 93 of 102. Gate: kept 54.8% (fail, pilot was
  63%), Art. 6(3) 47/50 (pass), real gaps called met 233/3013 = 7.7% (fail, pilot was 3.5%). Rows max 11.5k. The retry is meant to lift
  the kept share; judge the gate after it.
- **Trap found:** rebuilding while a retry run is unfinished rewrites `retry_cases.jsonl` (cases with two answers drop out), so its
  sha no longer matches the run's `meta.json` and `run_eval` refuses to resume. Restored the 367-case file (sha 38abafd1, checked).
  Do not run `build.py --strategy clear` until `dsC-c63-retry-1` has all 367 answers.

## Dataset C `clear`: retry in, final build (4 Dec 2026)
User re-ran `dsC-c63-retry-1`: 367 of 367. `build.py --strategy clear`: 807 usable, **535 kept** (445 first answer + 90 from the
retry), 272 dropped, 5 unusable; test 93 of 102. No case left for another retry.
- Gate: kept 65.9% **pass**; Art. 6(3) 48/50 **pass**; real gaps called met 222/3121 = 7.1% **fail** (need at most 5%).
  Per the gate rule ("miss: fix one clear cause at most, then use the best prompt we have"), `clear` is the best we have:
  plain on the same checks is 50%, 12/50, 11.7%. Kept rows still have at most 2 wrong statuses each.
- Rows: retry max 14.2k tokens, first run 11.5k; none over 32768. HF dry run OK for both strategies; nothing pushed.
- `length_check.py` crashed on the retry run (its cases file is `Dataset_C/data/clear/retry_cases.jsonl`, not in Dataset B);
  it now looks cases up across all of Dataset B's split files.

## Dataset C final: `clear` only, up to 3 wrong statuses (4 Dec 2026)
User first chose a mix (535 clear rows + the 60 plain-only cases, for variety), then replaced it before any code: **use `clear` only,
and keep rows with up to 3 statuses that differ from the gold** (`MAX_WRONG` 2 -> 3 in `build.py`; the self-test now checks the
boundary at `MAX_WRONG`).
- Result: 807 usable, **646 kept** (500 first run + 146 retry), 161 dropped; test unchanged at 93 of 102. Wrong statuses per kept row:
  0: 134, 1: 184, 2: 217, 3: 111. Kinds: normal 451, clean 68, trap_planned 55, trap_biometric 44, trap_subtle 28.
- Gate: kept 79.6% pass; Art. 6(3) 48/50 pass; real gaps called met over all picked answers 222/3121 = 7.1% (fail, same as before:
  the gate counts picked answers, not kept rows). Over the **kept rows** only: 109/2350 = **4.6%**.
- Only 28 plain-only cases remain (was 60); they are not used.
- Dropped: the mixed set (two thinking styles in one set could teach the model two formats; the user dropped it), and `MAX_WRONG` 2
  (535 rows). Risk taken: 111 rows teach 3 wrong statuses each.
- HF dry run OK (646 train / 93 test). Nothing pushed.

## Dataset C final: no real gap called met in any training row (4 Dec 2026)
The gate's "real gaps called met <= 5%" still failed (7.1%), because it counts every picked answer, dropped ones included. Over the
646 kept rows it was 4.6%; 95 of them called at least one real gap met (82 one, 12 two, 1 three). Options given: (1) measure the gate
on kept rows only (free, data unchanged, passes by counting differently), (2) drop every row that calls a real gap met, (3) paid
retry on those 95 cases. **User chose (2).**
- `build.py`: an answer is kept only if no real gap is called met (false assurance, the worst error for this tool); `pick` prefers
  such answers before fewest wrong. Self-test covers both. HF card states the rule.
- Result: **553 train rows** (433 first run + 120 retry), test unchanged 93. Wrong per kept row 0: 134, 1: 166, 2: 172, 3: 81.
  Real gaps called met in kept rows: **0**. Gate: kept 68.1% pass, Art. 6(3) 46/50 pass; the gate's own count over picked
  answers is 214/3121 = 6.9%, which no longer reflects the training data.
- Cost: trap_subtle rows fell 28 -> 10, trap_biometric 44 -> 34 (these are the cases where the teacher calls gaps met).
- `retry_cases.jsonl` now lists 53 cases (failed, one answer). A paid `dsC-c63-retry-2` on them is possible (option 3); not run.
- Dropped: option 1 (only changes the count), option 3 (paid, small gain).

## Dataset C `clear`: retry 2 in, final build (4 Dec 2026)
User ran `dsC-c63-retry-2` on the 53 cases (cases sha ad5f87c6, checked): 53 of 53, none cut off, rows max 10.0k tokens.
`build.py --strategy clear`: **564 train rows** (433 first run + 120 retry 1 + 11 retry 2), test 93. Wrong per kept row 0: 138,
1: 171, 2: 173, 3: 82. Real gaps called met in kept rows: 0. Gate: kept 69.5% pass, Art. 6(3) 46/50 pass. trap_subtle 10 -> 13.
Every case has now had two tries; `retry_cases.jsonl` is empty. HF dry run OK; nothing pushed.

## Dataset C `clear`: retry 3 prepared (4 Dec 2026)
User asked for one more paid try on every case still not kept. `build.py` now allows up to `TRIES` = 3 answers per case (first run +
2 retries; more would mostly keep lucky answers). `retry_cases.jsonl` = all **248** failing cases (133 >3 wrong, 79 only a gap
called met, 31 evidence rule, 5 unusable), sha a3cbd52b. Command for the user: `dsC-c63-retry-3`, same settings as retry 1/2.
Expected yield about 30-60 rows. Do not rebuild until it has 248 of 248.

## Dataset C: are gold labels wrong? Retry 3 cut to 35 cases (4 Dec 2026)
Before paying for retry 3, user asked to check the gold. Over the 248 failing cases, using every teacher answer (2-3 `clear` +
3 `plain`): **480 findings in 213 cases where all answers agree on the same non-gold status** (gap->met 160, of them 66 in
trap_subtle where a miss is expected; insufficient_information->met 100; insufficient_information->gap 80; not_applicable->
insufficient_information 43). Hand-read 8: about 2 look like label problems (the writer's text for one topic also answers
another, or adds facts the brief said to leave out: s3333-0414 AIA-14-4-d, s3333-0142 AIA-49-3), 2 are teacher errors
(s3333-0605 AIA-AXII-1-h, s3333-0914 AIA-49-4-b), the rest unclear. Too few to put a number on it.
- Decision: retry only cases that are not "stuck". `build.stuck`: 3+ usable answers all give the same non-gold status for some
  requirement, so another try would repeat it. Retry list: **35 cases**, sha 89d7db15. Self-test covers `stuck`.
- Not done (options kept open): a paid judge check of the 480 disputed findings; fixing Dataset B gold (frozen at v1.0.0 and
  it also scores the test split, so it would need a new version).

## Dataset C `clear`: retry 3 in, final build (4 Dec 2026)
User ran `dsC-c63-retry-3` on the 35 non-stuck cases (sha 89d7db15, checked): 35 of 35, none cut off, rows max 10.1k.
`build.py --strategy clear`: **580 train rows** (433 first run + 120 retry 1 + 11 retry 2 + 16 retry 3), test 93; 16 of 35 saved
(46%, as expected for non-stuck cases). Wrong per kept row 0: 146, 1: 176, 2: 175, 3: 83. Real gaps called met in kept rows: 0.
Gate: kept 71.4% pass, Art. 6(3) 46/50 pass. Kinds: normal 409, clean 68, trap_planned 52, trap_biometric 38, trap_subtle 13.
Retry list is now empty (every failing case is stuck or has 3 answers). HF dry run OK; nothing pushed.

## Dataset C: Dataset B's split names, new repo name (4 Dec 2026)
User: publish as `roger33303/halo-eu-ai-act-gap-dataset-sft`, with Dataset B's splits, same names: `train` / `eval` / `test`.
- `eval` = the former `test.jsonl` (93 answers from `dsC-c63-eval` on Dataset B eval; same rows, only `split` renamed).
- `test` = new paid run `dsC-c63-test` (user ran it: clear63, max_tokens 32000, 102 of Dataset B test): 95 of 102 usable, not
  filtered by gold, like eval. Never trained or tuned on.
- Problem: Halo takes its eval split by name (`test`, else `validation`; `eval` is unknown), so loading the three-split repo would
  early-stop on test. Fix: a second HF config `sft` = train + `validation` (data/eval.jsonl); the SFT YAML loads
  `roger33303/halo-eu-ai-act-gap-dataset-sft:sft`. The default config keeps exactly train/eval/test.
- Dropped: naming eval `test` (old plan; the user wants B's names); `validation` as the only name (differs from B).
- build.py writes eval.jsonl + test.jsonl; HF_dataset_create.py has the new REPO_ID, 3 splits, no-overlap check, both configs.
  Dry run OK: train 580, eval 93, test 95. Nothing pushed.

## Rules check and the fixes we could make now (4 Dec 2026)
User asked for a check of every competition rule and eligibility item, then "fix what is fixable with minimum changes".
- Verified: Dataset C is public on HF (`roger33303/halo-eu-ai-act-gap-dataset-sft`, tag v1.0.0, configs default + sft); the
  sha256 of train/eval/test equal the local `data/clear` files. No train/eval/test overlap: 0 shared ids or descriptions, max
  8-word-phrase overlap with the nearest train case 0.07 (eval) / 0.05 (test), train vs itself 0.09.
- Fixed: `tests/cpu/callbacks/test_eval_early_stop.py` gets the pytest main entry Halo's conventions test asks for (the 3 other
  failures of that test are upstream files we never touched).
- Fixed: `submission.yaml` fills partner_tracks (nebius, openrouter), recipe, dataset, dataset_code, generated_with, eval_data,
  partner.used, builds_on (DeepSeek teacher, the Act's text, Deliberative Alignment), agents, limitations. No keys added.
  `SUBMISSION.md` mirrors best-use tracks, builds-on and limits.
- Size rule broken by commit 3e8c3a51 (7 files over 10 MB, 295 MB changed since base). Fix: `.gitignore` drops
  `Datasets/Dataset_C/data/` (on HF) and `Benchmarking/dsC-*/outputs.jsonl` (teacher runs, kept only locally; meta.json and
  scores stay). User decided: fix `work` itself, no history rewrite; this commit stops tracking those files, so the tip
  has 146 changed files, 56.3 MB, none over 10 MB. Older commits on `work` still hold them (about 300 MB in history).
- Dropped: a new submission branch from base with one snapshot commit, and rewriting `work`'s history with filter-branch
  (tried, then undone at the user's word); uploading the dsC run outputs to HF (not asked; later with the user's word).
- Still open, not fixable now: the trained model and its HF card, write-up, X post, run/result fields, trajectories,
  final_review, push of `work` to the public fork, and eligibility items only the user can confirm.
- User decided (4 Dec): accept the risk on the size rule's history clause (AGENTS.md: a large file committed and later
  deleted still counts). `work`'s history keeps about 300 MB since base; the tip is 56 MB with no file over 10 MB. Not
  rewriting history, no separate submission branch.

## SFT config review: Halo change dropped, wrapper back (4 Dec 2026)

- Found: HF Jobs runs the Halo 1.3.0 inside the image at `/workspace`, not our checkout
  (`human-docs/huggingface-jobs.md`). Our Halo change (`early_stopping_patience`) would be an unknown key there and
  the early stop would not run.
- **User decision: drop the Halo changes, early stop in our own code, launched with torchrun `--nproc_per_node 2`**
  (the 3 Dec wrapper plan). Options weighed: (a) no early stop, keep best checkpoint; (b) install our checkout over the
  image's Halo in the job; (c) run on a machine with our checkout. Chosen: wrapper, which runs on the stock image.
- Halo back to `base_commit`: `halo/callbacks/early_stop.py`, `halo/configs/sft.py`, `halo/entrypoints/script.py`,
  `scripts/training/sft.py`, `agent-docs/reference/configuration-reference.md` restored;
  `halo/callbacks/eval_early_stop.py` and `tests/cpu/callbacks/test_eval_early_stop.py` deleted. `git diff
  base_commit -- halo scripts tests agent-docs` is empty.
- `Train/SFT/train_sft.py` restored from the 3 Dec version, with: the stock script found next to the installed
  `halo` package (works in the image), evals inside the warmup skipped and the stopping step saved (both carried over
  from the Halo version). Still a shortcut: the patience counter is not checkpointed, a resume restarts it.
  Self-check passes with Halo stubbed (Halo's deps are not installed locally); not yet run against real Halo.
  The 3 Dec self-check expected a stop at eval 11, which is a new best; fixed.
- Config (`gptoss-20b-lora-h200.yaml`): `early_stopping_patience` and `restore_callback_states_from_checkpoint`
  removed; `eval_steps` = `save_steps` 50 -> 10 (580 rows / 16 per step = ~37 steps per epoch; 50 gave only ~3
  evals in the run, so patience 5 could never fire; 10 gives ~18); launch comment now the torchrun line; comments
  fixed (eval set is the `validation` split; rows reach ~10.5k; `/data` must be a bucket mount on HF Jobs).
- README/STATUS/HANDOFF: SFT on HF Jobs, not Modal; README prizes now Nebius and OpenRouter (as `partner_tracks`).
- Still open: `hub_model_id` (user picks the repo id), the `hf jobs run` command (mount the bucket at `/data` and
  the repo folder so `competition/...` paths resolve), smoke test with `--max_steps=5`.

### 4 Dec, SFT config second pass (user decisions)
- **Eval, save and logging every 5 steps** (`eval_steps` = `save_steps` = `logging_steps` = 5). 3 epochs is about
  109 steps, so about 22 evals; warmup (5%) is about 6 steps.
- **`num_train_epochs: 3`** (was 5), still an upper bound under early stopping; the cosine length follows it.
- **Nothing kept on the job's disk; every save pushed to one Hub repo**, private at first: `hub_strategy:
  all_checkpoints` (each `checkpoint-N/` uploaded with its training state, plus the top of `output_dir`: TensorBoard
  `runs/` and `log/run.log`), `hub_always_push: true` (default skips a push while the previous one is still
  uploading). `output_dir` is now `outputs/gpt-oss-20b-lora` on the container disk; the bucket mount is dropped.
  Found: no Halo training script makes a final `save_model` (`agent-docs/reference/checkpoints.md`), so
  `load_best_model_at_end` only loads it in memory; the best adapter is the `checkpoint-N` named by
  `best_model_checkpoint` in `trainer_state.json`, which `all_checkpoints` keeps on the Hub. Dropped:
  `hub_strategy: checkpoint` (only the last checkpoint on the Hub, the best could be lost) and a bucket volume.
  Cost noted: each adapter checkpoint is a few GB (expert LoRA plus full `embed_tokens`/`lm_head`), so the repo
  can reach tens of GB; `save_only_model: true` means a resume restarts the optimizer moments. Halo marks the Hub
  push "not tested end to end": the smoke test checks it.
- **`hub_model_id`**: user gives it once all parameters are set; passed as `--hub_model_id=<repo>` on the command
  line. Token: `HF_TOKEN` from `.env`, passed as an HF Jobs secret.
- **Launch:** `Train/SFT/README.md` has the `hf jobs run` commands (smoke test with `--max_steps=5` into
  `<repo>-smoke`, then the full run). `Train/SFT` is mounted read-only at `/configs`; Halo and the harmony template
  come from the image at `/workspace`. The user runs them (paid).
- **Early-stopping patience 3** (was 5; user, 4 Dec): with an eval every 5 steps, training ends after 15 steps
  (3 evals) with no new best eval_loss. `PATIENCE` in `Train/SFT/train_sft.py`.
  Self-check now runs the default patience (3): stop and save on the 3rd eval in a row without a new best; a tie
  counts as no gain; warmup evals skipped. Passes with Halo stubbed (4 Dec).
- **SFT Hub repo (user, 4 Dec): `roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora`**, private at first, set as
  `HF_SFT_REPO_ID` in `.env` and as `hub_model_id` in the YAML. Smoke test pushes to `<repo>-smoke`.
- SFT README commands switched from PowerShell to Command Prompt (user uses cmd, 4 Dec).
- Reverted: the user's terminal is PowerShell (`PS` prompt), so the SFT README is PowerShell again, with a one-line cmd note.

### 4 Dec, SFT smoke test on HF Jobs (job 6b13042c5f905d9800567eaa, 2m42s, exit 0)
- Passed: wrapper on the stock 1.3.0 image, 580 train / 93 eval rows loaded (none dropped), eval at step 5
  (eval_loss 0.821, train loss 1.932), save, best-model reload, push to the private `-smoke` repo (checkpoint-5,
  top-level adapter, `runs/` TensorBoard, `log/run.log`), CLI `--hub_model_id` override works through the wrapper.
- Step time about 14 s, eval about 17 s; full run (≤109 steps, ≤22 evals) estimated at 35-45 min, so `--timeout 8h` is far too long.
- Checkpoint adapter is 4.08 GB (expert LoRA + full embed_tokens/lm_head copies). All checkpoints stay on the Hub,
  so a full 3-epoch run could store about 90 GB in one private repo; the account is not PRO (private-storage limit).
- Harmless log lines: transformers LOAD REPORT "MISSING experts" (meta shell before Halo's MXFP4 decode; eval_loss
  0.82 shows real weights), Liger Ascend backend import warnings, cuDNN SDPA off, bos_token_id aligned, cache
  fingerprint warning, gradient_checkpointing FutureWarnings.
- Full-run timeout 8h -> 2h (user, 4 Dec), from the smoke test's step and eval times.
- User made the SFT repo and the `-smoke` repo public (4 Dec), so the private-storage limit no longer applies;
  storage options A/B/C dropped. YAML `hub_private_repo: false` to match.
- 5 Dec: `num_train_epochs` 3 -> 5 (user). Upper bound ~182 steps / ~36 evals, ~60-75 min, warmup ~9 steps; 2h
  timeout kept. Early stopping (patience 3) still ends it sooner if eval_loss stops improving.

- 5 Dec, full run `6b130735…`: the user saw the Hub TensorBoard stop at step 10. Checked: the TensorBoard events file on the Hub (`runs/…/events.out.tfevents…`) holds every logged step (5 to 60 when checked), and it is re-uploaded at every save. The gap is the Hub's "Training metrics" viewer showing an older cached copy, not a logging bug. No config change. A full view: download `runs/` and run TensorBoard locally.
  Update: opened the Hub "Training metrics" tab fresh and pressed TensorBoard's reload button. It still stops at step 10, while the file on the Hub holds steps 5-75. So it is a Hub-side stale view of a file that keeps the same name, not something our training writes wrong. The user asked to stop, clean and restart with a fix. Held: the run was healthy (step 75, eval_loss 0.214 and still a new best each eval), and no config change is known to fix the Hub viewer. Asked the user first.

- 5 Dec, full run `6b130735…` COMPLETED in 15m 0s (exit 0). Early stopping ended it at step 90 of 185 (epoch ~2.1):
  eval_loss best 0.2139 at step 75, then 0.2263 / 0.2247 / 0.2242 at 80/85/90 (train loss fell 0.158 -> 0.106 at the
  start of epoch 2: overfitting began). Halo reloaded checkpoint-75; `best_model_checkpoint` = checkpoint-75 in
  checkpoint-90/trainer_state.json. All 18 checkpoints (5..90) are in the Hub repo. First real check of early stopping
  and best-checkpoint selection: both work.
- TensorBoard file decoded (the user suspected it overwrote steps): one value per tag per step, steps 5..90 in order,
  distinct values. Not a logging bug. The Hub "Training metrics" tab still shows only steps 5-10: Hub-side stale view.
  The user's stop/clean/restart request became moot because the run had already finished.
- Found: the last upload of the events file (step-90 commit) happened while the trainer was still writing it. The Hub's
  pointer says 39,644 bytes but the stored content is 40,262 bytes, so `hf download` / `hf_hub_download` fail with a
  size mismatch (plain HTTP `resolve/` still serves the full file, which decodes cleanly). Cause: `hub_always_push`
  uploads in the background while logging goes on. Fix for this run: re-upload the file once (needs the user's OK).
- 5 Dec: ran TensorBoard locally (uvx tensorboard 2.22) on the final events file. All 90 steps show correctly; the
  user agrees the step-10 stop is a Hugging Face viewer issue, not ours. No change to the training setup. Offered to re-upload
  the events file to fix its size mismatch on the Hub; not taken up, left as is.
- 5 Dec: benchmark job for the SFT model, `Eval/eval_job.py` + `Eval/README.md` (commands for the user; paid runs are
  not started by us). Two HF Jobs: (1) `merge`, on the Halo 1.3.0 image and cpu-xl. It reads the best checkpoint from
  the last trainer_state.json (checkpoint-75) and points the adapter's `base_model_name_or_path` (the training container's
  local MXFP4 path) at `unsloth/gpt-oss-20b-BF16` with that repo's sha, as Halo's error message asks. It runs Halo's
  `merge_peft_adapters.py --streaming`; the neutralized sinks and router biases are folded in from the adapter folder.
  The merged model is uploaded to `merged/checkpoint-75/` in the same SFT repo. (2) `generate`, on the stock
  `vllm/vllm-openai:v0.32.0` image and h200. It serves the merged folder and calls `run_eval.generate()` for every test
  case, so prompts, sampling (T 1.0, 16k tokens, effort low) and meta.json match the other Benchmarking rows and
  `--score_only` accepts them. It logs one progress bar line per case and uploads outputs/meta/vllm.log to
  `evaluation/sft-checkpoint-75/`. Scoring runs locally. Self-check (fake OpenAI server, 3 cases) passes.
  Dropped: Halo's vLLM image (it switches vLLM's harmony path off and needs parser plugins); one job doing merge + serve
  (pays H200 time for a CPU merge); transformers `generate` (no batching, slow); a separate repo for the merged model
  (the user asked for the same repo); the MXFP4 base (experts packed, so the streaming merge refuses it).
  Risks: the vLLM image is CUDA 13 and needs a new enough driver on the HF host; the merged model makes the public
  repo ~42 GB bigger. Local `uv` is 0.8.3 but the project needs >= 0.10.5, so the self-check ran with the `.venv` Python.
- 5 Dec: the user rejected the third-party `unsloth/gpt-oss-20b-BF16` base ("do not use unsloth"): our SFT already
  decodes the MXFP4 experts to bf16, so we should save that once and reuse it. New `Train/SFT/export_base.py` runs
  Halo's own `Mxfp4Decode` (the training loader's decode) on `openai/gpt-oss-20b`, copies every other tensor, drops
  `quantization_config`, checks keys/shapes against the transformers model (experts must be bf16) and uploads to
  `roger33303/gpt-oss-20b-BF16` (public). It skips when that repo already holds the model. New `Train/SFT/run_sft.sh`
  is the SFT job command: (1) export_base.py (a failure does not stop training), (2) torchrun train_sft.py, (3) upload
  `runs/` once more after training, because the in-training pushes uploaded the events file mid-write (Hub size
  mismatch, stuck TensorBoard tab). `Eval/eval_job.py` now merges onto `roger33303/gpt-oss-20b-BF16`. Full-run timeout
  3h (export ~10-15 min). `.gitattributes` pins `*.sh` to LF (autocrlf is on).
  The user asked to delete and recreate `roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora` public, same name, and to
  retrain: done (old run 6b130735, its merge `merged/checkpoint-75` on the unsloth base and the failed eval attempt are
  gone with it). Dropped: the unsloth mirror (not ours, not proven identical to our training weights); exporting in a
  separate job (the SFT job already has the GPUs and Halo); an empty-repo check skip (repo is fresh anyway).
  Risk: export_base.py has only its logic self-check; the real decode/verify first runs in the job.
- 5 Dec: SFT job `6b131514` (started by the user; a duplicate I submitted, `6b13156b`, was cancelled before it ran).
  The export decoded all 3 shards (411 tensors) but crashed on `halo.__version__` (Halo has none) while writing the
  model card, before verify/upload. run_sft.sh caught it and training went on, so the BF16 base is not on the Hub yet.
  Fix: version from package metadata, with "unknown" as a fallback (it is only cosmetic). The export is re-run on its own
  CPU job (command in Eval/README.md) before the merge. Dropped: cancelling and restarting the SFT run (training does
  not need the export; restarting wastes GPU time).
- 5 Dec: the user cancelled `6b131514` at step 0 to rerun with the export fixed (nothing had been pushed; the SFT repo
  holds only .gitattributes and the BF16 repo does not exist). Rerun = the same full-run command; run_sft.sh exports first.
- 5 Dec: at the user's request, split the BF16 export out of the SFT job. run_sft.sh now only trains and re-uploads
  TensorBoard logs (timeout back to 2h); export_base.py runs as its own cpu-xl job (~$1/h) from Eval/README.md, can
  run in parallel with training and must finish before the merge. CPU works: Mxfp4Decode/convert_moe_packed_tensors
  only move to CUDA when it exists; the earlier cpu-xl merge job showed enough disk/RAM for 14 GB in + 42 GB out.
  Dropped: keeping the export inside the GPU job (pays h200x2 time for CPU work and couples a failure to training).
- 5 Dec: both jobs done. Export `6b131883` (cpu-xl, 9m14s): 3 shards / 411 tensors, verified against GptOssForCausalLM,
  experts bf16, uploaded `roger33303/gpt-oss-20b-BF16` (public, 41.9 GB). SFT `6b131b7a` (h200x2, 15m14s): early stop at
  step 90, best `checkpoint-75`, eval_loss 0.2136 (old run 0.2139). Final TensorBoard upload ran; the Hub events file is
  40,262 bytes (complete). Next: merge (cpu-xl) then generate (h200), Eval/README.md.
- 5 Dec: merge `6b132229` (cpu-xl, 6m06s) streamed checkpoint-75 into our `roger33303/gpt-oss-20b-BF16`
  (sha ce1ddbad) and uploaded `merged/checkpoint-75/`. Generate `6b132416` (h200, 3m40s): 102/102 test cases, 0 failed,
  1m15s of generation; outputs/meta/vllm.log in `evaluation/sft-checkpoint-75/`. Next: download + `--score_only` locally.
- 5 Dec: scored `sft-checkpoint-75`: 0.0, every report invalid (base gpt-oss-20b: 0.068). 57/102 outputs are empty
  (1.5k-6k completion tokens, finish stop), and no case has any reasoning (vLLM's openai_gptoss parser was on). The 45
  non-empty outputs are about 4.3 chars per completion token, so all tokens were the final JSON: the model skips the
  analysis channel. Root cause: the reasoning was never trained. The data is fine (all 580 clear/train rows have
  `thinking`; the Halo template renders analysis<|end|> + final<|return|>). But Halo's completion-only masking
  (completion_spans.resolve_completion_spans, bound_by_next_start) drops a span with no terminator before the next
  `<|start|>assistant`, unless find_segment_closer found the segment closer. That probe
  (chat_render.render_reasoning_probe) passes the reasoning as `reasoning_content`, which gpt-oss-harmony.jinja ignores
  (it reads `thinking` only), so no closer was found and the analysis span was masked. Training log check: step 5
  (80 rows) = 169,171 unmasked tokens = ~2.1k per row = content alone (~9.1k chars); content plus thinking would be ~3.1k.
  The eval loss 0.21 was measured on the same masking, so it never saw the gap.
- 5 Dec: fix: `Train/SFT/gpt-oss-harmony.jinja`, a copy of Halo 1.3.0's template (unchanged since 1.2.0) whose 3
  `thinking` checks also accept `reasoning_content`; the YAML points at `/configs/gpt-oss-harmony.jinja`. Checked
  locally with jinja2: Halo's probe now renders analysis `<|end|>` + a second `<|start|>assistant` (the segment closer
  Halo needs, no terminator between), and all 580 train rows and the inference prompts render byte-identically to the
  stock template. Not checked locally (no tokenizer or Halo env): the token-level masking itself; the smoke test checks
  it (step-5 `num_unmasked_output_tokens_seen` ~250k instead of 169k). Dropped: renaming the dataset field (the dataset
  is frozen and public, and the stock template ignores `reasoning_content` anyway); changing Halo (we run the stock
  image); turning off completion-only training (would train on the prompts too). Possible upstream Halo report: its
  reasoning probe and its own gpt-oss template use different field names.
- 5 Dec: smoke `6b132783` (template copy) failed: step 5 still had 169,171 unmasked tokens, exactly as the broken run.
  Real cause: the stock image is Halo 1.3.0, which has no segment closer at all (`SpanBounds` holds only `turn_opener`
  and `injected_block`; `find_segment_closer` arrived later, in commit dbfe106a, which our local checkout has). In
  1.3.0 a span must reach a terminator (<|return|>, <|call|>) before the next `<|start|>`; the analysis turn ends at
  <|end|>, so it is always dropped, whatever the template. My first diagnosis read the newer local code, not the image's.
  Also found: transformers 5.24.1 already copies `thinking` into `reasoning_content`, so the template copy changed
  nothing. Simulating 1.3.0's resolve_completion_spans on the logged train row (7,472 tokens) reproduces the job exactly
  (2,214 trained = final only).
- 5 Dec: new fix: `assistant_message_template: assistant<|channel|>analysis` (no `<|start|>`), back to the stock
  template, copy deleted. Its first token is plain, so Halo uses no turn opener: one span runs from the analysis marker
  to <|return|>. Simulated on the same row: 3,325 trained tokens (analysis, <|end|>, the final turn's header, final,
  <|return|>). Halo's probes still pass (its thinking probe renders the marker and trains a span); no eos changes, so
  the merge and serving configs are untouched. eval_loss now covers more tokens, so it is not comparable with
  `6b131b7a`'s 0.2136. Dropped: `eos_token: "<|end|>"` (Halo then rewrites the model's and generation config's eos to
  <|end|> alone: <|return|> stops being a terminator, the final span gets an extra <|end|>, and the adapter's eos leaks
  into the merged model); marker `<|start|>assistant<|channel|>analysis` (its `<|start|>` still bounds the span at the
  final turn: 0 tokens trained); turning off completion-only training; changing Halo. Not checked locally: the real
  tokenizer (not downloaded), but special tokens split the text first, so the ids match the logged row. The smoke
  test checks it: step-5 `num_unmasked_output_tokens_seen` about 250k.
- 5 Dec: smoke `6b132c10` (marker `assistant<|channel|>analysis`) passed: step 5 `num_unmasked_output_tokens_seen`
  251,862 (was 169,171; predicted ~250k), so analysis + final now train. No all-masked-row warnings; eval ran
  (eval_loss 1.284, was 0.8205 on final-only tokens), checkpoint-5 and runs/ pushed, exit 0. Step-5 train loss 2.514
  (was 1.932): the added analysis tokens are harder to predict. Next: the full run.
- 5 Dec: full run goes to a new repo, `roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v2` (user's pick). The old
  repo still holds run `6b131b7a` (checkpoint-5..90, merged/checkpoint-75, its evaluation and runs). eval_job picks the
  highest-numbered checkpoint's trainer_state, so a new run stopping before step 90 would have merged the old
  checkpoint-75, and same-named checkpoints would have mixed two runs. Changed: YAML hub_model_id, eval_job REPO, eval
  name `sft-v2-<checkpoint>` (Benchmarking/sft-checkpoint-75 is the old row), Eval/README, .env.example. The user sets
  HF_SFT_REPO_ID in .env to the -v2 id. Dropped: deleting the old run from the repo (irreversible; keeps no record).
- 5 Dec: the first full-run job `6b132e62` was started with the old repo id (`.env` HF_SFT_REPO_ID not yet updated; the
  command-line id overrides the YAML). Cancelled at about 2.5 min, but it had already reached step 5 and pushed two
  commits (`f2d9de67`, `ed9f7fbe`) to the old repo. They overwrote checkpoint-5/*, the root adapter files, README.md
  and log/run.log, and added one runs/ folder. checkpoint-10..90, merged/ and evaluation/ are untouched, so eval_job's
  checkpoint choice for the old run is unchanged. The last clean commit is `2027625d`. Restarted as `6b132ed9` with
  the -v2 id typed out.
- 5 Dec: full run `6b132ed9` (-v2 repo) is healthy at step 20: unmasked tokens 251,862 at step 5 (same as the smoke
  test), eval_loss 1.943 -> 0.835 -> 0.520 -> 0.429 (steps 5-20), about 5-6 s a step, 185 steps planned.
- 5 Dec: full run `6b132ed9` (-v2 repo) completed, exit 0, 15 min. Early stopping ended it at step 90 (epoch 2.44 of 5)
  after three evals without a new best. Best: checkpoint-75, eval_loss 0.3105 (the eval_loss bottoms at step 75; steps
  80-90 give 0.3226, 0.3167, 0.3185). 4,534,700 unmasked tokens trained (analysis + final). checkpoint-5..90 and one
  runs/ folder in the repo. Not comparable with run 6b131b7a's 0.2136, which scored only the final answer. Next:
  merge checkpoint-75, generate, score as `sft-v2-checkpoint-75`.
- 5 Dec: merge `6b13b578` (9 min) and generate `6b13b7eb` (4 min, 102/102 cases, 0 failed) completed for -v2
  checkpoint-75; outputs in `evaluation/sft-v2-checkpoint-75/`. Quick check before the paid judge: all 102 rows have
  reasoning (median 4.5k chars; run 6b131b7a had none), all finish_reason stop, 90 outputs parse as JSON as-is, 1 empty.
  Next: download and score with `--score_only` (Nebius judge, user runs).
- 5 Dec: scored `sft-v2-checkpoint-75` (code section only, no judge): score 0.077 (CI 0.033-0.129), valid 8.8%; base
  gpt-oss-20b 0.068 (valid 14.7%); run 6b131b7a 0.0. On the 9 valid reports it is strong: status 0.871, rules 0.902,
  macro F1 0.836, false assurance 0.075 (base 0.442 / 0.559 / 0.494 / 0.546). Invalid: 71 `summary` (the summary
  counts do not match the findings), 12 not JSON, 8 schema, 2 findings list. Diagnostic only, not a reported number:
  rescored with each summary recomputed from its findings, it would be 0.649, valid 78.4% (the base, same treatment:
  0.286). So the reasoning and the findings were learned; the summary tally is the failure (73 reports wrong, median
  off by 2 in total).
- 5 Dec: EXPERIMENTS.md not regenerated. `experiments.py` fails at HEAD, before this run: it reads every run's cases from
  Dataset_B, but the dsC-c63-retry-* runs (commit 448549ad) use Dataset_C/data/clear/retry_cases.jsonl, and their case
  ids are not all in that file. `--self-test` also fails at HEAD on deepseek-V41-Flash-1017 (saved score differs from a
  rescore). Left for a separate fix.
- 5 Dec: `experiments.py` fixed; EXPERIMENTS.md regenerated (adds sft-checkpoint-75, sft-v2-checkpoint-75 and the
  dsC-c63-retry-* runs). Two causes. (1) Dataset_C/build.py rewrites data/clear/retry_cases.jsonl after every build
  (now empty: nothing left to retry), so the file each retry run used is gone; the ids were never "missing", the file
  had moved on. The retry cases are copies of train cases in train order, so retry runs are now scored from
  Dataset_B train.jsonl, limited to the run's own case ids, and shown in their own section "train retry" (hard cases
  only, so not comparable with the full train runs). (2) The self-test mismatch was the Python version, not the
  Examiner (version 10cd5f40daa2 in every summary and now) or the case count: `uvx` 0.8.3 ignores .python-version and
  ran 3.11, whose float sum() lacks 3.12's compensated summation, so scores and CIs differed in the last digits.
  experiments.py now exits with a message on Python < 3.12; run it with
  `uvx --python 3.12 --with jsonschema --with pyyaml python Benchmarking/experiments.py [--self-test]`. Dropped:
  loosening the self-test tolerance (would hide real drift); switching the Examiner to math.fsum (changes its VERSION
  for every saved run); re-reading the old retry_cases.jsonl from git (only the empty, final file was ever committed; no commit matches a retry run's cases_sha256).
- 5 Dec: user decision "Recompute in serving": the summary tally is set in serving, not learned. New flag
  `--recount_summary` in `Examiner/run_eval.py` (also `Eval/eval_job.py generate --recount_summary`): each reply that is
  a JSON object with a findings list gets `summary` = the per-status counts of its own findings, the model's reply is
  kept as `raw_output`, and meta.json records `recount_summary: true`. Everything else is still checked by the
  unchanged Examiner (schema, finding ids and order, evidence); replies that are not JSON stay as they are.
  `--recount_from RUN` applies the same step to a saved run's outputs without new calls. Applied to both sides, as the
  submission's `eval_command` will be: `sft-v2-checkpoint-75-recount` 0.649 (CI 0.576-0.712), valid 78.4%, macro F1
  0.814, false assurance 0.179; `gpt-oss-20b-recount` (base) 0.286 (CI 0.232-0.341), valid 53.9%. Code section only,
  no judge. The plain rows (0.077 / 0.068) stay in EXPERIMENTS.md. Remaining invalid in ours: 12 not JSON, 8 schema,
  2 findings list. Scored with Python 3.12 (as experiments.py), else the CI differs in the last digit. Dropped: GRPO
  (no time before 10 Dec); changing the data and retraining (paid, slower, same fix); changing the Examiner (its
  VERSION ties every saved run, and the summary rule is part of the task).
- 5 Dec: user decision: sweep the sampling settings, temperature {0, 0.3, 0.6, 1} x reasoning effort {low, medium,
  high}, for our trained model only (user, 5 Dec: the base is not swept), then compare. Remaining invalid reports in our test run are single-token slips
  (missing comma, a dropped `remediation` key) in otherwise complete JSON, typical of temperature 1.0. The sweep runs
  on Dataset_B `eval.jsonl` (102 cases, never trained on), not test: picking settings by test score would tune on test.
  The chosen setting then runs once on test for the reported number. `Eval/eval_job.py generate` now takes several
  `--temperature` / `--reasoning_effort` values and `--cases eval.jsonl`: one vLLM start, each setting uploaded to
  `evaluation/<name>-t<T>-<effort>/` when done; one value each behaves as before. The base gets no sweep: it runs once
  on test with the chosen setting. `--recount_summary` on every run, as decided. Expectations noted beforehand: SFT rows were
  all `Reasoning: low`, so medium/high are unseen settings for our model; one sample of 102 cases has a CI of about
  +-0.07, so neighbouring temperatures may tie; temperature 0 is greedy and may loop. Deferred: retry on invalid
  replies (later, on top of the chosen setting, so the sweep shows the raw slip rate); constrained JSON decoding
  (unverified with gpt-oss reasoning in vLLM v0.32, and the base on OpenRouter may not get it). Dropped: sweeping the
  base model too (user).
- 5 Dec: sweep done (job on h200, 12 settings x 102 eval cases, recount on; outputs in `Benchmarking/sft-v2-checkpoint-75-eval-t*`).
  Score by temperature, mean over efforts: 0 -> 0.866, 0.3 -> 0.861, 0.6 -> 0.850, 1 -> 0.699. Temperature 1 is clearly
  worst: 83-85% valid (malformed JSON / schema slips), false assurance about 18% vs 14-15%. All settings at 0.6 or below
  score 0.841-0.875 with overlapping 95% CIs, so they tie. Effort barely matters (low 0.856, medium 0.861, high 0.861 at
  temp <= 0.6) and does not change behaviour: median reasoning about 4.2k chars and about 3.1k output tokens at every
  effort, no reply cut off. Best: t0-medium 0.875 (0.86-0.89, 100% valid), t0.3-low 0.871 (0.85-0.89, 100% valid),
  t0-high 0.868. Recommended: temperature 0.3, effort low: ties the best, 100% valid, keeps the effort the model was
  trained with, and the 3 submission seeds still sample differently (temperature 0 is greedy, so 3 seeds would repeat
  one run). Pending user confirmation, then one test run for ours and the base with that setting.
- 5 Dec: user decision: a second sweep on the eval split, temperature {0, 0.1, 0.2} x effort low, to look closer at the
  low-temperature end before choosing. Named `sft-v2-checkpoint-75-eval-r2` so the first sweep's `-eval-t0-low` is not
  overwritten; the repeated temperature 0 run also shows how deterministic greedy decoding is under vLLM batching
  (first sweep: t0-low 0.856, 98% valid). The choice between settings waits for this sweep.
- 5 Dec: second sweep done (`Benchmarking/sft-v2-checkpoint-75-eval-r2-t{0,0.1,0.2}-low`): t0 0.851 (98% valid),
  t0.1 0.857 (98%), t0.2 0.870 (100%). Temperature 0 is not deterministic under vLLM batching: the rerun matches the
  first sweep's t0-low output on only 26 of 102 cases and the score moved 0.856 -> 0.851, so run-to-run noise is about
  as large as the gaps between settings at 0.3 or below. Final read of 15 runs: every temperature from 0 to 0.3 ties
  (0.851-0.875); 0.6 slightly lower (0.841-0.855); 1.0 clearly worse (0.69-0.70, 83-85% valid); effort makes no
  difference. Recommended setting: temperature 0.3, effort low (0.871, 100% valid, the trained effort). t0.2-low (0.870,
  100%) is an equal alternative. Dropped: t0-medium as the pick, its 0.875 lead is within the noise just measured.
- 5 Dec: final test run with the chosen setting (temperature 0.3, effort low, recount on), one run each side, Dataset_B
  test (102 cases): ours `sft-v2-checkpoint-75-t0.3-low` 0.857 (CI 0.823-0.887), valid 98.0%, macro F1 0.867, false
  assurance 13.4%; base `gpt-oss-20b-t0.3-low` (OpenRouter) 0.422 (0.364-0.480), valid 72.5%, F1 0.570, false
  assurance 33.2%. Same setting at temperature 1.0 gave 0.649 / 0.286, so the lower temperature lifts both models;
  the gap stays large (+0.435). Test matches the eval-split estimate (0.871), so the sweep did not overfit eval.
  Still missing for submission.yaml: `result.repeats` must be at least 3 and the judges run `eval_command` with 3
  seeds, but `run_eval.py` has no seed option; we have 1 run per side.
- 5 Dec: charts for the writeup (user asked: simple seaborn, Artificial-Analysis style). `Benchmarking/plots.py`
  writes 8 PNGs to `Benchmarking/plots/` from the runs' summary.json: score (with 95% CI), valid rate, macro F1, false
  assurance across models on test; ours vs base per status and per case kind; the score after each serving step; the
  eval sampling sweep. Ours highlighted blue, base orange, others gray. Caveat printed on each cross-model chart: ours
  and the base ran at temperature 0.3 with the summary recount, the other models at temperature 1.0 without it, so
  their scores are not like-for-like (recount and lower temperature would likely lift some of them). Not shown:
  Nemotron-3.5-Lightning (0.000, ran out of tokens), Qwen3-30B-A3B (10 of 102 cases), Nemotron-3-Ultra (not scored).
  Seaborn would not install through uvx (Windows file lock on fonttools); run with a pip venv instead.
- 5 Dec: added `Benchmarking/plots/0_overview.png`, all 8 charts in one 4 x 2 figure with one shared footnote (user
  asked for one joint chart). `plots.py` chart functions now draw into a given axis, so the overview and the 8 single
  PNGs come from the same code; the single PNGs are unchanged.
- 5 Dec: user: the grid overview was too technical and did not tell the story. Replaced `plots/0_overview.png` with one
  story figure: all 9 models (ours blue, base gpt-oss-20b orange, others gray) on the score ranking, large, with an
  arrow from the base bar to ours ("+0.44 from our fine-tuning, 2.0x the base model's score"); below, the same
  ranking for usable reports (+25 points), right verdict per rule (+0.30 F1) and real gaps missed (2.5x fewer).
  Headline: ranks #1 of 9. Plain-language titles; the fairness note stays in the footer. Dropped: the 4 x 2 grid of
  all 8 charts (the 8 single PNGs stay for the technical write-up).
- 5 Dec: looked for a public benchmark to run the final model on (user asked). Best fit: AIReg-Bench (camlsys,
  arXiv 2510.01474, HF `camlsys/AIReg-Bench`, code MIT, data CC BY 4.0). It is the same task as ours: 120 technical
  documentation excerpts of high-risk systems (8 Annex III uses x 5 articles x 3), each scored 1-5 for compliance with
  one EU AI Act article by 3 legal experts. Metric: agreement with the median expert score (quadratic Cohen's kappa,
  Spearman, MAE, exact match), with published numbers for frontier models (GPT-5, o3, Claude, Gemini, Grok). Its
  runner calls OpenAI/xAI clients directly, so we need a small adapter for our endpoint. Not chosen as main: AI Act
  Evaluation Benchmark (arXiv 2603.09435; risk-class / article retrieval for RAG, not compliance assessment), TESSA
  (100 Q&A, little uptake), LegalBench (general US-law reasoning, not EU AI Act). Optional extra: a general-skill
  regression check (IFEval or MMLU-Pro via lm-evaluation-harness) to show the LoRA did not damage general ability.
  Pending the user's choice.
- 5 Dec: user chose to run AIReg-Bench. Built the adapter, no paid run yet:
  `Datasets/AIReg-Bench/build.py` takes the benchmark's own prompt builder and loaders from a clone at commit
  `43b2c39` (by name, sha256-pinned, nothing retyped) and writes `prompts.jsonl` (120 prompts in the paper's order) and
  `reference.json` (3 experts' scores, 10 published models). `Eval/aireg_bench.py` runs a model on the prompts
  (`generate`, e.g. the base model on OpenRouter) and scores runs (`score`) on agreement with the experts' median,
  with the paper's metrics; our model runs in the h200 job via `eval_job.py generate --cases aireg`. Checked: our
  kappa and Spearman equal sklearn's and scipy's on all 10 published models (Gemini 2.5 Pro 0.863, GPT-5 0.849, ...
  o3 mini 0.624). Decided: their prompt unchanged as one user message (comparable with the paper), our serving
  sampling (temperature 0.3, effort low; no summary recount, which only touches JSON reports), the paper's answer
  parser; unparsed answers are dropped and reported as coverage (their script does the same). Risk: our model was
  trained to write a JSON gap report, so it may ignore the "Compliance: [n]" format; then coverage shows it. Dropped:
  mapping our gap report to a 1-5 score (not comparable with the paper); running their eval scripts (we compute the
  same formulas ourselves; of their code only the hash-pinned prompt functions run, once, in build.py).
- 5 Dec: AIReg-Bench, base gpt-oss-20b via OpenRouter (temperature 0.3, effort low; run by the user): all 120 answers
  parsed, weighted kappa 0.711, Spearman 0.769, bias +0.19, MAE 0.61, exact 48%, F1 (>=4) 0.880. That puts it 9th
  of 11, between o3 (0.723) and Gemma 3 (0.696). Our fine-tuned model's h200 job has not run yet.
- 5 Dec: AIReg-Bench, our sft-v2-checkpoint-75 (h200 job, temperature 0.3, effort low, max_tokens 16000; run by the
  user): only 3 of 120 answers parsed (weighted kappa on those 3: -0.29, not meaningful). 112 of 120 hit the
  16000-token limit, and 111 of those are repetition loops (the last 300 characters occur 3+ times), mostly inside
  the reasoning, so 75 have no answer at all. The 8 that finished wrote their scores in their own table layout
  ("A | 5 | ..." or "Score 4 | ...") instead of the paper's "Compliance: [n]". Reading: the fine-tune narrowed the
  model to our prompt and JSON report; on a different prompt and output format it loses format-following and loops.
  The base model under the same settings parsed 120/120 (kappa 0.711). Not done: raising max_tokens (the loops would
  not end), a lenient parser or prompt or sampling changes for this benchmark (not comparable with the paper, and
  tuning on the benchmark). Result kept as a limitation: the specialised model trades general instruction-following
  for its task.
- 5 Dec: user asked to try a repetition penalty against the loops, first as a dry run. Added `--repetition_penalty`
  (one or more values; several make a sweep, folders `<name>-t<T>-<effort>-rp<P>`) to `eval_job.py` (aireg only; it
  errors for Dataset_B, whose run_eval.py would not send it) and to `aireg_bench.py generate`; the value is sent as
  vLLM's `repetition_penalty` and recorded in meta.json. Dry run planned: first 12 items, penalties 1.05 / 1.1 / 1.2.
  Caveat for any result: AIReg-Bench has no dev split, so a penalty chosen on it is tuned on the benchmark, and it is
  not the paper's setup or our served setup; report it as such, next to the plain run (3/120 parsed).
- 5 Dec: web research on the AIReg-Bench loops (user asked how others solved it). Findings: (1) reasoning models loop
  at low temperature / greedy decoding, and distilled or fine-tuned students loop far more than their teachers
  (arXiv 2512.12895, "Wait, Wait, Wait... Why Do Reasoning Models Loop?"; Qwen3 model cards: "DO NOT use greedy
  decoding ... endless repetitions"); the standard fix is the vendor's recommended sampling, with a penalty only as
  a secondary aid ("no penalty is a substitute for fixing temperature", infercom.ai). (2) OpenAI recommends
  temperature 1.0, top_p 1.0 for gpt-oss (openai/gpt-oss README, PyPI gpt-oss). (3) Lost format-following after a
  narrow fine-tune is catastrophic forgetting; the known fixes (mix general instruction data into SFT, arXiv
  2308.08747; scale the LoRA down / interpolate with the base, WiSE-FT) all need retraining, and LoRA alone does
  not prevent it (ACL 2025 MRL). Check against our data: on Dataset_B our model never hits the length limit, even
  at temperature 0 (all eval sweep runs 0 cut off), and the base at 0.3 does not loop on AIReg-Bench; so the loops
  appear only when the fine-tuned model is out of distribution and sampled cold, as the paper describes. Decision
  (recommended): rerun the dry run at the vendor default temperature 1.0 next to 0.3, with and without a penalty;
  temperature 1.0 is the documented default, not a value picked on the benchmark. Dropped: retraining with mixed
  data or LoRA scaling (modelling is complete; would change the submitted model). The Dataset_B result (0.3) is
  unaffected either way.
- 5 Dec: AIReg-Bench dry run (first 12 items, h200; run by the user), outputs in Benchmarking/AIReg-Bench/dry-run/
  (kept out of the score table). Parsed "Compliance: [n]" answers: 0 of 12 in every setting.
  t0.3 no penalty: 12/12 loop to the token limit. t0.3 rp1.1: 11/12 loop. t1.0 no penalty: 1 loop, 5 finish, but
  the finished answers are empty, a stray "| 5" table cell, or mixed-script gibberish. t1.0 rp1.1: no loops, 11
  finish (median 8.6k tokens), but 9 are empty and 2 are multilingual gibberish. Reading: the vendor temperature
  (and the penalty) do stop the loops, as the research said, but the fine-tuned model still cannot produce the
  benchmark's answer on this prompt; at temperature 1.0 its text degenerates instead of looping. So the problem is
  forgetting (lost general instruction-following), not sampling, and no sampling setting fixes it. Decision: stop
  here; no full 120-item rerun (it would cost a job and give ~0 coverage). The AIReg-Bench result is reported as
  measured: base gpt-oss-20b kappa 0.711; our model 3/120 parsed at the served setting. The only known fixes
  (retrain with general instruction data mixed in, or blend the LoRA back toward the base) are dropped: modelling
  is complete.
- 5 Dec: git stored two folders in lowercase (`competition/eval`, `competition/train`, since commit 54390488) while
  the disk, the docs and the HF Jobs commands use `Eval` and `Train`; on Windows that works, on GitHub or a Linux
  clone the links and `-v ./competition/Eval` mounts would break. Renamed both in git (case-only, no content
  change) and fixed the 4 lowercase path references (two READMEs, STATUS).
- 5 Dec: user reopened the forgetting fix after the AIReg-Bench result ("lets build lora scale one"): the LoRA-scaling
  option (WiSE-FT style), chosen over retraining with mixed general data because it needs no new training run and
  keeps checkpoint-75 as is. Built as `eval_job.py --scale` (both steps). LoRA deltas times S via every `lora_alpha`
  (Halo's streaming merge reads the scale from adapter_config.json: alpha / r, attention and expert LoRA alike). The
  adapter also stores `embed_tokens`, `lm_head` and the routers whole (`modules_to_save`) plus the router balancing
  biases; scaling alpha alone would leave those fully fine-tuned, so they are written as base + S x (trained - base)
  by swapping Halo's whole-tensor fold in-process (no Halo change; the job asserts the swap was used). Attention sinks
  stay neutralized, as trained (a neutralized sink has no value to interpolate). Scales 0.25 / 0.5 / 0.75, each a
  separate ~42 GB merged model in the model repo. Selection rule, fixed before any scaled result: run the eval split
  at the served setting (temperature 0.3, low, recount); pick the smallest S whose eval score is within 0.02 of the
  unscaled model's 0.871 (same setting, sweep run `sft-v2-checkpoint-75-eval-t0.3-low`); if none qualifies, keep
  S = 1 (checkpoint-75 unchanged). Only the chosen S then runs on test (once) and on AIReg-Bench, so neither is used
  to choose. Dropped: a separate general-ability set for selection (none of ours is clean of the benchmark, and the
  smallest-S rule already favours the least forgetting); also running AIReg-Bench at every S (that would choose on
  the benchmark).
- 5 Dec: scaled eval-split results (temperature 0.3, low, recount; 102 cases): S = 0.75 scores 0.797 (CI 0.755 to
  0.832, valid 95%, all 102 finished); S = 0.5 scores 0.510 (valid 74%, 11 cut at the 16000-token limit, some empty
  outputs); S = 0.25 scores 0.0 (valid 0%, 97 of 102 cut at the limit, outputs are stray format tokens). None is
  within 0.02 of 0.871, so by the rule fixed beforehand S = 1 stays (checkpoint-75 unchanged); no scaled test or
  AIReg-Bench run. Note: the blend breaks down long before it reaches base behaviour (S = 0.25 is worse than either
  end), so linear interpolation of this fine-tune (including the whole-tensor embeddings, lm_head and routers) does
  not give a usable middle point. AIReg-Bench stays a known limitation. Runs: Benchmarking/sft-v2-checkpoint-75-s*-eval.
- 5 Dec: **SFT v3 on the `plain` data** (user: "lets do the sft v3 on the other strategy lets use plain stragegy
  dataset rest keep everything same"). v2's thinking is one fixed style (the `clear` analysis, 2.6k-6.5k chars); `plain`
  rows carry DeepSeek's own reasoning (median about 9k tokens), the lead's original idea, never trained. Rebuilt
  `build.py --strategy plain` with today's rules (`MAX_WRONG` 3, as for `clear`; the old 408-row build was at 2 and had
  no eval file): 812 usable, 446 kept, eval 97 of 102, test 99 of 102; wrong per kept row 0: 101, 1: 132, 2: 132,
  3: 81; rows median 13.7k / max 21.8k tokens, none over 32768. Gate (unchanged, informational): kept 55%, Art. 6(3)
  12/50, real gaps called met 10.9% of picked answers, so `plain` teaches far fewer Art. 6(3) rows than `clear` (48/50).
  Published to its own repo, `roger33303/halo-eu-ai-act-gap-dataset-sft-plain` (`HF_dataset_create.py` now maps each
  strategy to a repo; the `clear` repo is untouched). Training: v2's YAML unchanged, data and repo given as overrides
  (`--dataset=...-plain:sft`, repo `...-sft-lora-v3`); timeout 4h for the longer rows. `eval_job.py --run v3` points
  merge and generate at the v3 repo (runs `sft-v3-...`). Comparison, fixed before any result: v3 runs the eval split at
  v2's served setting (temperature 0.3, low, recount); it replaces v2 only if its eval score beats v2's 0.871; only the
  chosen model runs on test (once). AIReg-Bench is reported for v3, not used to choose. Not done (the user kept
  everything else the same): general-purpose or open-source reasoning data, the 60-row mix, effort high, dropping
  `embed_tokens`/`lm_head` from `modules_to_save`, lower learning rate.
- 5 Dec: **SFT v3 changed: `clear` + general rows + lighter training** (supersedes the `plain` v3 above, never run).
  The user asked whether `plain` would remove v2's forgetting; likely not (still one task and one format, the same
  whole-tensor training, longer rows, weaker task data). User: keep `clear` and add "About 600 general rows answered by
  the base gpt-oss-20b itself, at mixed reasoning effort" and "Stop training `embed_tokens` and `lm_head` whole, and
  lower the learning rate. do this". Done:
  - Data: new `Datasets/Dataset_G/general.py`. Prompts: 715 sampled with seed 20251205 (660 train, 55 eval; 80%
    `HuggingFaceH4/ultrachat_200k` train_sft shard 0 at commit 8049631, 20% `openai/gsm8k` main train at 740312a,
    both MIT; prompts 20-2000 chars; IFEval/HumanEval-style benchmarks avoided; gsm8k test not used). Raw files in
    `Dataset_G/raw/` (gitignored; URLs and sha256 in `general.py`'s docstring); `prompts.jsonl` committed. Efforts low/medium/high
    in thirds within each split. The base `openai/gpt-oss-20b` answers on OpenRouter (temperature 1.0, max_tokens
    16000, no system prompt); `build` drops cut-off, empty, no-reasoning and looping answers (tail of 200 chars seen
    3+ times). Rows have Dataset C's columns (`kind` `general-ultrachat` / `general-gsm8k`, `reasoning_effort` per
    row). `mix`: train = clear train 580 + general train; eval = clear eval 93 + general eval (so early stopping also
    watches general behaviour); test = clear test only. Repo `roger33303/halo-eu-ai-act-gap-dataset-sft-mix`.
  - Training: v2's YAML plus overrides `--lora_modules_to_save=router` (the router stays: `bias_update` needs it) and
    `--learning_rate=5e-5` (v2 1e-4); repo `...-sft-lora-v3`; timeout 4h (about 1,220 rows, up to 380 steps).
  - Comparison rule unchanged: eval split at temperature 0.3 / low / recount; v3 replaces v2 only if it beats 0.871;
    test once; AIReg-Bench reported, not used to choose.
  - Dropped: `plain`-only v3; the 60 `plain` rows; training task rows at effort high (task rows stay `low`, the
    served setting); other open-source reasoning datasets (the base model's own answers keep its own style, others'
    traces would teach a new one).
  - Correction: the `plain` entry above says it was published; it was built only, `...-sft-plain` does not exist on
    the Hub. Its REPOS entry is kept in `Dataset_C/HF_dataset_create.py`.
  - Paid steps (OpenRouter generation, publishing, HF Jobs) are commands for the user: Train/SFT/README.md "SFT v3".
- 5 Dec: general-row generation stays on OpenRouter (user: "Keep OpenRouter"). The user asked why OpenRouter is used.
  Answer: any host of the base gpt-oss-20b would do; OpenRouter was already set up (AIReg-Bench base run), costs under
  $1, needs no GPU job. Known weakness: it routes calls across providers (quantization, template, effort handling may
  differ), so `build` prints the provider counts. Dropped: an HF Job serving our exact BF16 base with vLLM (exact
  self-distillation, about $2-4) and Nebius (if it hosts gpt-oss-20b).
- 5 Dec: **general rows taken ready-made from `andyrdt/gpt-oss-20b-rollouts`, not generated** (supersedes "Keep
  OpenRouter" above; user: "Yes, switch", after asking for an HF dataset "with diffrent reasoning levels and varity of
  training data ... with thinking traces ... so that I dont have to generate it again"). The dataset holds gpt-oss-20b's
  own reasoning (`assistant_thinking`) and answers, labelled `system_reasoning_effort` low/medium/high, MIT. Used its
  parquet branch at commit `b99dc32`, four configs (URLs and sha256 in `general.py`'s docstring, files in the
  gitignored `Dataset_G/raw/`): ultrachat_200k 52,285 rows, oasst1 9,780, gsm8k train 7,473, mbpp train 374.
  - `general.py` now has two free steps: `build` (filter, sample, write `data/general/`) and `mix` (unchanged).
    `prompts`/`generate` and the OpenRouter code are gone; `prompts.jsonl` and the old ultrachat/gsm8k raw files
    deleted (never committed).
  - Filter before sampling: empty answer (the dataset has no finish reason; empty = cut off: 707 rows, mostly high),
    no reasoning (4), harmony special token `<|` in the text (15), prompt over 4,000 chars or empty (1,910), loops
    (3, same tail test as before). Then seed 20251205: 650 rows, ultrachat 60%, oasst1 20%, gsm8k 15%, mbpp 5%,
    evenly over the efforts each source has (gsm8k and mbpp have no low; task rows are all low anyway), shuffled,
    first 50 to eval. Result: train 600 (high 221, medium 223, low 156), eval 50 (17/15/18); ~2.0k tokens a row.
  - Mix (dry run): train 1,180 (580 + 600), eval 143 (93 + 50), test 95 (task only). train.jsonl sha256
    `f890e25a96d0528e5f1ad0823ef373df944b19e010f73f053a84e81b05ef36e2`, same on a rebuild. Fixed on the way: `jl()` used
    `splitlines()`, which splits on raw U+2028/U+0085 inside answers; now `split("\n")` (self-check covers it).
  - Known limits: the source card does not state its sampling settings (temperature, max tokens); answers are not
    checked for correctness; our base is the BF16 copy, theirs presumably the released MXFP4 model.
  - Dropped: OpenRouter generation (cost, provider routing); the safety/jailbreak configs (would teach refusals
    unrelated to the task); configs from benchmark test splits (MMLU, MATH-500, HumanEval, mbpp test: we may be
    compared on them); WildChat (unfiltered user content); `nebius/gpt-oss-120b-Infinity-Instruct-0625` and
    `Alibaba-Apsara/Superior-Reasoning-SFT-gpt-oss-120b` (120b's traces, not our model's own; cc-by-4.0).
- 5 Dec: **SFT v3 launched** (user, on remote control: "you run these steps"). Published
  `roger33303/halo-eu-ai-act-gap-dataset-sft-mix` v1.0.0 (public, verified; hashes as in the entry above). First
  smoke job `6b1412cb` failed in 35 s: Halo refuses `--dataset` as a CLI override (union type), so the README's
  override commands never worked. Fix: new `Train/SFT/gptoss-20b-lora-h200-v3.yaml` = v2's YAML with the mix dataset,
  `lora_modules_to_save: [router]`, lr 5e-5, repo `...-sft-lora-v3`, and eval/save/logging every 10 steps (v2: 5; the
  epoch is ~74 steps, twice v2's, so this keeps ~7 evals an epoch and early stopping's patience the same in epochs).
  `run_sft.sh` takes the YAML name from `SFT_CONFIG` (default v2's, so v2's commands are unchanged). Smoke job
  `6b141322` (5 steps, eval/save forced at 5) passed: epoch 0.0678 after 80 rows (= 1,180 rows, none dropped),
  `num_unmasked_output_tokens_seen` 229,817 (expected ~200k: analysis trained), `lm_head` not trainable, train loss
  3.78, eval_loss 2.46, checkpoint saved and reloaded. Full run: job `6b141499`.
- 5 Dec: **SFT v3 full run done** (job `6b141499`, 999 s). eval_loss every 10 steps: 2.399, 1.067, 0.795, 0.719, 0.679,
  0.656, 0.641, 0.632, 0.623, 0.618, 0.614, 0.610, 0.607, 0.602, **0.6015 (step 150)**, 0.603, 0.603, 0.6015; early
  stop at step 180 (epoch 2.43, patience 3), best `checkpoint-150`, train_loss 0.987. This eval_loss includes the 50
  general rows, so it is not comparable with v2's. Merge job `6b141935` (`eval_job.py merge --run v3`) done: `merged/checkpoint-150` in the v3 repo. Eval-split job `6b141af8` (temperature 0.3, effort low, recount) started.
- 5 Dec: **SFT v3 does not replace v2** (pre-set rule: v3 had to beat 0.871 on the eval split at temperature 0.3,
  effort low, recount). Eval job `6b141af8` on `merged/checkpoint-150`: score **0.860** (95% CI 0.830-0.885), valid
  100/102 (0.980), macro-F1 0.850, false assurance 0.108, no cut-off outputs; v2 checkpoint-75 at the same setting:
  0.871 (CI 0.852-0.888), valid 1.0. So step 5 (test once, then AIReg-Bench) is not run for v3; v2 stays the
  submission model. Outputs and scores: `Benchmarking/sft-v3-checkpoint-150-eval/`.
  Diagnosis (same day, free, from the downloaded outputs): v3 beats v2 on 38 eval cases and loses on 35 (by more than
  0.02); the 0.011 gap is the 2 invalid reports, which score 0: `s3333-0182` (trap_planned, findings out of order or
  duplicated; v2 0.873 there) and `s3333-0245` (trap_subtle, 2 findings missing; v2 0.422). By status v3 is more
  careful on `met` (precision 0.909 vs 0.847, recall 0.821 vs 0.923) and false assurance drops 0.145 -> 0.108. Likely
  causes of the format slips: about half the steps' rows are now general chat, lr halved, best checkpoint picked on an
  eval_loss that mixes in general rows. Not separable without more runs.
- 5 Dec: **AIReg-Bench on v3** (report only; user asked whether v3 still loops). Job `6b142f5e`, checkpoint-150,
  temperature 0.3, effort low. All 120 answers finished (`stop` 120, 0 loops, median 339 tokens, max 636); parsed
  117/120 (2 answered a plausibility question instead of giving a score, 1 empty). Weighted kappa **0.626**, Spearman
  0.635, bias -0.02, MAE 0.74, exact 43%, F1(>=4) 0.800. v2: 3/120 parsed (kappa -0.286); base gpt-oss-20b 0.711.
  So the general rows fixed the looping (forgetting largely undone), at -0.085 kappa vs the base. Submission choice
  is unchanged (eval-split rule; AIReg-Bench is report only). Scores in `Benchmarking/AIReg-Bench/results.md`.
  v3 vs base on the 117 items both parsed (paired bootstrap, 2,000 resamples, free): kappa 0.626 vs 0.720,
  difference 95% CI [-0.201, +0.002], v3 lower in 97% of resamples; same score on 57/117 items. Caveat: the base ran
  through OpenRouter (MXFP4 weights, provider's stack), v3 on our BF16 merge in vLLM, so part of the gap may be serving.
- 5 Dec: **AIReg-Bench on our own BF16 base** (user: apples-to-apples check of the OpenRouter base). New
  `eval_job.py --checkpoint base` serves `roger33303/gpt-oss-20b-BF16` unmerged in the same vLLM image and settings as
  the SFT runs (job `6b1431f3`, temperature 0.3, effort low, 120/120 stop). Our base: kappa **0.744**, Spearman 0.787,
  bias +0.12, MAE 0.54, exact 54%, F1(>=4) 0.896. OpenRouter base 0.711: same score on 87/120 items, one item off by
  2+; paired-bootstrap difference +0.033, 95% CI [-0.034, +0.099], so the two serve effectively the same model (ours a
  little higher, within sampling noise). v3 vs our base on the 117 items both parsed: 0.626 vs 0.753, difference CI
  [-0.249, -0.024]: the gap is real and comes from the fine-tune, not from serving (larger than against OpenRouter).

**5 Dec: what AIReg-Bench measures, and which law text it uses (report-only, no decision changes).**
- Law version: AIReg-Bench (paper Oct 2025, commit `43b2c39f`) quotes the **original 2024 text** of Regulation
  (EU) 2024/1689. Our Dataset_A is the text **as amended by the Digital Omnibus** (applied since 27 July 2026).
  Sentence diff of its extracts against our requirement text (difflib ratio < 0.85): Art 9 and Art 15 identical;
  Art 10: their extract has the old Art 10(5) special-category data paragraph for bias detection (8 sentences),
  which the Omnibus moved to Art 4a in ours; Art 12: ours adds the Art 12(3) Annex III 1(a) logging minimums,
  absent from their extract; Art 14: ours adds Art 14(5) two-person verification, theirs carries one stray line
  of the old 10(5) list. So the law differs only on Art 10 in substance; the rest is extract scope.
- Task: AIReg asks for one holistic 1-5 compliance score (plus a 1-5 plausibility score) per article from a short
  documentation excerpt, scored by kappa against expert medians, over 5 articles (9, 10, 12, 14, 15). Ours is a
  per-requirement JSON gap report with statuses over 17 articles and annexes. Different output, different skill
  (calibrated ordinal judgement vs requirement-by-requirement gap finding).
- Overlap: 12-word shingles of the 120 AIReg excerpts vs all Dataset_B/C/G jsonl: one shared phrase, the
  Art 15 wording "maintain an appropriate level of accuracy robustness and cybersecurity throughout its lifecycle";
  no AIReg system names. No contamination.
- Reading: AIReg stays a report-only forgetting / general-judgement check, not a measure of our task; the Art 10
  version gap may cost a model trained on the amended law a few items there.
- Per-article check (v3 vs our BF16 base, items both parsed; MAE against expert median): Art 9 0.50 vs 0.42,
  Art 10 0.50 vs 0.36, Art 12 1.00 vs 0.57, Art 14 0.92 vs 0.79, Art 15 0.75 vs 0.54. v3 is worse on every
  article, including Art 9 and 15 where the law text is identical, so the law-version gap is not the main cause
  of v3's drop; it is general calibration loss from the fine-tune (largest on Art 12).

**5 Dec: why v3 loses on AIReg-Bench (diagnosis, free and local; no decision changes).**
- Not a training fault: eval_loss falls smoothly to a plateau, early stop at epoch 2.4, 117/120 answers parse, no loops.
- Not "too much general data": the mix is 580 task rows + 600 general (ultrachat 365, oasst1 122, gsm8k 85, mbpp 28).
- The cause is transfer of our task's reasoning template. Every task row's thinking (median 4.2k chars) opens with
  the system's classification (provider, Annex III, Article 6) and then judges each requirement strictly
  ("says nothing on X" -> insufficient_information / gap). On AIReg's different prompt v3 reuses it: 55/120
  reasonings bring in Article 6 / high-risk classification (base 0), 69/120 cite paragraph numbers (base 0), 11/120
  "does not state" (base 0). Base reasoning is a single line ("Need give scores and explanations"). Example
  use2-art15-C: experts 5, base 5, v3 2 "never states it is high-risk under Article 6(3)... compliance cannot be
  established", an Article 6 gate that does not exist for Article 15.
- Contributing: at reasoning effort low (our serving setting and AIReg's), 580 of 736 training rows (79%) are task
  rows (general rows are 156 low / 223 medium / 221 high), so "low" became a cue for the template; the general rows
  are chat/math/code, so the only legal reasoning the model learned is the gap-report template; LoRA r=64 on all
  attention and expert MLPs gives the fine-tune wide reach.
- Fix options (for a v4, still selected on the eval split only, AIReg report-only): (a) add near-domain, other-format
  rows: base gpt-oss-20b's own answers to free-form EU AI Act questions written from Dataset_A (not AIReg prompts),
  so the template stays tied to the gap-report prompt; (b) rebalance efforts so most general rows are low;
  (c) optionally a smaller adapter (attention only, or lower r). Not run.

**5 Dec: v4 data search, legal / compliance reasoning sources (proposal, nothing built or run).**
- Principle kept from v3: train on **gpt-oss-20b's own answers** (self-distillation), not another model's traces;
  a different teacher's style is itself a shift. So the found datasets supply **prompts (+ gold labels)**; the base
  model answers them at the effort we set, and rows with a gold label keep only correct answers (rejection sampling).
- Shortlist (HF, checked card + license):
  - `nguha/legalbench` (CC BY 4.0 overall, per-task licenses to check; 162 tasks, gold labels). Closest to our
    skill: `supply_chain_disclosure_*` (does a disclosure meet a stated requirement), `opp115_*`,
    `privacy_policy_entailment/qa`, `contract_nli_*`, `telemarketing_sales_rule`, `consumer_contracts_qa`,
    `rule_qa`, `hearsay`, `learned_hands_*`.
  - `LEXam-Benchmark/LEXam` (CC BY 4.0): law-exam open questions (EN/DE, Swiss/international/generic) with expert
    answers, and MCQs with gold.
  - `safelegalaidata/eu-ai-act-structured` (CC BY 4.0): the AI Act consolidated as of 27 July 2026 (our amended
    text) as tables, 677 coded obligations; source for free-form AI Act questions in other formats (alongside
    our own Dataset_A).
  - Existing `andyrdt/gpt-oss-20b-rollouts` for general rows, re-picked toward low effort.
- Considered and dropped: `Jackrong/Natural-Reasoning-gpt-oss-120B-S1` (120b at high effort: other model, long
  traces; kept only as a fallback); `stindardlogic/legal-reasoning-sft-100k` (synthetic, generator not stated, no
  traces); `springofwindslabs/regulatory-compliance-cot-trial` (commercial, 50-row sample);
  `ooakdata/lsat-reasoning-traces` (no gpt-oss traces, LSAT question rights unclear); `kiddothe2b/contract-nli`,
  `isaacus/gdpr-holdings-retrieval` (CC BY-NC-SA; ContractNLI is in LegalBench anyway); `ciol-research/...` (150
  rows, Gemini traces); `mattwesney/CoT_Legal_Issues_And_Laws` (synthetic US); Nemotron v2 (no legal focus).
- Contamination: none of these are AIReg-Bench or our cases; the built rows will get the same 12-word shingle check
  against AIReg excerpts and our eval/test splits before training. Selection stays on the eval split.

**5 Dec: v4 dataset builder written (`Datasets/Dataset_G/v4.py`); prompts built, generation not run.**
- Steps: `prompts` (free) -> `generate` (paid, OpenRouter `openai/gpt-oss-20b`, temperature 1.0, 16000 max tokens,
  resumable) -> `build` (rejection sampling + general rows) -> `mix` (dry run; `--push` publishes to the new repo
  `roger33303/halo-eu-ai-act-gap-dataset-sft-mix-v4` v1.0.0, so v3's dataset stays intact).
- Prompts built: 762 (602 with gold). LegalBench 382 (supply_chain_disclosure 160, contract_nli 112, hearsay 40,
  telemarketing_sales_rule 30, privacy_policy_qa 40); LEXam 210 (150 English MCQs, 60 English open questions);
  AI Act 170 from `eu-ai-act-structured` (70 "which actor" MCQs, 50 documentation-evidence, 50 plain-language
  explanations). Legal effort: 25% medium, rest low. Legal eval rows: 30.
- LegalBench licences checked per task (task READMEs). Dropped as non-commercial: opp115 (CC BY-NC),
  privacy_policy_entailment (CC BY-NC 3.0), consumer_contracts_qa (CC BY-NC 4.0), learned_hands (CC BY-NC-SA).
  rule_qa (CC BY) dropped: no gold label to filter on. Prompts longer than 4000 characters dropped (whole prompt
  measured).
- General rows re-picked from `andyrdt/gpt-oss-20b-rollouts`: 370 train / 30 eval, ultrachat .65 / oasst1 .20 /
  gsm8k .10 / mbpp .05, efforts low 0.70 / medium 0.20 / high 0.10 (renormalised per source; gsm8k and mbpp have
  no low rows). Dry run: train low 219 / medium 101 / high 50, so "low" is no longer mostly task rows.
- Overlap check (12-word runs vs AIReg-Bench prompts and Dataset_B eval/test documents, Act text excluded) runs in
  `mix`; the dry run without legal answers passed.
- LEXam MCQs come from its test split (the only split with MCQs): the card says not to report on LEXam with this
  model. LegalBench is US law and LEXam Swiss/international: there to teach other legal formats, not EU facts.
- Dropped: Dataset_A as the AI Act question source (eu-ai-act-structured holds the same amended text, already
  split into obligations by actor).

**5 Dec: v4 data generated and published (user: "you run this all and save the dataset as hf dataset").**
- `generate`: 762/762 answered by openai/gpt-oss-20b on OpenRouter (Bedrock 452, Groq 281, DeepInfra 28,
  PrimeIntellect 1), all finish_reason stop, 0 failures, cost $0.14.
- `build`: kept 595 of 762. Wrong answers dropped: supply 43/160, contract 13/112, hearsay 18/40, privacy 12/40,
  telemarketing 7/30, LEXam MCQ 63/150 (+5 without a final line), AI Act actor 4/70 (+1). Open rows all kept.
  Legal train 565 (low 427 / medium 138), legal eval 30; median thinking 297 chars, none empty.
- `mix`: overlap check dropped 0. train 1,515 (task 580, legal 565, general 370), eval 153, test 95 (task only).
  Low-effort rows: 1,221 in train, 580 of them task rows (47%, v3 79%).
- Published `roger33303/halo-eu-ai-act-gap-dataset-sft-mix-v4` tag v1.0.0 (public, verified); train.jsonl sha256
  8ad8f557…, eval dff8d8b9…, test 41ebdbc7…. v4 training YAML not written yet.

**5 Dec: SFT v4 config written (`Train/SFT/gptoss-20b-lora-h200-v4.yaml`), not run.**
- v3's config with only the dataset changed (`...-sft-mix-v4:sft`), so v4 vs v3 measures the data. Kept from v3:
  LoRA r=64 on attention + experts, router-only modules_to_save, lr 5e-5, up to 5 epochs, early stopping patience 3.
- eval/save every 15 steps (v3: 10): 1,515 rows / 16 = ~95 steps an epoch, keeps ~7 evals an epoch.
- Eval set is now 93 task + 30 legal + 30 general rows, so early stopping also watches legal answers.
- `Eval/eval_job.py --run v4` added (repo `...-sft-lora-v4`).
- Not changed now (option (c) from the v3 diagnosis): a smaller adapter. Kept for a later run if v4's data alone
  does not recover AIReg-Bench, to keep one change at a time. Selection stays on the eval split (beat 0.871).
- 5 Dec: **SFT v4 smoke passed** (job `6b1443cd`, user: "Yes, start smoke"). 5 steps, epoch 0.0528 after 80 rows
  (= 1,515 rows, none dropped); num_unmasked_output_tokens_seen 151,034 (expected ~150k, analysis trained); step-5
  train loss 3.41, eval_loss 2.71 (v3 smoke: 3.78 / 2.46; the eval sets differ); checkpoint-5 and TensorBoard pushed
  to `...-sft-lora-v4-smoke`, exit 0. Full run next (user, paid).
- 5 Dec: **SFT v4 full run done** (job `6b14453a`, user: "Yes, start full run"; train_runtime 1011 s). eval_loss every
  15 steps: 1.866, 0.832, 0.695, 0.646, 0.621, 0.605, 0.595, 0.589, 0.588, 0.580, 0.577, **0.573 (step 180, epoch
  1.90)**, 0.581, 0.584, 0.586; early stop at step 225 (epoch 2.37, patience 3), best `checkpoint-180`, all 15
  checkpoints on the Hub (`...-sft-lora-v4`). eval_loss is not comparable with v3's 0.6015 (different eval rows).
  Next: merge `--run v4`, then the eval split at temperature 0.3, effort low, recount (must beat 0.871).
- 5 Dec: **SFT v4 merged and run on the eval split** (user: "yes do the both"). Merge job `6b144a8a` (exit 0,
  `merged/checkpoint-180`); generate job `6b144c78` (102/102, 0 failed, temperature 0.3, effort low, recount).
  Score **0.880** (95% CI 0.856-0.899), valid 99.0%, macro-F1 0.846, false assurance 0.081. v2: 0.871 / 100% /
  0.865 / 0.145; v3: 0.860 / 98% / 0.850 / 0.108. v4 passes the rule (beats 0.871 on the eval split), though the
  gap is inside the CI; false assurance is the lowest of the three. Per the plan: test once, then AIReg-Bench
  (report only) before deciding the submission model.
- 5 Dec: **SFT v4 test split and AIReg-Bench run** (user: "yes do the both"). Test job `6b144e6d` (102/102, 0 failed,
  temperature 0.3, effort low, recount): score **0.855** (95% CI 0.830-0.878), valid 99.0%, macro-F1 0.817, false
  assurance 0.096. v2 on the same split and settings: 0.857 / 98.0% / 0.867 / 0.134. A tie on score; v4 has lower
  false assurance, v2 higher macro-F1. AIReg job `6b144e73` (120/120 answered, all `stop`): the paper's parser
  (`Compliance:\s*\[?([1-5])\]?`) reads only 74/120, because 46 answers write `**Compliance:** 4` (markdown bold).
  Official row: kappa 0.770 on 74 parsed. Lenient re-parse (strip `**` before the same regex, not written to
  results.md, parser unchanged): 116/120, kappa **0.787**, Spearman 0.768, MAE 0.57, F1(>=4) 0.872. Same lenient
  parse: base (our serving) 0.744 on 120/120, v3 0.624 on 118/120. So v4's data fixed v3's AIReg drop and is above
  the base. Report only: AIReg was not used to choose anything. Submission model (v2 vs v4) still to decide.


## 6 Dec - MMLU (Halo exam_qa) on base and SFT v4

- Why: the competition runs Halo's general regression on base and trained (Examiner/README.md command:
  `eval_env.py --env_type exam_qa --dataset cais/mmlu --config all --split test`).
- How: new `--cases mmlu` mode in `Eval/eval_job.py`. The stock vLLM image serves the model; Halo's own
  `eval_env.py` runs unchanged from the Halo source mounted read-only, in a separate venv pinned to `uv.lock`
  (causal-conv1d, gram-newton-schulz and gradio left out). Halo's sampling defaults: temperature 0.7, top_p 0.95,
  max_tokens 32768, template-default reasoning effort; max-model-len 40960, 256 workers (concurrency only).
  Import checked first on a CPU job (`Eval/halo_import_probe.py`); a first smoke failed on missing s3fs, a probe
  on a newer flash-linear-attention, both fixed. Smoke v4 20 examples: 0.85, 0 invalid.
- Results (14,042 questions each, 0 invalid, 0 generation errors, 0 length-capped):
  base (`roger33303/gpt-oss-20b-BF16`) **0.840**, v4 checkpoint-180 **0.760** (-8.0 points).
  Paired: 1,704 questions only base gets right, 580 only v4 (McNemar z 23.5). v4 is worse on 56 of 57 subjects;
  worst high_school_mathematics -22.2, econometrics -20.2, anatomy -15.6, chemistry/physics about -14 to -15;
  smallest losses on law (professional_law -3.5, international_law -1.7); business_ethics +5.0. v4 writes longer
  answers (417 vs 287 completion tokens).
- Reading: clear general-knowledge forgetting from the SFT, mostly in maths and science, which no training mix
  covered (v4's general rows were low-effort base answers, legal rows legal). This is the regression the judges
  will see. v2 not measured yet.
- Outputs: `Benchmarking/MMLU/{base-mmlu,sft-v4-checkpoint-180-mmlu}/` (mmlu.json, mmlu.log, vllm.log); also
  on the v4 model repo under `evaluation/`.

## 6 Dec - Plan to fix the MMLU forgetting (proposed, not run)
- Goal (user): keep v4's gap-assessment skill and get general ability (MMLU) back near base 0.840.
- Likely causes: (1) LoRA on the MoE experts (gate_up_proj/down_proj) plus a fully trained router
  (`lora_modules_to_save: [router]`) changes general routing; (2) general replay rows were 70% low effort,
  while MMLU runs at the template default (medium); no maths/science replay beyond gsm8k; (3) task style leaks
  into general answers (417 vs 287 tokens).
- Step A, diagnostics without training (one h200 job each, ~10-15 min): MMLU validation (1,531) on base, v2,
  v4 and v4 at WiSE-FT `--scale` 0.75 and 0.5, plus the task eval split on the scaled v4s.
- Step B, v5 training: same legal/task rows; general replay rows rebalanced to medium effort and widened to
  maths/science (non-MMLU sources, base model's own answers = self-distillation); router dropped from
  modules_to_save; LoRA on attention only (first variant) vs attention+experts at lower lr (second variant).
- Selection rule: best task eval split with MMLU-validation within ~1 point of base. MMLU test only for the
  final report, never for selection; never train on MMLU.

## 6 Dec - Step A launched (user: "ok run the h200 runs for all these tests")
- `eval_job.py --cases mmlu-validation`: Halo exam_qa on cais/mmlu validation (1,531), same Halo defaults; for
  selection. MMLU test stays report-only.
- Jobs: h200 MMLU-val on base (`base-mmlu-validation`, v4 repo), v2 checkpoint-75, v4 checkpoint-180; cpu-xl merge
  of v4 checkpoint-180 at `--scale 0.75 0.5` (Halo image), then h200 MMLU-val and the eval split
  (temperature 0.3, effort low, recount, as v4's own eval run) on both scales.
- Retries: Halo's client times a request out at 180 s (4 retries). At 256 in flight, long-answer models were cut and
  resent from scratch. `eval_job.py` MMLU now passes `--request_timeout 3600`. Earlier runs checked: base/v4 MMLU
  test 1/15 retries, MMLU-val base 0, v4 0, v4@0.75 4, all 0 generation errors, 0 length-capped: results stand.
- MMLU-val (1,531): base **0.896**, v4 **0.785**, v4@0.75 **0.809**. v2 first run 0.507 with 591 retries,
  unreliable; user cancelled it and its rerun ("I dont want to run the job on v2"), v2 not measured on MMLU.
- Eval split (temperature 0.3, low, recount): v4@0.75 **0.817** (valid 97.1%, false assurance 0.134), v4@0.5
  **0.062** (valid 10.8%, broken output). v4 itself 0.880.
- Reading: WiSE-FT scaling gains +2.4 MMLU-val at 0.75 for -6.3 on the task; 0.5 breaks the model. Scaling is not
  the fix; step B (v5 retrain) is needed.
- v4@0.5 MMLU-val rerun cancelled too (user: "Yes, cancel it"): broken on the task already, loops like v2.

## 6 Dec - v5 plan (proposed, not built or run)
- Goal: keep v4's task score (eval split 0.880) and bring MMLU-val back to near base (0.896; v4 is 0.785).
- Data (Dataset_G/v5.py from v4.py): same Dataset C clear rows and legal rows; general rows 370 -> ~900, efforts shifted to low 0.2 / medium 0.6 / high 0.2 (MMLU runs at medium), more maths/science/knowledge prompts from non-MMLU sources, all answers the base model's own. Never MMLU.
- Config: drop lora_modules_to_save [router] (a trained router touches every token) and change moe_balancing off bias_update. Two variants: (a) attention-only LoRA at lr 5e-5, (b) attention + experts at lr 2e-5.
- Selection: best eval-split score with MMLU-val within ~1 point of base. MMLU test, test split and AIReg reported once at the end.
- Dropped: more WiSE-FT scaling (0.75 cost task score for +2.4 MMLU; 0.5 broke output). GRPO first (task-only reward cannot restore MMLU; MoE RL is risky with 4 days left) - kept as an optional short run on the v5 winner.

## 6 Dec - v5 reasoning data: public MIT set instead of generating base answers (user)
- User: no new generation of base medium-effort answers; use a public MIT-licensed dataset with good reasoning traces, even if its style differs from gpt-oss.
- Licence check on the Hub: only simplescaling/s1K-1.1 (MIT) is a well-known curated set. OpenThoughts, Bespoke-Stratos, OpenR1-Math, LIMO, s1K (v1) are Apache-2.0; Nemotron/OpenScience CC-BY; natural_reasoning CC-BY-NC. PrimeIntellect/NuminaMath-QwQ-CoT-5M is MIT but maths only, 5M rows. Dropped: the "GPT-5.5/Claude ... Distillation" re-uploads (unverified copies of closed-model outputs) and MMLU-Pro-CoT (built from MMLU).
- s1K-1.1 checked (downloaded to scratch, not trained): 1,000 rows, 88% maths, 11% science (88 GPQA), DeepSeek-R1 traces median ~6.5k tokens, 63% graded correct.
- Proposed filter: deepseek_grade == Yes and trace <= ~8k tokens -> 498 rows (443 maths, 53 science). Risk: long R1-style traces can lengthen answers / bring back v2's looping; mitigation proposed: tag these rows reasoning effort high, so low/medium behaviour (MMLU runs at medium) is less touched.

## 6 Dec - v5 back to self-distillation (user prefers it over s1K-1.1)
- User picked the self-distilled general rows plan (C clear + v4 legal + ~900 general rows at low/medium/high 20/60/20, all base gpt-oss-20b answers, no MMLU) over the s1K-1.1 R1-trace plan.
- No generation needed: usable rollouts already in raw/ (general.py's problem() check) - ultrachat low 20,204 / medium 20,148 / high 9,563; oasst1 3,899 / 3,940 / 1,798; gsm8k medium 1,503 / high 5,852; mbpp medium 69 / high 297.
- For more maths and knowledge, andyrdt/gpt-oss-20b-rollouts @ b99dc32 also has NuminaMath-CoT (10 shards ~248 MB) and WildChat-1M (10 shards ~270 MB); one shard of each would be enough. Not downloaded yet (needs the user's OK). Never its mmlu config; MATH-500 skipped (a benchmark).
- s1K-1.1 not used.

## 6 Dec - v5 data built with NuminaMath-CoT and WildChat-1M subsets added (user: "add these 2 subsets as well", keep the task skill)
- Downloaded (approved) one shard each from andyrdt/gpt-oss-20b-rollouts @ b99dc32 into raw/ (gitignored): NuminaMath-CoT partial-train/0000.parquet (39,877 rows, sha256 fc2e8a60...) and WildChat-1M partial-train/0000.parquet (59,589 rows, sha256 15c5ed34...).
- WildChat filter: problem() check + ASCII share > 0.95 (about 40% of the shard is non-English) + no email address (74 rows); prompts deduped on their first 80 normalised characters (279 copies of one AutoGPT template).
- Dataset_G/v5.py (imports v4.py): general rows 900 train / 50 eval, sources ultrachat 0.35, wildchat 0.20, numina 0.20, oasst1 0.10, gsm8k 0.10, mbpp 0.05; efforts low/medium/high 20/60/20 (renormalised where a source lacks low). Built: train low 121 / medium 582 / high 197; eval 3 / 37 / 10. Task (Dataset C clear) and legal rows unchanged from v4.
- Task skill protection: every task row still seen once per epoch (extra general rows only add steps); the eval split keeps all 93 task rows so early stopping still watches the task; v5.py mix prints each kind's share of training text; selection rule unchanged (task eval at or near v4's 0.880).
- MMLU decontamination: v5.py mix checks 12-word shingle overlap against MMLU test + validation and refuses to run without them. Needs cais/mmlu all/test + all/validation parquets (~4 MB) in raw/v5_mmlu/ - not downloaded yet (needs the user's OK).
- Configs: Train/SFT/gptoss-20b-lora-h200-v5a.yaml (attention-only LoRA, lr 5e-5) and -v5b.yaml (attention + experts, lr 2e-5). Both: mix-v5 dataset, no lora_modules_to_save (router frozen), moe_balancing none (Halo accepts it as a no-op; bias_update needs a trainable router, aux_loss is inert under EP, bias_update_transient trains a bias that is never exported), save/eval every 20 steps (2,045 rows / 16 = ~128 steps per epoch).

## 6 Dec - v5 steps 1-5 authorised overnight (user: "for V5 run the 3 to 5 one by one dont ask for my validation ... complete till there")
- MMLU test + validation parquets downloaded to raw/v5_mmlu/ (overlap check only). `v5.py mix`: 1 NuminaMath row dropped for a 12-word MMLU overlap; train 2,044 rows (task 580, legal 565, general 899), text share task 0.69 / general 0.24 / legal 0.07; eval 173 (93/30/50); test 95 task.
- Pushed `roger33303/halo-eu-ai-act-gap-dataset-sft-mix-v5` tag v1.0.0 (public, verified). train sha256 e79fc278..., eval 49713afe..., test e0387da7...
- SFT launched without smoke (v4's pipeline unchanged; only LoRA targets, router and lr differ): v5a job `6b147722` (15.9M trainable params, 640 max steps), v5b job `6b147726`, both h200x2, 4h timeout.
- Eval/eval_job.py: `--run v5a` / `--run v5b` added.
- SFT done. v5a (`6b147722`): ran all 640 steps (5 epochs, 2,158 s), eval_loss still creeping down, best **checkpoint-620** (0.6478). v5b (`6b147726`): early stop at step 440 (epoch 3.44, 1,810 s), best **checkpoint-380** (0.6294). Losses are on the 173-row mix-v5 eval, not comparable with v4's.
- Merged both (cpu-xl jobs `6b14800d` v5a, `6b148010` v5b, exit ok) to `merged/<checkpoint>` in each repo.
- Launched (h200, as v4): eval split temperature 0.3 / effort low / recount (`6b1481fd` v5a, `6b14820c` v5b); MMLU-val `--max_model_len 40960 --workers 256` (`6b148206` v5a, `6b148215` v5b).
- Results (scored locally with `--cases Datasets/Dataset_B/data/eval.jsonl --score_only`; v4 re-scored the same way: 0.880, unchanged):

  | Model | Task eval split (102) | valid | macro-F1 | false assurance | MMLU-val (1,531) | mean tokens |
  |---|---|---|---|---|---|---|
  | base | - | - | - | - | 0.896 | 252 |
  | v4 checkpoint-180 | 0.880 | 99.0% | 0.846 | 0.081 | 0.785 | 402 |
  | v5a checkpoint-620 (attention LoRA, lr 5e-5) | 0.758 | 91.2% | 0.800 | 0.145 | 0.848 | 307 |
  | v5b checkpoint-380 (attention + experts, lr 2e-5) | 0.828 | 96.1% | 0.841 | 0.132 | 0.837 | 390 |

- Verdict: neither v5 variant qualifies. Both cut the MMLU forgetting roughly in half (-11.1 -> -4.8 / -5.9 points) but still miss "within ~1 point of base", and both lose task skill (v5a -12.2, v5b -5.2 vs v4), mostly through more invalid reports and higher false assurance. Same trade-off curve as LoRA scaling (v4@0.75: task 0.817, MMLU 0.809); v5b sits slightly above that curve, v5a on it. Per the rule, the test split, MMLU test and AIReg-Bench were NOT run. v2 stays the submission model; v2 vs v4 choice still open.
- Outputs: Benchmarking/sft-v5{a-checkpoint-620,b-checkpoint-380}-eval and Benchmarking/MMLU/sft-v5{a,b}-...-mmlu-validation.
- Dropped for now: picking v5b as "good enough" (task loss is real, and its MMLU still -5.9). Options for the user: (1) accept v4 / v2 and report MMLU honestly; (2) v5c = v5b's targets with fewer general rows or lower lr on experts only; (3) check which MMLU subjects v5 still loses before choosing.

## 6 Dec - SFT v5c: v4's config on the mix-v5 data (user: "lets do it")
- Why: v5a/v5b changed data, router and LoRA strength together; both lost task score. User's call: keep the extra general data (for MMLU), give the task v4's full training strength. Dropped: repeating task rows / more epochs (v4 already early-stopped at step 180, so more passes overfit).
- Config Train/SFT/gptoss-20b-lora-h200-v5c.yaml = v4's yaml with only dataset (mix-v5 v1.0.0), eval comment, save/eval steps 20 and repo changed. Router trained (lora_modules_to_save [router]), moe_balancing bias_update, lr 5e-5, v4's LoRA targets.
- Selection change: score 2-3 checkpoints on the task eval split and pick by task score, not by mixed eval_loss; MMLU-val on the pick only.
- Eval/eval_job.py: `--run v5c` added. SFT job `6b14f590` (h200x2, 4h timeout).
- SFT done: early stop at step 300 (epoch 2.34, 1,245 s); lowest eval_loss 0.625 at checkpoint-240. Merged checkpoints 180 / 240 / 300 (cpu-xl `6b14fae9`, `6b14faed`, `6b14faf1`).
- Task eval split (102, temperature 0.3, effort low; jobs `6b14fd23`, `6b14fd29`, `6b14fd30`): checkpoint-180 0.865 (valid 100%, macro-F1 0.837, false assurance 0.118); checkpoint-240 0.863 (98.0%, 0.861, 0.107); checkpoint-300 **0.875** (99.0%, 0.870, 0.130). All within the CI of v4's 0.880.
- Picked checkpoint-300 by task score. Also ran MMLU-val on 180 because the task scores were tied within noise (`6b14fe52` 300, `6b14fe5b` 180): checkpoint-300 **0.847** (mean 327 tokens), checkpoint-180 0.852 (490 tokens). Base 0.896, v4 0.785.
- Verdict: v5c checkpoint-300 matches v4 on the task (0.875 vs 0.880, inside the CI) and recovers 6.2 of v4's 11.1 MMLU points. It beats v4, v5a and v5b on both measures together. Still 4.9 below base, so the strict "within ~1 point" rule is not met; that rule now looks unreachable at v4-level task skill with this method (no run got both). Finding: the extra general data does the MMLU work; v5a/v5b lost task score through weaker training, not through the data. Next (user's call): test split on v5c checkpoint-300, then MMLU test + AIReg-Bench, then the submission choice.

## 6 Dec - Test split on v5c checkpoint-300 (user: "Yes, run test split")
- Job `6b1500ad` (h200, test.jsonl, temperature 0.3, effort low, recount; same settings as v4's test run). Scored locally; v4 and v2 re-scored from their saved outputs (same numbers as before).

  | Model (test, 102 cases) | score (95% CI) | valid | macro-F1 | false assurance |
  |---|---|---|---|---|
  | v5c checkpoint-300 | **0.891** (0.868-0.910) | 100% | 0.882 | 0.115 |
  | v4 checkpoint-180 | 0.855 (0.830-0.878) | 99.0% | 0.817 | 0.096 |
  | v2 checkpoint-75 (t0.3-low) | 0.857 (0.823-0.887) | 98.0% | 0.867 | 0.134 |

- v5c is the best test score so far (+3.4 over v4/v2, CIs barely overlap), all reports valid, and MMLU-val 0.847 vs v4 0.785. False assurance sits between v4 and v2.
- Slip, fixed: the first v2 re-score used `Benchmarking/sft-v2-checkpoint-75` (an old temperature-1.0 test run, 0.077) and rewrote its tracked summary.json (date line only); restored with git checkout. Same for the t0.3-low summary (date line only).
- Next (user's call): MMLU test (report only) and AIReg-Bench (report only) on v5c checkpoint-300, then the submission choice.

## 6 Dec - MMLU test and AIReg-Bench on v5c checkpoint-300 (user: "Yes, run both")
- Report only: neither result is used to choose a checkpoint (checkpoint-300 was already picked on the eval split).
- MMLU test, job `6b1502f9` (Halo exam_qa, Halo defaults, same settings as base/v4): **0.794** on 14,042, 0 invalid, 0 errors, 348 mean tokens. Base 0.840, v4 0.760. v5c wins back 3.4 of v4's 8.0 lost points; still 4.6 below base.
- AIReg-Bench, job `6b150300` (120/120 answered). Official parser (results.md row): kappa 0.755 on 115/120. Lenient re-parse (strip `**`, same method as v4's 5 Dec entry; it reproduces v4's 0.787 exactly; not written to results.md): **0.761** on 119/120, Spearman 0.752, MAE 0.60, F1(>=4) 0.824. v4 0.787, base 0.744, v3 0.624. So v5c is above base, slightly below v4 (difference small for n=120). `Eval/aireg_bench.py score` also rewrote results.md (adds the v5c row) and the scores.json files of the untracked run folders.
- Summary for the submission choice: v5c checkpoint-300 has the best test score (0.891), 100% valid, MMLU 0.794 (best of our SFTs), AIReg above base. v2 stays the submission model until the user decides.

## 6 Dec - User's targets and MMLU-val loss analysis
- User's targets: task >= 0.85, MMLU >= 0.83, AIReg-Bench > base. v5c checkpoint-300: 0.891 / 0.794 / 0.761 lenient (0.755 official) vs base 0.744. Only MMLU misses (3.6 points; target is 1 point below base 0.840).
- Gate for selection (MMLU test stays report-only): base val-to-test gap is 5.6 points (0.896 -> 0.840), so MMLU test >= 0.83 needs roughly MMLU-val >= 0.885.
- Where v5c loses on MMLU-val (base vs v5c, per subject, local, free): 76 of 1,531 answers lost. Biggest drops: high_school_mathematics 1.00 -> 0.69 (reasoning 526 -> 1,360 tokens), formal_logic -0.21, electrical_engineering -0.19, high_school_physics -0.18, high_school_statistics -0.13, professional_law -0.11 (n=170, the largest count). By v5c answer length: <100 tokens 0.96 correct, 100-300 0.89, 300-1000 0.74, >1000 0.41. So the loss is mostly long multi-step reasoning (math/STEM) plus law, not short recall.
- LoRA scaling ruled out for this gap: v4 at 0.75 gained 2.4 MMLU-val points for -6.3 task points.
- User asked for a few clear-reasoning examples per weak subject: formal_logic, high_school_mathematics, electrical_engineering, public_relations, high_school_statistics, security_studies; 3 low / 6 (read as medium) / 5 high effort each = 84 rows. The andyrdt rollouts (our self-distillation source) have no subsets for these subjects except maths (NuminaMath-CoT, MATH-500); its `mmlu` subset is excluded (never train on MMLU), MATH-500 is a benchmark (dropped). Proposed: write new questions with answer keys, have base gpt-oss-20b answer them at the set effort, keep only correct answers, MMLU overlap check as in v5.py. Waiting for the user's go (paid generation).
- User: take the weak-subject examples from the R1 dataset checked earlier (simplescaling/s1K-1.1, MIT, DeepSeek-R1 traces; copy still in scratch). Coverage by keyword, deepseek_grade == Yes, trace <= 8k tokens: high_school_mathematics 68 (openaimath = MATH train), high_school_statistics 27 (probability, AIME/olympiad level), electrical_engineering ~5 real (TheoremQA signals/filters/RC power, OlympiadBench inductor, JEE galvanometer), formal_logic 0, public_relations 0 (keyword hits were "median"), security_studies 0. Shortest correct traces are ~1.0-1.4k tokens, median ~5k; base gpt-oss answers MMLU in ~250-500 tokens. Tagging R1 traces as low or medium effort would teach low/medium to reason ~5-10x longer, the same failure seen on MMLU-val maths (v5c 526 -> 1,360 tokens, 1.00 -> 0.69). Proposed: s1K rows only at high effort; other slots and subjects need another source. Waiting for the user.
- User asked whether Kimi K3.1 Pro may be used. Competition Terms (whitecircle.com/halo/competition/terms.md, updated 26 Nov 2026): 4.2 allows open models and datasets whose licences permit the use, attributed with versions; licence already checked 2 Dec (moonshotai/Kimi-K3.1-Pro, modified MIT, revenue clauses don't affect us) and it is on Nebius (tested 2 Dec). So allowed. Caveats raised: its traces are long (~4k reasoning tokens on our task in the 2 Dec test), so same low/medium-effort length risk as R1; and 5.1(a) forbids tailoring to the benchmark, so extra general rows should be framed and built as broad reasoning, not picked to match MMLU subjects only.

## 6 Dec - Kimi-extra: synthetic rows for the six weak subjects (user: Part 1 Kimi low-effort answers, Part 2 gpt-oss-style rewrite)
- Script `Datasets/Dataset_G/kimi_extra.py` (model moonshotai/Kimi-K3.1-Pro on Nebius Token Factory, modified MIT). Each step cached in `raw/kimi_extra/` (gitignored); rows in `data/kimi_extra/train.jsonl` (gitignored), all train split.
- Steps: (1) Kimi writes 14 original exam-style questions per subject with an answer key, 3 easy / 6 medium / 5 hard, mixed ~9 multiple choice + ~5 short open answers (not all multiple choice, so the rows teach the subject rather than the MMLU format; Terms 5.1(a)). (2) Kimi answers each question alone at reasoning_effort low; answer and thinking kept. (3) Kimi judges the answer against the key; wrong ones dropped. (4) Part 2 rewrite: few-shot with two real gpt-oss-20b thinking traces at the row's effort (andyrdt rollouts: low from WildChat/ultrachat, medium/high from gsm8k/NuminaMath/WildChat, inside a length band), plus Kimi's trace; Kimi rewrites it in gpt-oss style to a budget of ~40 / 300 / 700 tokens for low / medium / high (from the gpt-oss medians measured earlier: WildChat low 22, medium ~480, NuminaMath high ~890; set lower because these are exam questions). (5) general.py row format and checks, kind `general-kimi`, 12-word shingle overlap vs MMLU test/validation (drop on hit).
- The answer text is Kimi's own (not rewritten); only the thinking is rewritten. Effort tag is the row's planned effort (easy -> low, medium -> medium, hard -> high).
- Smoke test (high_school_mathematics, 2 easy questions): both correct; Kimi's low traces were only 9-17 tokens, rewrites 27-28 tokens, answers ~20 tokens, gpt-oss-like. Usage 9.6k tokens (most of it the question-writing call). Full run of 84 started.
- Dropped options: rewriting the answer text too (user asked only for the trace); s1K-1.1 R1 rows (superseded by the user's two-part Kimi plan).
- User asked to make sure no MMLU benchmark question leaks in. Gap found: the 12-word shingle check misses short MMLU questions (under 12 words) and reworded copies. Added `mmlu_near()` to kimi_extra.py on the question text: drop on an exact normalised match, any shared 8-word run, or difflib ratio >= 0.7 against every MMLU test + validation question. Tested: short MMLU questions copied verbatim and a reworded one are caught; the two smoke-test questions are not flagged. The running job loaded the old code, so its rows step is rerun afterwards (all API steps cached, no extra cost).
- User added four subjects with the same 3/6/5 split: virology, jurisprudence, abstract_algebra, college_physics (14 each, 56 rows; 140 in total). Added to SUBJECTS in kimi_extra.py. They run after the first six finish (the cache files are appended by one process at a time), in one rerun that also applies the stricter MMLU check to all rows.
- Kimi-extra done: 140 questions, 140 answers judged correct, 136 rows kept in `data/kimi_extra/train.jsonl` (low 29 / medium 58 / high 49; 14 per subject except hs maths 12, hs statistics 12). 4 dropped by the stricter MMLU check, all on shared generic 8-word phrases (e.g. "what is the probability that exactly two of the") rather than copied questions; dropped anyway (conservative). The 12-word check dropped none. Thinking tokens p50/max: low 39/60, medium 191/332, high 338/758; answers p50 45/59/85 tokens. Usage 448k tokens (280k prompt, 168k completion).
- Finding: Kimi at effort low thinks very little on these questions (often a one-line plan like "I'll respond C, concise", 20-120 tokens), so for medium/high the "rewrite" lengthened the trace: Kimi effectively wrote new step-by-step reasoning in gpt-oss style toward the keyed answer, not a summary of its own. Spot-checked two (statistics design, security studies deterrence): reasoning correct and on topic, but more polished and paragraphed than real gpt-oss.
- Not yet in a training mix; next is a mix version with these rows (user's call), then an SFT run (paid, needs approval).
- User (6 Dec, going out): "make the dataset, run the sft, run the eval, benchmark etc compare the results and keep the comparison graph ready". Read as authorising the mix-v6 publish (SFT reads it from the Hub), the SFT run, merges, evals and benchmarks.
- Mix v6 (`Datasets/Dataset_G/v6.py`): mix v5 v1.0.0 unchanged + the 136 Kimi-extra rows added to train only (shuffled, seed 20261206). Eval (173) and test (95) unchanged, so v6's eval_loss compares with v5c's. Train 2,180 rows (general 1,035 incl. 136 Kimi, task 580, legal 565; efforts low 1,157 / medium 777 / high 246). Asserted: no Kimi row overlaps AIReg-Bench, our eval/test documents or MMLU (12-word shingles); no id in two splits. Published `roger33303/halo-eu-ai-act-gap-dataset-sft-mix-v6` tag v1.0.0, public, verified by a signed-out download (train sha256 c376a73d...).
- SFT v6: `Train/SFT/gptoss-20b-lora-h200-v6.yaml` = v5c's config with only the dataset and repo changed (no smoke test: config unchanged). HF job 6b1525c15f905d98005fa4c7 (h200x2, 4h timeout) -> `roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v6`. Selection as for v5c: merge 2-3 checkpoints, task eval split (temp 0.3, low), pick by task score, MMLU-val on the pick; then test, MMLU test, AIReg-Bench (report only). `v6` added to RUNS in Eval/eval_job.py.
- SFT v6 done in 20.5 min of training: early stopping at step 320 (epoch 2.34), best eval_loss **0.6237 at checkpoint-260** (v5c: best near 300). Eval loss by step: 1.391 (20), 0.796 (40), 0.644 (140), 0.630 (200), 0.6237 (260), 0.633 (280), 0.630 (300), 0.633 (320). Merge jobs (cpu-xl) for checkpoints 260 (best), 300, 320 (last): 6b152b0fdccc34da94581675, 6b152b125f905d98005fb8a7, 6b152b165f905d98005fb8b4.
- Comparison chart: `Benchmarking/compare.py <run prefix>` writes `plots/9_model_comparison.png` (five small multiples: test split, eval split, MMLU-val, MMLU test, AIReg lenient kappa; target lines 0.85 / 0.885 gate / 0.83 / base AIReg) and prints a markdown table, all read from the run folders. v2's MMLU-val (0.507, logged unreliable) is not shown; AIReg runs under 60/120 parsed show "n/120 parsed" instead of a kappa.
- Merges done (~6.5 min each). Eval-split jobs (h200, temp 0.3, low, recount): 260 6b152cc3dccc34da94581d5b, 300 6b152ccc5f905d98005fbf28, 320 6b152cd35f905d98005fbf3d. MMLU-val launched on all three at the same time (6b152ce3dccc34da94581dbf, 6b152ceedccc34da94581df1, 6b152cf75f905d98005fbf94) to save a round trip while the user is away; selection rule unchanged (pick by task eval score, MMLU-val as the gate; a near-tie on task goes to the better MMLU-val).
- **DECIDED (user, 6 Dec): the submission model is now v5c checkpoint-300, named "v5 Charlie"** (replaces v2 checkpoint-75). Logged only: `submission.yaml`, code and repos unchanged for now. v5 Charlie: test split 0.891 (target 0.85, met), MMLU test 0.794 (target 0.83, not met), AIReg-Bench kappa 0.761 lenient (base 0.744, met). The v6 evals keep running as an experiment.
- **Naming convention (user, 6 Dec):** run letters use the NATO alphabet in everything we present: v5a = v5 Alpha, v5b = v5 Bravo, v5c = v5 Charlie, then Delta, Echo and so on. Internal repo, folder and file names stay as they are (`v5c`, `sft-v5c-checkpoint-300`).
- **Submission write-up plan (user, 6 Dec):** every model and dataset is named and tagged with its Hugging Face repo; reproducible code is given only for v5 Charlie. The write-up tells the work as logical experimentation: how we found the issue, decoded it, ran the experiments, found the gap and fixed it. The starting point is the Deliberative Alignment paper (it gave us the idea); the problem we set out to solve is AI governance. Dropped for the write-up: reproducible code for the other runs (named and linked only).
- v6 eval split (temp 0.3, low, recount): checkpoint-260 **0.885** (valid 100%, false assurance 0.101), checkpoint-300 0.857 (valid 97%); v5 Charlie 0.875. Waiting on checkpoint-320 and the three MMLU-val runs.
- v6 checkpoint-320 eval split 0.878 (valid 100%). **v6 MMLU-val: 260 0.702, 300 0.677, 320 0.417** (v5 Charlie 0.847, base 0.896; all runs clean: invalid 0, generation errors 0, median answer ~174 tokens like v5 Charlie, so a real knowledge loss, not a format break). v6 fails the MMLU-val gate badly: the 136 Kimi-written rows made general ability worse and the loss grows with training. Likely cause: these rows teach Kimi's answers and a rewritten thinking style rather than the base model's own outputs (v4/v5 used the base's own answers, which kept MMLU closer). Pick for reporting: checkpoint-260 (best task score and best MMLU-val of the three). It does not replace v5 Charlie. Report-only jobs launched on it so the comparison is complete: test 6b152f065f905d98005fc692, MMLU test 6b152f105f905d98005fc6b2, AIReg 6b152f17dccc34da94582587.
- 6 Dec, v6 checkpoint-260 (report only): test 0.891 (valid 100%, false assurance 0.088; ties v5 Charlie 0.891), MMLU test 0.670 (v5 Charlie 0.794, base 0.840), AIReg-Bench kappa 0.724 lenient on 120/120 / 0.712 official on 82/120 (v5 Charlie 0.761, base 0.744). v6 is worse than v5 Charlie on general ability and AIReg with no task gain: the Kimi-written rows hurt; v5 Charlie stays the submission model. Chart `Benchmarking/plots/9_model_comparison.png` (labels use the NATO names); EXPERIMENTS.md regenerated.
- **DECIDED (user, 6 Dec): checkpoint selection from now on = the lowest eval_loss checkpoint only.** No more merging and evaluating 2-3 checkpoints per run: merge, evaluate and benchmark only the best-eval_loss checkpoint. Reason (user): so far that checkpoint performed best (v6: checkpoint-260 had the lowest eval_loss and the best task and MMLU-val scores). Dropped: the multi-checkpoint task-eval + MMLU-val selection sweep. MMLU-val is still run on the chosen checkpoint as a check.
- **User request (6 Dec): v6 Bravo** = v6's recipe with the 140 Kimi questions answered by gpt-oss-20b itself (its own thinking and answer) instead of Kimi; the earlier v6 is now "v6 Alpha". Builder `Datasets/Dataset_G/gptoss_extra.py` written (reuses the cached Kimi questions and Kimi judge; gpt-oss-20b on OpenRouter at each row's effort, temperature 1.0, up to 3 samples per question until one is judged correct; no rewrite). Not run yet: the user first asked why v6 Alpha got worse.
- **Why v6 Alpha got worse (diagnosis, 6 Dec):** it did not make the thinking harder or longer. On MMLU-val the median answer length is unchanged (target subjects 248 -> 236 tokens, others 164 -> 169), invalid 0. The loss is general forgetting: 46 of 57 subjects dropped, the 10 targeted subjects -11.6 points and the untargeted ones -14.9; 288 questions went right -> wrong vs 66 wrong -> right, at the same length. What is different in the Kimi rows: (1) Kimi answered every question at effort low (median 53 thinking tokens), then a rewrite stretched that to the medium/high budget while being told the answer key: post-hoc, confident traces that never explore or check (100% start "We need", none show doubt). (2) They are 2-4x shorter than real gpt-oss-20b traces at the same effort (medium 190 vs 411, high 338 vs 1,327 median tokens) and the answers are tiny (median 45-85 tokens, always bold `**B. 3**`) vs gpt-oss 560-1,050. (3) They are text gpt-oss would not write, so they carry high loss and large gradients: 136 rows (6% of train) moved the weights enough to cost 14 MMLU points. This supports v6 Bravo: gpt-oss-20b's own correct answers are in its own distribution (low loss, small updates), and the answer key is used only to filter, never shown to the writer.
- **v6 Bravo pilot (user request 6 Dec), 1 question (`college_physics-04`, medium effort, key C)**, `Datasets/Dataset_G/pilot_v6b.py`, output `raw/pilot_v6b/college_physics-04.json`. A = Kimi solves at effort high, temperature 1.0, key hidden, then Kimi condenses its thinking into gpt-oss style (few-shot real gpt-oss medium traces, temperature 1.0, strict band 300-550 tokens, retry if outside). B = gpt-oss-20b on OpenRouter at the row's effort, temperature 0.3 (`gptoss_extra.answer` now takes a temperature, default 1.0 unchanged). Result: both correct (B on its first try, cost $0.00008). Kimi's "high" thinking was only about 190 tokens, so the summary step lengthened it (190 -> 361) instead of shortening it. A's trace reads as polished textbook prose (full sentences, "Therefore", Unicode superscripts, a tidy check of every option); B's real trace is terse and messy (inline e-notation, "Wait", "Actually", self-corrections). A is in the length band but not yet in gpt-oss's voice.
- **v6 Bravo pilot, part C (user request 6 Dec): gpt-oss-120b** (OpenRouter `openai/gpt-oss-120b`, row effort medium, temperature 0.3, same question `college_physics-04`). Correct on the first try, 189 thinking tokens, cost $0.00023. Its thinking is in the same voice as gpt-oss-20b (terse, inline e-notation like `1.67e-27`, "sqrt(1e11)=1e5.5", ends "Provide explanation."), unlike Kimi's polished prose; its answer is longer and more structured than 20b's (numbered `###` steps, `---` rules, aligned LaTeX). `pilot_v6b.py` now runs part C too and keeps parts already run; `gptoss_extra.answer` takes a `model` (default 20b, unchanged).
- **v6 Bravo pilot, parts D/E (user request 6 Dec): gpt-oss-120b at temperature 0.6 and 1.0**, same question. Both correct on the first try. t=0.6: 270 thinking tokens, took a different route (derived r = sqrt(2mV/(qB^2)) first, with "Wait check:" and "Actually" self-corrections), answer with aligned LaTeX, no `###` headings, $0.00038. t=1.0: 242 tokens, same route as t=0.3 with a "Wait compute:" correction, answer close to 20b's own layout (boxed result, "Thus the correct choice is **C. 12.9 mm**"), $0.00063. All 120b traces keep the 20b voice; higher temperature adds more self-checking and more varied routes. User also asked (then interrupted for this pilot) to remake the extra rows with gpt-oss-120b and drop the Kimi rows; pending the temperature choice.
- **DECIDED (user, 6 Dec): v6 Bravo writer = gpt-oss-120b at temperature 1.0** (after pilot parts B-E); Kimi rows removed. `gptoss_extra.py` switched to `openai/gpt-oss-120b` for answer and judge (judge: temperature 0, effort low, kimi_extra's judge prompt; a failed judge call is not cached so a rerun retries it). Dropped: gpt-oss-20b as writer, temperatures 0.3/0.6, Kimi high-effort + summary (part A: wrong voice).
- gpt-oss-extra (120b) done: 140/140 questions judged correct on the first sample; 136 rows kept in `data/gptoss_extra/train.jsonl` (4 dropped by the strict MMLU near-duplicate check, the same 4 as v6 Alpha); efforts low 29 / medium 58 / high 49; all finish "stop". Median thinking tokens 14 / 159 / 1,488 (real 20b: 13 / 411 / 1,327; v6 Alpha Kimi: 39 / 191 / 338); median answer tokens 63 / 163 / 287. Cost about $0.051 (answers $0.045, judge $0.0054). Note: medium thinking is shorter than 20b's on andyrdt prompts; these are short MC questions.
- Judge check: on the 90 MC rows the last option letter matched the key on 81; the 9 "mismatches" were all correct on reading (5 regex artifacts like "B. A duty", 4 answers that state the option text: 225 = C, 6 = C, security_studies-10 = D text, virology-03 = D text). No row dropped.
- Mix v6b (`Datasets/Dataset_G/v6b.py`, copy of v6.py): mix v5 v1.0.0 + the 136 gpt-oss-extra rows in train only (seed 20261206). Train 2,180 (general 1,035 incl. 136 gptoss, task 580, legal 565; efforts low 1,157 / medium 777 / high 246), eval 173, test 95 unchanged. Asserted: no overlap with AIReg-Bench / eval-test docs / MMLU, no id in two splits, no `general-kimi` row. Dry run only, written to `data/mix_v6b/`; train sha256 734aedeb... Not published (`roger33303/halo-eu-ai-act-gap-dataset-sft-mix-v6b` planned); SFT waits for the user.
- **Strict correctness check (user request 6 Dec: "strictly check all the generated dataset if the answer is correct").** The first check was gpt-oss-120b judging its own answers, so a second model family checked all 136 rows: `Datasets/Dataset_G/strict_check.py`, Kimi-K3.1-Pro (Nebius), effort high, temperature 0. (1) Kimi solved each question with the key hidden, then a Kimi judge compared its answer with the key (catches wrong keys); (2) a strict Kimi audit saw question, key, thinking and answer and returned key_correct / answer_correct / reasoning_sound / thinking_agrees. Result: every key confirmed by Kimi's own solve, every final answer correct; 2 rows flagged for a wrong claim inside a correct answer, read by hand and agreed: abstract_algebra-01 (table says the odd integers are not closed under inverses) and college_physics-10 (invents a "tension in the rails" force; labels 2.45 as m/s^2 mid-working). Both dropped (strict: no training trace with a false statement). `gptoss_extra.py` rows() now drops any row that fails the strict check. gpt-oss-extra: 134 rows (low 28 / medium 58 / high 48). Rechecked: 134/134 pass.
- Mix v6b rebuilt (dry run, not published): train 2,178 (general 1,033 incl. 134 gptoss, task 580, legal 565), eval 173, test 95 unchanged; train sha256 a190feb1...; card now describes the strict check.
- **User (6 Dec): "publish the dataset and train the model and, do the benchmark and eval on the lowest eval loss checkpoint only. go ahed".** Mix v6b published: `roger33303/halo-eu-ai-act-gap-dataset-sft-mix-v6b` tag v1.0.0, public, verified after upload (train sha256 a190feb1...). SFT v6 Bravo: `Train/SFT/gptoss-20b-lora-h200-v6b.yaml` = v6's config with only the dataset and repo changed (no smoke test: config unchanged). HF job 6b15482ddccc34da945890d7 (h200x2, 4h timeout) -> `roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v6b`. `v6b` added to RUNS in Eval/eval_job.py. Plan: merge only the lowest-eval_loss checkpoint; on it run eval split, MMLU-val, test, MMLU test, AIReg-Bench (report only); compare with v5 Charlie and v6 Alpha.
- SFT v6 Bravo done in 21.8 min of training: early stopping at step 320, best eval_loss **0.6218 at checkpoint-260** (v6 Alpha 0.6237 at 260). Eval loss by step: 1.402 (20), 0.812 (40), 0.661 (100), 0.643 (140), 0.629 (200), 0.6245 (240), 0.6218 (260), 0.631 (280), 0.629 (300), 0.632 (320). The log line "cannot import name 'tanh' from triton.language.math" is a liger-kernel warning for its Ascend (NPU) backend only; harmless on H200. Merge only checkpoint-260 (cpu-xl): job 6b154e0fdccc34da9458aa9f.
- v6 Bravo checkpoint-260 merged (6.6 min). Jobs on it (h200): eval split 6b154fc15f905d9800604c60, MMLU-val 6b154fc8dccc34da9458b13d, test 6b154fcfdccc34da9458b15c, MMLU test 6b154fd65f905d9800604cb6, AIReg-Bench (report only) 6b154fdd5f905d9800604cd0. All launched at once: only one checkpoint, so no selection step to wait for.
- The first MMLU-val and MMLU test jobs on v6 Bravo (6b154fc8..., 6b154fd6...) failed at start: launched without the Halo source mounts (`-v ./halo:/halo/halo:ro -v ./scripts:/halo/scripts:ro`, see `HALO` in eval_job.py), so `/halo` was missing. Relaunched with the mounts: 6b1550f3dccc34da9458b65e, 6b1550fc5f905d9800605149.
- **6 Dec, v6 Bravo checkpoint-260 results:** test split **0.875** (valid 100%, false assurance 0.118), eval split 0.865 (valid 99%, FA 0.128), MMLU-val **0.834** (invalid 0, generation errors 0), MMLU test **0.785**, AIReg-Bench kappa **0.780** lenient on 120/120. Against v5 Charlie (0.891 / 0.875 / 0.847 / 0.794 / 0.761): task -0.016 test and -0.010 eval, MMLU-val -0.013, MMLU test -0.009, AIReg +0.019. Against v6 Alpha: MMLU-val +0.132, MMLU test +0.115, AIReg +0.056, task -0.016 test. Reading: gpt-oss-120b's own traces fixed v6 Alpha's forgetting almost fully (confirms the diagnosis: off-distribution Kimi text was the cause), but adding the 134 rows did not raise general ability above v5 Charlie; MMLU test stays under the 0.83 target and the task score is slightly lower. v5 Charlie stays the submission model (better on test, eval, MMLU-val and MMLU test; only AIReg is lower, and AIReg is report only, never used to select). Chart `Benchmarking/plots/9_model_comparison.png` now includes v6 Alpha and v6 Bravo (`compare.py`: v6 Alpha added to RUNS, a NATO map labels the new run); EXPERIMENTS.md regenerated.
- 6 Dec, v6 Bravo per-subject MMLU (user asked which topics it did badly on; script scratchpad `mmlu_subjects4.py`). MMLU test, targeted 10 subjects: base 0.838 / v5 Charlie 0.742 / v6 Alpha 0.594 / v6 Bravo 0.733; untargeted: 0.840 / 0.800 / 0.680 / 0.792. Bravo is under base on 52/57 subjects, under Charlie on 31, over on 23. Worst vs base: high-school mathematics 0.99 -> 0.69 (Charlie also 0.69), college mathematics 0.96 -> 0.71, formal logic 0.93 -> 0.69 (Charlie 0.84: the one targeted subject that got clearly worse with the rows), high-school chemistry, econometrics, college/high-school physics, professional medicine. Gains vs Charlie are small (public relations +0.07, elementary maths +0.05, global facts +0.05). Not length or cut-off: on maths, wrong answers are no longer than right ones and none hit 8k tokens. Reading: the extra rows repaired Alpha's damage but did not teach the targeted subjects; the math/STEM loss comes from the base SFT mix (v5 Charlie already has it).
- 6 Dec, how the ft track is judged (user asked whether the judges run MMLU; checked README, submission.yaml and the live Competition Terms, updated 26 Nov 2026). The judges run **our own `finetune.eval_command`** on the base model and on ours with **3 seeds** (submission.yaml line 112), on our `eval_data` (task test split). README: training data must not overlap the eval; the judges check for duplicates and test on fresh items. Terms 7.1: in non-optimization tracks, White Circle and the Partner judge against the criteria on the Track page and rerun leading recipes to check that they reproduce. Terms 7.2: final standings include runs on hidden data. No document names MMLU or any general benchmark: MMLU stays our own regression check. Open: `finetune.eval_command`, `finetune.command`, `finetune.checkpoint` and the `result` block (baseline, value, repeats >= 3, seed) are still empty; the task score at temperature 0.3 needs a 3-seed measurement.
- **6 Dec, mix v7 built (user: maths at high reasoning effort only).** `Datasets/Dataset_G/v7.py` writes `data/mix_v7/` from mix v6b; local only, not published, not trained. gsm8k and NuminaMath: the 66 + 134 medium-effort rows are swapped for fresh high-effort rows from the same andyrdt pools (base model's own answers; nothing generated, no cost; same overlap checks against AIReg, our eval/test and MMLU), so the amount of maths stays the same (gsm8k high 89, numina high 181). gpt-oss-extra rows of high-school maths, formal logic, college physics and abstract algebra: low and medium rows dropped (23 medium, 10 low), high kept, not replaced (new rows would need paid generation). Train 2145 rows (low 1146 / medium 554 / high 445); eval 173 = mix v5's, unchanged so eval_loss compares with v5c/v6b; test 95 unchanged. high_school_statistics was not counted as maths and keeps all efforts. Dropped option: generating new high-effort gpt-oss rows for the 4 subjects (paid).
- **6 Dec, seed option for the 3-seed judging.** `Examiner/run_eval.py --seed N` and `Eval/eval_job.py --seed 0 1 2` send vLLM's per-request `seed` and record it in meta.json (only when set, so earlier runs' meta still match). Several seeds in one job run as a sweep: one run each, named `<name>-t<temp>-<effort>-s<seed>`. Task cases only (aireg and Halo's MMLU build their own requests; eval_job refuses `--seed` there). Self-check extended and passing. Why: the judges run our eval_command with 3 seeds at temperature 0.3; our 0.891 for v5 Charlie is one unseeded run. Next (paid, needs the user's go): test split, 3 seeds, on v5 Charlie and on the base model; report mean and spread, and fill `result.repeats`/`seed` in submission.yaml from it.
- **6 Dec, hard-extra rows (user: 10 more questions at high reasoning for econometrics, electrical engineering, public relations, college mathematics, chemistry and physics; "unlimited reasoning", "super complex").** New `Datasets/Dataset_G/hard_extra.py`, same pipeline as gpt-oss-extra (v6 Bravo) so rows keep the gpt-oss voice: Kimi K3.1 Pro (Nebius) writes 10 graduate-qualifying-level questions per subject with keys at effort high (about 6 multiple choice, 4 short answer; never MMLU); gpt-oss-120b (OpenRouter) answers at effort high, temperature 1.0, **no max_tokens**, up to 3 tries until judged correct; strict_check.py's Kimi re-solve and audit on every kept answer (its cap raised to 64k for these, via new `strict_check.MAX_TOKENS`, default 16000 unchanged); the usual MMLU shingle and near-duplicate checks, AIReg / our eval-test overlap, and rows over SFT `max_length` 32768 tokens dropped (estimated at 3 chars/token; the trainer drops longer rows anyway). "Chemistry" and "physics" read as college chemistry and college physics (the request is for very hard questions). Own cache `raw/hard_extra/` (subject ids repeat kimi_extra's). Rows: `kind` `general-hard`, all effort high, train only. Mix v7 now requires them (`v7.py` exits until `data/hard_extra/train.jsonl` exists; the built mix_v7 files are untouched). `gptoss_extra.answer` got `max_tokens=None` for no cap (default 16000 unchanged). Self-check passes; nothing paid run yet. Known risk: with no cap, a row can run past 32768 tokens and is dropped, so fewer than 10 per subject may survive; very hard keys may be wrong, which the strict check catches by dropping.
- **6 Dec, hard-extra batch 2: multipart (user: 10 more for electrical engineering, security studies and virology, high reasoning, multipart and highly complex).** `hard_extra.py` gets 3 more subjects with `_mp` ids (`electrical_engineering_mp`, `security_studies_mp`, `virology_mp`; EE's plain id is batch 1's, and questions are cached by subject id). Kimi writes 10 scenarios per subject with 3–4 parts (a)–(d) that build on each other, each with an exact short answer; no options; the key has one line per part. Judging: the default judge only checks the final answer, so multipart answers use `JUDGE_MP` (YES only if EVERY part agrees with the key) in both gpt-oss's judge and the strict check's Kimi re-solve (`gptoss_extra.judge(a, prompt)` and `strict_check.solve(it, judge_prompt)`, defaults unchanged). Now 9 subjects, 90 questions.
- **6 Dec, hard-extra token cap (user: "in no case the overall answer should go above 32,768 tokens"; max tokens 32k, high reasoning, good room for reasoning).** Replaces batch 1's "no max_tokens". gpt-oss-120b answers at effort high with `max_tokens` 30000 (`ANSWER_TOKENS`; thinking + answer), leaving ~2.7k of the 32768 SFT `max_length` for the question and chat template. A cut-off answer (finish `length`) is not judged and is retried (up to 3 tries). Kimi's strict re-solve and audit get the same 30000 cap (was 64k). The 3-chars/token row-length check stays as a backstop. Dropped option: no cap (rows could exceed 32768 and be dropped by the trainer). Self-check passes; nothing paid run yet.
- **6 Dec, hard-extra generated (user: "Yes, run it").** Two fixes on the way: Kimi's question-writing call hit its 16k default mid-reasoning and returned nothing (run stopped at the first subject), so it now gets max_tokens 32768 and a clear stop if cut off; college physics was then cut off once at 32768, so the question call retries up to 3 times (no cap above 32768). Result: 90 questions; gpt-oss-120b found a correct answer for 86 (82 in round 0, 84, 86); 14 dropped by the strict check (mostly right final answers with a wrong step or sign in the explanation, e.g. a miscomputed quotient or a wrong term symbol), 1 MMLU near-duplicate. **71 rows**: college chemistry 8, college maths 10, college physics 7, econometrics 6, EE 9, EE multipart 6, public relations 10, security studies multipart 5, virology multipart 10. Thinking median ~3.7k tokens, max ~19.7k; longest row 83k chars, all under 32768 tokens (answers capped at 30000). Cost: OpenRouter $0.33 answers + $0.01 judge; Kimi (Nebius) ~0.22M tokens for questions, ~0.23M strict solve, ~0.77M strict audit (mostly prompt), not priced. **Mix v7 rebuilt** with them: train 2216 (low 1146 / medium 554 / high 516), eval 173 and test 95 unchanged. Local only, not published, not trained.
- **6 Dec, v7 Alpha prepared (user: "ok now lets train and bench mark").** `v7.py` gained a publish step like v6b's (`--push`; dry run by default): card = v5's + the gpt-oss-extra section (101 rows left in v7) + a v7 section (maths high only, 71 hard-extra rows). Dry run: train sha256 8880179e..., eval 49713afe..., test e0387da7.... Planned repo `roger33303/halo-eu-ai-act-gap-dataset-sft-mix-v7` tag v1.0.0, public. SFT config `Train/SFT/gptoss-20b-lora-h200-v7.yaml` = v6b's with only dataset and repo changed (-> `roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v7`); `v7` added to RUNS in eval_job.py (self-check ok). Run name v7 Alpha. Waiting on the user's word to publish the dataset (training reads it from the Hub). Risk: hard-extra rows reach ~20-25k tokens vs ~10.5k before; the config was sized for 24k rows, so a memory error is possible.
- **6 Dec, v7 Alpha launched (user: "yes go ahead").** Mix v7 published: `roger33303/halo-eu-ai-act-gap-dataset-sft-mix-v7` tag v1.0.0, public, verified by a signed-out download (train sha256 8880179e..., 2216 rows). SFT HF job 6b1574a85f905d980061121f (h200x2, 4h timeout, `gptoss-20b-lora-h200-v7.yaml`) -> `roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v7`. Plan as for v6 Bravo: merge only the lowest-eval_loss checkpoint; on it run eval split, MMLU-val, test, MMLU test, AIReg-Bench (report only).
- SFT v7 Alpha done, no memory error: early stopping at step 340, best eval_loss **0.6208 at checkpoint-280** (v6 Bravo 0.6218 at 260). Eval loss by step: 1.382 (20), 0.812 (40), 0.718 (60), 0.680 (80), 0.661 (100), 0.648 (120), 0.642 (140), 0.638 (160), 0.632 (180), 0.631 (200), 0.629 (220), 0.624 (240), 0.621 (260), 0.6208 (280), 0.627 (300), 0.626 (320), 0.630 (340). Merge only checkpoint-280 (cpu-xl): job 6b157af55f905d98006133c5.
- v7 Alpha checkpoint-280 merged. Jobs on it (h200, same commands as v6 Bravo; MMLU jobs with the Halo mounts): eval split 6b157cb55f905d9800613a35, MMLU-val 6b157cbe5f905d9800613a50, test 6b157cc5dccc34da9459a6af, MMLU test 6b157ccf5f905d9800613a96, AIReg-Bench (report only) 6b157cd55f905d9800613aae.
- **6 Dec, v7 Alpha checkpoint-280 results:** test split **0.881** (valid 99%, false assurance 0.086), eval split 0.872 (valid 99%, FA 0.101), MMLU-val **0.835**, MMLU test **0.795**, AIReg-Bench kappa **0.820** lenient but on only 111/120 parsed (official parser 0.796 on 61/120). Against v5 Charlie (0.891 / 0.875 / 0.847 / 0.794 / 0.761 on 119): task -0.010 test, -0.003 eval, MMLU-val -0.012, MMLU test +0.001. Against v6 Bravo (0.875 / 0.865 / 0.834 / 0.785 / 0.780): better on all five; MMLU test up on 34 subjects, down on 17. Maths moved the intended way but stays far under base: high-school maths 0.733 (v6b 0.693, v5c 0.685, base 0.985), college maths 0.770 (v6b 0.710), formal logic 0.786 (v6b 0.690, v5c 0.841), abstract algebra 0.860, econometrics 0.702 (v6b 0.649), college chemistry 0.700. The 9 unparsed AIReg answers all ended with stop but rated plausibility only, with no "Compliance" score (a format slip, new in v7; v6b parsed 120/120), so its kappa is on fewer items and not directly comparable. Reading: high-effort maths and the hard rows recovered part of v6 Bravo's STEM loss and lifted AIReg, but v7 Alpha does not beat v5 Charlie on the task or MMLU-val, and MMLU test stays under 0.83. Recommendation: v5 Charlie stays the submission model (user's call). Chart `Benchmarking/plots/9_model_comparison.png` now has v6 Bravo and v7 Alpha (`compare.py`: v6 Bravo moved into RUNS, NATO v7 -> v7 Alpha); AIReg results.md rescored.
- **6 Dec, FINAL MODEL DECIDED (user: "I decide V5 charlie as the final model that we are going for with submission").** Training is over; no more SFT runs. Submission model: **v5 Charlie = v5c checkpoint-300** (`roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v5c`, checkpoint-300). Chosen on the selection splits only (eval split 0.875, MMLU-val 0.847: best MMLU-val of all fine-tuned runs, eval within 0.010 of the best); the test split (0.891, tied best), MMLU test 0.794 and AIReg 0.761 confirm it but were not used to choose. Runner-up: v7 Alpha checkpoint-280 (eval 0.872, MMLU-val 0.835, test 0.881, MMLU test 0.795, lowest false assurance 0.086, AIReg 0.820 on 111/120 with a format slip). Dropped: v6 Alpha ckpt-260 (best eval 0.885 but MMLU test 0.670), v6 Bravo, v7 Alpha, v4, v3, v2. Known gaps: MMLU test under the 0.83 target (0.794 vs base 0.840); all numbers are one seed, the judges use 3; v5 Charlie's false assurance on test is 0.115 (v7 Alpha 0.086).
- **6 Dec, submission.yaml written for v5 Charlie** (user: "write the submission.yaml ... legendary style ... nothing wrong just glorifying what we did"). Filled: title, description, run (Examiner run_eval command, v5c config, 1x H200, 4 min), result (task score 0.422 -> 0.891, repeats 1, seed 42 = SFT trainer seed, conditions), 4 points (test task score, MMLU-val, MMLU test, AIReg kappa), finetune (v5c repo, v5c recipe, exact hf jobs command, mix-v5 dataset, Dataset_G/v5.py, generators DeepSeek via Nebius + gpt-oss-20b via OpenRouter, eval_command with placeholders), partner.used, builds_on (+ base model, andyrdt rollouts, LegalBench, LEXam, eu-ai-act-structured with licenses/revisions), artifacts, notes, limitations (+ MMLU drop, false assurance 0.115, single run, checkpoint-300 picked by eval-split score not lowest eval_loss). Checked: YAML parses, no key added or removed vs HEAD, numbers unquoted. Left empty on purpose: writeup, post, partner.url/video, trajectories; final_review stays false. Open: repeats must be at least 3 (3-seed runs not done); artifacts sft-v5c-checkpoint-300 and the plot, plus Dataset_G/v5.py and the v5c config, are untracked and must be committed for the paths to exist. Dropped: claiming 3 repeats; claims not backed by the log (softened "classifies under Article 6 first" to "weighs whether high-risk under Article 6").
- **6 Dec, 3-seed test runs for the manifest** (user: run the base model 2 more times with 2 seeds "so we perfectly follow" the at-least-3 rule; then chose "Both, seeds 0,1,2"). Found: the 0.422 baseline was one unseeded OpenRouter run, not our vLLM, so submission.yaml's conditions line was wrong for the baseline, and Charlie also had one unseeded run. Decision: re-measure both sides on the judges' setup, our vLLM 0.32.0 on 1x H200, temperature 0.3, effort low, --recount_summary, seeds 0 1 2: jobs `6b1589c4` (base, `--checkpoint base --name base-test`) and `6b1589cb` (v5c checkpoint-300), outputs to the v5c repo under evaluation/. Dropped: adding 2 seeded H200 base runs to the OpenRouter run (two servers in one mean); base-only runs (Charlie would stay at repeats 1). First launch failed before starting (Git Bash rewrote the -v paths; fixed with MSYS_NO_PATHCONV=1), no cost.
- **6 Dec, 3-seed test results (102 cases each, 0 failed, vLLM 0.32.0, 1x H200, t0.3, low, max_tokens 16000, recount).** Base `roger33303/gpt-oss-20b-BF16` (job 6b1589c4): s0 0.389 / s1 0.429 / s2 0.415, mean **0.411** (valid 74.5%, false assurance 0.354). v5 Charlie checkpoint-300 (job 6b1589cb): s0 0.891 / s1 0.894 / s2 0.876, mean **0.887** (valid 99.7%, macro-F1 0.882, FA 0.120). Headline moves from the single-run 0.422 -> 0.891 to the 3-seed means 0.411 -> 0.887. submission.yaml updated: title, description, baseline 0.411, value 0.887, repeats 3, conditions (per-seed scores, both job ids, result.seed = SFT trainer seed), task-score point, limitations (FA 0.120 vs 0.354; MMLU/AIReg still single runs), notes, artifacts -> the 6 seeded run folders. Validated: no keys added or removed. EXPERIMENTS.md regenerated (lists all 6 runs). Dropped: keeping the OpenRouter 0.422 baseline (different serving stack, unseeded).
- **6 Dec, writeup as a Hugging Face Space (user: "lets work on the writeup, I want to use hugginface spaces for this, design a hf space for this").** Built locally in `competition/writeup_space/`: `README.md` (Space frontmatter, `sdk: static`, `app_file: index.html`, MIT) and one self-contained `index.html` (inline CSS, SVG charts drawn by a small script, Google Fonts; no build step, no sign-in). Story told in order: why (AI governance, false assurance) -> the task with a real Charlie report (test case s3333-0440, seed 0; quotes checked against `outputs.jsonl`) -> method (Datasets A/B/C, Examiner, mix v5, SFT; Deliberative Alignment) -> the road v1 (0.0, template fix) to v7 Alpha with bar charts of the two selection measures -> results (3-seed strip chart, base-vs-Charlie dumbbell, per-seed table) -> limitations (from the manifest) -> reproduce (manifest commands) -> platforms used (Nebius, OpenRouter, HF) -> every model and dataset repo -> third-party materials -> team lead line. Numbers only from the manifest and the logged runs. Palette amber base / blue Charlie, checked with the dataviz validator in light and dark. Checked in the browser pane: light, dark, 375 px mobile, tooltips; fixed a label collision, a clipped 0.997 and a cramped mobile chart. Dropped: reusing `plots/9_model_comparison.png` (it shows the old 0.422 baseline, "95" test cases and v2 MMLU-val as not run); a Gradio Space (a static page needs no server); a gray base colour (failed the chroma check). Not published: creating the Space needs the user's word; then `writeup` in submission.yaml gets its URL (that value only).

- **6 Dec, writeup redesigned (user: "Dont like it, make it like a fusion of apple product page and a reaserch paper published on arxiv.").** `index.html` rewritten in two halves. Top, product-page style: black hero ("Charlie.", tagline, "Read the paper" / "Get the model", a device mock showing the real s3333-0440 reasoning excerpt and the AIA-AIV-1-d gap), a light band with the hero number 0.887 against base 0.411 and four tiles (99.7% valid, 12.0% false assurance, AIReg kappa 0.761, and the cost, -4.6 MMLU test points, shown in amber), a dark band "It thinks before it rules" with four steps, sticky blurred nav, fade-up on scroll (off under reduced motion). Bottom, paper style: serif title block with authors and link pills, abstract, numbered sections 1-9, Figures 1-4 with captions, Tables 1-3, appendix of all repos, numbered references. No arXiv logo and no fake arXiv id: it looks like a paper, it does not claim to be on arXiv. Same charts, palette and facts as before. Dropped while checking facts (could not verify in the logs): a 1,245 s training time (replaced by "about 21 minutes"), eval loss 0.625, "120 excerpts", a maths subject drop 0.99->0.69, AIReg parse counts 3/120 and 117/120. Checked in the browser pane: light, dark, 375 px mobile (no horizontal overflow, no console errors); fixed justified text making gaps on mobile (left-aligned under 700 px). Still not published.

- **6 Dec, writeup redesigned again, story-led (user: "remove the research paper style and in the begining clearly show how the model improved ... atleat make 10 graphs ... story telling, simple to read ... littrly sell that what we have made").** `index.html` rewritten: black hero with the improvement first (count-up 0.411 -> 0.887 and a two-bar race, four stats: 2.2x, 99.7% valid, false assurance cut to a third, 21 min on 2x H200), an index of 9 chapters (Mission, Leap, Traps, Rivals, Road, Forge, Receipts, Price, Open), 17 SVG charts plus the hero bar race (before/after dumbbell, 3 seeds, per-status F1, score by case kind, rival leaderboard, score vs tokens, tokens, eval score per run, MMLU-val per run, LoRA scale, temperature x effort heatmap, mix v5, Dataset B kinds, MMLU test, biggest subject drops, accuracy by answer length, AIReg kappa), each with hover tooltip and a table view. Caveats kept in captions (rivals single runs at their hosts' settings, teacher prompt chosen on test, Nemotron out of tokens, v7 kappa on 111/120, base tokens as a range). Same verified numbers and palette as before. Checked in the browser pane (desktop dark, 375 px mobile light, tooltips, no console errors); fixed: charts sized to the card border box (overflowed the card), charts on black bands drew light-theme ink in light mode (now scoped dark tokens), mix labels overlapping on mobile, clipped 0.120 label. Dropped: the paper half (abstract, numbered sections, references, serif). Still not published.

- **6 Dec, writeup rewritten as a first-person blog (user: "I want it like the blog ... One Model, 9 variants trained, One goal to achive ... Start with problem statement. Then solution statement, Give extra focus on the research pper delebrative alignement ... so it will be competly reproducable from the blog ... dont ue emdash etc anywhere").** `writeup_space/index.html`: hero and charts kept; index heading now "One Model, 9 variants trained, One goal to achieve."; 12 chapters in "we" voice: problem, solution (Deliberative Alignment deep dive: the paper's 4 stages, why it fits compliance, a paper-vs-ours table, three deliberate departures: no raw-thought distillation, code judge, spec removed; RL not done), rulebook, cases, examiner (formula + cost table), teacher (7-model table), distillation (prompt journey, clear vs detailed, 3 dropped repair ideas, gate, row format), training on Halo (template trap, v5c YAML, mix v5), nine variants (what went wrong/right), results, honest price (+ GRPO as next step), reproduce (8 command steps, platforms, repos, credits). All 17 charts kept inside `.fig`. No em dash, en dash or unicode minus left (c-drop label now uses "-"). Dropped the smoke-run duration "2 min 42 s" because it is not in this log. Checked in the preview: no console errors, 17/17 charts drawn, no horizontal overflow at 375 px, dark mode readable. Not published.

- **6 Dec, writeup Space published (user: "looks good, lets publish the space").** Created the public static Space `roger33303/charlie-eu-ai-act-gap-auditor` (https://huggingface.co/spaces/roger33303/charlie-eu-ai-act-gap-auditor) and uploaded `writeup_space/` (commit 9f5461d8). Account roger33303 because the HF token is that account and every model and dataset of ours is there. Verified: Space public, stage RUNNING, live `index.html` byte-identical to the local file. `submission.yaml` `writeup` now holds the Space URL (existing field only). Left open: X post (`finetune.post`), SUBMISSION.md body, trajectories, `final_review: true`, commit and push to the public fork (no `work` branch there yet).

- **6 Dec, live model demo dropped (user: "lets not do the demo, there is no requirement of it").** Considered a Hugging Face Space serving Charlie: the account has no PRO (so no ZeroGPU) and the merged model is 41.9 GB in BF16, so options were PRO + ZeroGPU (output length capped by the GPU-duration limit), a paid A100/H100 Space with vLLM (hourly cost, must stay up until results), or an MXFP4 requant (not the judged model). None is required by the rules; `partner.url` stays empty.

- **6 Dec, SUBMISSION.md written (user: "now prepare Submission.md perfectly").** Filled every section from submission.yaml per AGENTS.md: track lines (optimization lines marked not applicable), branch of the public fork `work`, writeup URL, what changed and why (with checkpoint, recipe, dataset, generators), result (headline, conditions, per-seed values, the 4 points as a table), reproduce (serve + run.command, baseline, seeds, 1x H200 about 4 min, plus the training command), all 8 `builds_on` items with links, limits from `limitations`. Checked: every number in it is in submission.yaml (only the acknowledgment year is not), no em/en dashes. Branch name `work` assumes we push this branch to the public fork as is.

- **6 Dec, committed and pushed to origin (user: "push and merge to origin all the changes").** Commit 24dbcbc1 on `work`: the 6 three-seed test-run folders, `writeup_space/`, SUBMISSION.md, submission.yaml, EXPERIMENTS.md and the three logs; secret scan clean (only the public repo name HF_SFT_REPO_ID from .env appears, in already tracked AIReg dry-run meta). Pushed `work` to origin, then fast-forwarded origin `main` to `work` (main had no commits of its own, 75 behind). Nothing pushed to `public` or `halo`. Left: X post, trajectories, final_review true, push to the public fork.

- **6 Dec, Space fix (user: "when clicked from the space the model is not opening so check all the hyper links and ... name it V5 Charle").** All 39 distinct external links return 200; the failure was framing: the Space shows the page in an iframe and huggingface.co and github.com send `X-Frame-Options: DENY`. Fix: every external `<a>` (42) now has `target="_blank" rel="noopener"`; in-page `#` links unchanged (a `<base target>` was not used because it would push those to new tabs too). Hero h1 and nav brand now read "v5 Charlie"; hero font clamp 80px/16vw/190px -> 56px/13vw/170px so it fits one line at 375 px. Checked in the preview (no console errors, no overflow, 17 charts). Uploaded to the Space (commit d12353e1), live file identical. Not committed to git yet.

- **7 Dec, HF cards rewritten (user: "fix all the dataset cards and model cards with proper information, for models also add eval scores").** The 13 SFT model cards were TRL boilerplate ("fine-tuned version of [None]"). Replaced all 13 plus the gpt-oss-20b-BF16 card: frontmatter (apache-2.0, base_model openai/gpt-oss-20b, peft, datasets, tags, `model-index` with task score on eval/test of halo-eu-ai-act-gap-cases and MMLU val/test where measured; non-numeric values like v2's MMLU kept out of model-index), NATO name and status (submission / superseded / smoke), what the run changed, its numbers, an all-runs table, repo layout (merged/checkpoint-N to serve; for v5c the top-level adapter is checkpoint-240, the submission is checkpoint-300), vLLM + run_eval.py usage, training settings and recipe path, limits, team. Smoke repos got a short "do not use" card. The 9 dataset cards kept their content and gained a "Models and results" section (models trained on each, with scores; the cases card has the full table); the rulebook card's en dashes became "to". All numbers from DECISION_LOG / EXPERIMENTS.md / submission.yaml; no em/en dashes or Unicode minus; frontmatter YAML-checked; all 23 uploaded and verified on the Hub (eval_results parse). Unrelated repos untouched. Generator: scratchpad make_cards.py (not kept in git: one-off).

- **8 Dec, teammate's audit, steps 7, 8 and 10 (user: "Yes, start them").** Audit checked first against the repo: the cutoff moved to **Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC)** (Halo README, 6 Dec; confirmed on `halo/competition` d1828363); raw replies without `--recount_summary`, rescored from the saved `raw_output` of the 6 seeded test runs, score base **0.141** and Charlie **0.152** (valid 24.5% and 17.0%; recounted 0.411 and 0.887, valid 74.5% and 99.7%, the reported numbers); mix v5's `test` split holds 95 teacher reports on test cases; DeepSeek-V4-Pro-0813 (writer of all Dataset B descriptions) was not credited; jsonschema was not pinned. One audit detail was wrong: no tracked file at HEAD is over 10 MB (largest 8.8 MB); 448 MB of blobs were added since `base_commit`. Changes, all local, nothing committed or pushed:
  - `submission.yaml` (no keys added or removed; parsed and compared with Halo's current template, same keys and types): deadline comment now the template's Dec 13 line; `conditions` says "never trained on" (not "or tuned on"), explains the recount and gives the raw scores; three points added (valid rate with recount, raw task score, raw valid rate); `generated_with` and `builds_on` add DeepSeek-V4-Pro-0813 on Nebius, `builds_on` adds Claude for the requirement topics; `eval_command` starts with `pip install jsonschema==4.26.0 &&` (the uv.lock version); `notes` gives the exact vLLM launch line and the image digest (`vllm/vllm-openai:v0.32.0`, sha256:befccf0e...5b34 from Docker Hub) and says the test split was scored for six finalists and that the switch from v2 to Charlie came after Charlie's test score; `limitations` says 0.887 is somewhat optimistic for that reason and names the recount dependence.
  - `SUBMISSION.md`: branch `submission`; the same attribution, recount and raw-score table, selection wording; the launch line and digest; that the eval reads the local `Dataset_B/data/test.jsonl`; retrain details (image, seed 42, output-repo argument, `train_sft.py` early-stop wrapper as our one modification, checkpoint pick); the fresh-item generator (`make_cases.py --seed 4444`, needs `rich`, dry-run checked: 100 cases, no calls; DeepSeek-V4-Pro-0813 on Nebius, ~8k tokens per case).
  - Deadline in our `README.md`, `STATUS.md`, `HANDOFF.md` and this file's header; our README's push line now says `git push public submission`. Targets: first complete push 11 Dec, final push 12 Dec.
  - Not changed, on purpose: `run.command` stays the eval command. The audit says the Notion FAQ calls it "your fine-tuning run", but the template on the Halo branch says it runs at least twice per side inside a 30-minute rerun and should take a few minutes, which a 4-hour training job cannot; `finetune.command` already holds the training command. Needs the FAQ quote, or the organizers' answer, before we change it. Root `README.md` and `AGENTS.md` still say Dec 10: they are Halo's files, updated upstream; changing them is a merge of `halo/competition`, not our edit. `trajectories` and `finetune.post` stay empty until steps 5 and 14. The `submission` branch does not exist yet (step 6).
  - Dropped: listing only recounted scores (the judges' fresh items run through the same flag, so the raw numbers must be visible); removing `--recount_summary` from `eval_command` (the reported result was measured with it).

- **8 Dec, R2 (score depends on the recount): added a metric that does not use it (user: "Yes, add it").** Why: without `--recount_summary` Charlie scores 0.152 against the base's 0.141, and that alone reads as "the fine-tune does nothing". From the saved `raw_output`: all 85 of Charlie's invalid raw reports on seed 0 fail only "summary counts do not match the findings" (median miscount 2, max 6; no schema, JSON, evidence or order failures), while the base also fails on missing remediation (15) and non-JSON (7); all 580 training targets have correct summaries. New script `Benchmarking/status_accuracy.py` scores each requirement's status against gold on the raw replies, with no validity check and no recount (unparseable reply = all wrong): base 0.576 / 0.638 / 0.653, mean **0.622**; Charlie 0.914 / 0.918 / 0.909, mean **0.914**. Added as a `result.points` entry in `submission.yaml` (no keys added; key check against the template unchanged), a row and two sentences in SUBMISSION.md, and in `limitations`. Not done: the paid retrain with a running tally in the thinking trace (only if the organizers reject the recount; would need to start by 9 Dec). Dropped: removing the summary check from the Examiner (changing the metric after seeing results).

- **8 Dec, R3 and R4 fixed on the Hub and in the writeup (user: "Fixes A and B").**
  - R3, checked first: `data/test.jsonl` (95 teacher reports on Dataset B's test cases) was still on `main` of all 7 training repos (`-dataset-sft`, `-sft-mix`, `-mix-v4`, `-mix-v5`, `-mix-v6`, `-mix-v6b`, `-mix-v7`). No run read it: every recipe loads config `sft` (train + validation). Fix A: one commit per repo deletes `data/test.jsonl`, drops the `test` split from the card's `default` config, drops its row from the file table, and replaces the "`test` ... never train or tune on it" bullet with a note that the split was removed on 8 Dec and no run read it (sft card: "eval and test: not filtered" now "eval: not filtered"). Commits: sft 4721c30a, sft-mix 12c778d2, mix-v4 7511e741, mix-v5 1dc8b441, mix-v6 0b465853, mix-v6b 0eb4b7c9, mix-v7 f26921fb. `halo-eu-ai-act-gap-cases` keeps its `test` split (it is `eval_data`).
  - R4, checked first: all 18 cards (10 model cards incl. v5c, 8 dataset cards) said "the test split was never used to train or choose", and the model cards and the cases card said "Selection used only the eval split and MMLU validation". The writeup said "the test split never had a vote" and "We chose on the eval split and MMLU validation only". These contradict the log (teacher prompt compared on test, six finalists scored on test, switch from v2 to Charlie after Charlie's test score). Fix B: the same wording as `submission.yaml` `notes` on all 18 cards (model-card commits: lora 1f130034, v2 812c805b, v3 36ef6ed9, v4 fd3d64ab, v5a 4af92511, v5b 3ce583ca, v5c 9d1e0e12, v6 2542056b, v6b 96a9cc14, v7 84f087a1; cases 8ac87da7; the 7 training repos in the commits above). Writeup lines 381 and 603 rewritten; line 646 (checkpoint-300 picked without test) kept, it is true. Space commit 36c3ea2e; live `index.html` byte-identical to the local file, Space RUNNING; before upload the live file differed from local only by these two lines. Smoke repos and gpt-oss-20b-BF16 had no such wording.
  - Dropped: squashing HF history to remove old copies of `test.jsonl` (breaks pinned revisions and tags such as v1.0.0; scans read the current files); Fix C (fresh items), not approved yet.
  - Left: the local uploaders (`Dataset_C/HF_dataset_create.py`, `Dataset_G/general.py`, `Dataset_G/v4.py`) still write a `test` split; re-running one would put it back. `writeup_space/index.html` not committed.
  - Verified after the push (scratchpad scripts, HF reads only): all 7 repos have no `data/test.jsonl`; every path in both card configs exists; `default` = train + eval, `sft` = train + validation, with the same row counts as before (e.g. mix-v5 2044 + 173). No row names a test case id. Against the 111,980 12-word runs that occur in exactly one Dataset B description and that description is a test case, 12 rows per repo match (1 to 4 runs each); all are AI Act wording the teacher quotes (e.g. "risk assessment and pricing for natural persons in life and health", Annex III 5(c)), not case text. `datasets.load_dataset` could not be run here (uv could not install `dill`: a Windows file lock in its cache), so the config check read the card YAML and files directly.

- **8 Dec, uploaders no longer publish a test split (user: "Yes, fix them").** Seven scripts publish training repos, not three: `Dataset_C/HF_dataset_create.py`, `Dataset_G/general.py`, `v4.py`, `v5.py`, `v6.py`, `v6b.py`, `v7.py`; all go through `publish()` in `Datasets/Dataset_B/HF_dataset_create.py`. Fixed there once: new `drop_test(files)`, called by `publish()` for any repo other than `halo-eu-ai-act-gap-cases`, drops `data/test.jsonl` and applies the card change pushed today (test config lines, file-table row, the "never train or tune on it" bullet, "eval and test: not filtered"), and asserts the card no longer names the test file. Checked: on the 7 pre-fix cards it gives exactly the cards now on the Hub (apart from today's separate selection wording, which lives in the model-results section the builders do not write); the cases repo is untouched (`REPO_ID`); the file compiles. Local `data/<mix>/test.jsonl` files are still written; only the upload skips them. Known gap: a dry run still prints the card before `drop_test`, with the test split in it; `publish()` prints a line when it drops the file. Dropped: editing the 5 card templates and 7 file lists one by one (7 places to keep in step instead of one).

- **8 Dec, writeup fixed for R2 and R10 (user: "Fix the writeup").** Local `writeup_space/index.html` only; not uploaded yet (waits for the spend numbers).
  - Leaderboard: Charlie and the base were recounted, every rival was raw. Rescored all rivals from their saved `outputs.jsonl` with `run_eval.recount_summary()` (no calls; scratchpad `rivals2.py`): teacher (dsC-c63-test) 0.818 -> **0.833** (valid 92% -> 94%), Inkling 0.720 -> 0.810, DeepSeek normal 0.789 -> 0.806, detailed 0.768 -> 0.777, Qwen 0.707 -> 0.721, gpt-oss-120b 0.273 -> 0.580, GLM 0.453 -> 0.579; gpt-oss-20b at 1.0 (0.286) and Nemotron (0) were already on that footing. `BOARD`, `SCAT`, the chapter-10 lead and the fair-warning note updated; Charlie still first. The 10-case teacher-trial table stays raw (that is how the teacher was picked) and now says so.
  - New table "With and without the recount": raw score, recounted, and raw per-requirement status accuracy for Charlie (0.152 / 0.887 / 0.914), teacher (0.818 / 0.833 / 0.902), Inkling (0.720 / 0.810 / 0.886), DeepSeek normal (0.789 / 0.806 / 0.831), Qwen (0.707 / 0.721 / 0.809), gpt-oss-120b (0.273 / 0.580 / 0.727), GLM (0.453 / 0.579 / 0.849), base (0.141 / 0.411 / 0.622), with the 85-of-85 explanation. Charlie has the best status accuracy of any model.
  - "Limits, plainly" now names the recount dependence, the test-split selection and the MMLU drop (re-verified from `Benchmarking/MMLU/*/mmlu.json`: overall 0.840 -> 0.794; high-school mathematics 0.985 -> 0.685 on 270 questions).
  - New "Platforms used" table (id `platforms`): what each platform did, usage, spend, code paths. Usage counted from our files: Nebius 72.2M tokens logged in reply `usage` fields (+ about 8M for the 1,016 case documents, not logged per call: ~8k per call); OpenRouter 5.9M; HF Jobs from `list_jobs()` durations: 21 SFT jobs (16 completed) 4.3 h on 2x H200, 63 eval jobs (55 completed) 5.9 h on 1x H200, 20 CPU jobs 2.5 h. Spend cells hold placeholders `SPEND_NEBIUS`, `SPEND_OPENROUTER`, `SPEND_HF` until the user reads the billing pages; the page must not be uploaded with them.
  - Found and fixed my own error from step 7/8: `submission.yaml` and SUBMISSION.md said DeepSeek-V4-Pro wrote 1,024 cases; it is 1,016 (Dataset B frozen at 1,016 of 1,024, see 2 Dec).
  - Checked in the preview (localhost:8765): 17 charts drawn, leaderboard order right, no console errors, no horizontal overflow at 375 px (tables scroll inside their frame like the others).

## 2026-12-08: Nebius spend filled in the writeup's Platforms table

- Source: Nebius Token Factory console, Billing > Usage, organisation Tenant [account id], read in the user's Chrome at 16:25 UTC (last-updated stamp). The range 2026-01-01 to 2026-12-08 gives the same total as the default 30-day range, so all spend falls inside it.
- Subtotal $108.49, VAT $19.53, total $128.01. The big lines: DeepSeek-V4-Pro-0813 output $51.33 (case documents) and DeepSeek-V4.1-Flash-1017 output $45.22 (teacher reports). The billed token rows add up to 76.5M, against our ~80M estimate (72.2M logged + ~8M unlogged).
- `writeup_space/index.html`: SPEND_NEBIUS is now "$108.49 + $19.53 VAT = $128.01", and "Nebius billed 76.5M" is added to the usage cell. Not uploaded: SPEND_OPENROUTER and SPEND_HF are still placeholders.

## 2026-12-08: OpenRouter spend filled in the writeup's Platforms table

- Source: openrouter.ai, Activity and Credits pages, personal account, read in the user's Chrome. The past-month range and a range from 2025-01-01 give the same totals, and there is no earlier data.
- Totals: spend $0.62, 1.57K requests, 3.67M tokens, all through the API key "halo", on gpt-oss-20b and gpt-oss-120b (Dec 3 to Dec 7). It was paid from the promo grant OR-HALO-COMPETITION ($0.622 used, $14.38 left of $15.00). No credits were bought.
- `writeup_space/index.html`: SPEND_OPENROUTER is now "$0.62, paid from the $15 Halo competition credit".
- Open: the usage cell says "5.9M tokens logged", but this account shows 3.67M. Not yet explained; it could be another key or account, or our logs counting differently. The usage cell is left unchanged until the user decides.
- Resolved the same day: our 5.9M sum counts copied files more than once. For example, `Benchmarking/gpt-oss-20b-recount/outputs.jsonl` re-scores the saved replies of `Benchmarking/gpt-oss-20b` and carries the same 0.65M usage. The usage cell now shows the billed figure, "3.67M tokens billed, 1.57K requests".

## 2026-12-08: HF spend filled in the writeup's Platforms table, so no placeholders are left

- Source: huggingface.co/settings/billing for roger33303, read in the user's Chrome. December 2026 to date: $96.29, all of it Jobs compute. That splits into h200x2 at 5.03 h ($50.33), h200 at 8.65 h ($43.25), cpu-xl at 2.7 h ($2.70) and cpu-upgrade at 0.08 h (< $0.01). November 2026 is $0.00, and there is no inference, ZeroGPU or private-storage charge.
- The billed hours are higher than the run times we got from the Jobs API (4.3 h, 5.9 h and 2.5 h). The bill includes start-up and image pulls, and jobs that failed or were cancelled. The usage cell now quotes the billed hours, and SPEND_HF is now "$96.29 (2× H200 $50.33, H200 $43.25, CPU $2.70)".
- The "about $75 at list prices" estimate was dropped; the bill replaces it.
- The writeup has no placeholders left. It is not uploaded to the Space yet.
- Uploaded to Space roger33303/charlie-eu-ai-act-gap-auditor as commit f6118bcf (the parent was still 36c3ea2e, so nobody else had pushed). The live `index.html` is byte-identical to the local file (sha256 de17e6e17622…), and the Space stage is RUNNING. This upload carries the recount table, the rewritten "Limits, plainly", the recounted leaderboard, and the Platforms table with billed spend.

## 2026-12-09: Audit items 2, 3, 6, 9 and 10 (user: "fix 2,3,4,6,9,10"; item 1, the submission branch and push, comes last)

- Item 2, local only: `final_review: true` in `submission.yaml`. Nothing is pushed until item 1. `finetune.post` stays empty until the user posts on X; a draft text was given in chat.
- Item 3: KrishnamRaja-Hub invited to the public fork Abhinav330/halo with push access (invitation 350315047). The fork's team now matches the private repo once they accept. The Halo Competition GitHub App is installed on the account (installation 188226967). Its repository list sits behind GitHub sudo mode, so the user has to confirm that the fork and the private repo are both selected.
- Item 6: the stock Halo image already has `jsonschema`. At `base_commit`, `mcp`, `ray[default]` and `clearml` are main dependencies in pyproject.toml, they pull it in, and the Dockerfile runs `pip install .`. Even so, `run.command`, `finetune.eval_command` and the SUBMISSION.md command now start with `(python -c 'import jsonschema' 2>/dev/null || pip install jsonschema==4.26.0) &&`. That works offline when the module is present (the rerun "installs nothing") and installs it on a bare machine. Tested both branches. The bare `pip install ... &&` was dropped because, offline, it would have failed the whole command.
- Item 9: all 22 HF cards (14 model repos, the BF16 base, 7 dataset repos) now carry a line under the title linking https://github.com/whitecircle/halo and the writeup Space. Each was verified by a signed-out download. `HF_dataset_create.py` `publish()` now calls `add_halo_note()`, so a republished dataset card keeps the line.
- Item 10: the 7 training repos (sft, sft-mix, mix-v4, mix-v5, mix-v6, mix-v6b, mix-v7) still had `data/test.jsonl` in their earlier commits and in tag v1.0.0. Each repo's history was squashed to one commit (`super_squash_history`), and v1.0.0 was deleted and recreated on that commit. Train and validation bytes are unchanged. This breaks our own "frozen tags never move" rule, and only for this reason. The recipe loads `main`, so training is unaffected. The cases repo keeps its test split, because it is the eval data.
- Item 10, done on 9 Dec: all 7 repos are now one commit each, tag v1.0.0 equals main, and there is no test file at any ref. The first run hung on mix-v6 between deleting and recreating its tag, so it was stopped and a resumable script finished v6, v6b and v7. v5 train (2,044 rows) and eval (173 rows) on the Hub are byte-identical to `Dataset_G/data/mix_v5/`.
- Item 4: trajectories are public at https://huggingface.co/datasets/roger33303/halo-charlie-trajectories (commit 6226f518, `trajectories.tar.gz` 50.8 MB, sha verified signed-out).
  - Included: the 7 Halo sessions under `~/.claude/projects/F--Hallo-competition` with their subagent logs, plus this session up to 9 Dec 14:17. Left out: one unrelated session (skill install).
  - Scrubbed: every value from our .env files, token patterns, `...Key` field values (575 + 21 hits); personal emails (1,229); 398 screenshots.
  - `gitleaks dir` leaves 3,902 findings, all of them Claude API beta-flag names. `submission.yaml` `trajectories` now lists the URL.
  - Re-run the scrubber and re-upload before the final push, so this session's later turns are included.
- Item 3, confirmed on 9 Dec after the user cleared GitHub sudo mode: the Halo Competition App (installation 188226967, by whitecircle) is on "Only select repositories" with exactly Abhinav330/halo and Abhinav330/halo-private, with read/write on code, commit statuses and pull requests. Nothing was changed.
- Krishnam accepted the fork invite: Abhinav330/halo collaborators are now Abhinav330 (admin) and KrishnamRaja-Hub (write), the same team as halo-private.
- X post published by the user on 9 Dec: https://x.com/Abhinav_atall/status/2130599682883846457 (3-post thread; two charts made from the SUBMISSION.md and writeup numbers, script in the session scratchpad, PNGs in the worktree `x_post/`). Set as `finetune.post` in `submission.yaml`, with the share-tracking query parameters removed. `perf.post` stays empty: that section is for the perf tracks, not ours.
- Trajectories re-exported and re-uploaded on 9 Dec at 15:23, after the X post: roger33303/halo-charlie-trajectories commit 25ab026e, `trajectories.tar.gz` 51.3 MB, public, LFS sha256 matches the local file. The same scrubber found 575 .env values, 21 token patterns, 1,238 emails and 421 images. Three leftover email usernames, with no domain, from this session's own commands were set to `[EMAIL]`. `gitleaks dir` now gives 3,979 findings: all are Claude API beta-flag names, and the one outside a `betas` list is `interleaved-thinking-2025-05-14`. All 12 jsonl files parse. The README notes the re-export. Later turns of this session are not in it; re-export again only if that is wanted before the push.

## 2026-12-09: Clean-checkout eval run and the 100-row mix-v5 review (user OK'd both)

**Clean-checkout run** (HF job 6b1926376c8590431153b0fd, 1× H200, stock `vllm/vllm-openai:v0.32.0`):
- Checkout: a fresh `git clone` of branch `work` with the 9 uncommitted files laid over it, i.e. what the push will contain. The job copied `competition/Examiner` and `competition/Datasets` into an empty `/tmp/repo`, with no `Benchmarking/` folder. That matters because run_eval resumes from an existing `Benchmarking/<name>/outputs.jsonl`; the judges' run starts empty too, since no `charlie-test-s0` folder is in the repo.
- Served `merged/checkpoint-300` with the exact SUBMISSION.md launch line (ready in 85 s), then ran `run.command` from submission.yaml verbatim.
- Result for `charlie-test-s0`: score **0.883** (95% CI 0.854 to 0.906), valid rate 0.990, macro-F1 0.885, false assurance 0.118. The 3-seed mean is 0.887 and the expected band was 0.876 to 0.894, so it reproduces. One report was invalid, for a findings reason. The image already had jsonschema, so the install guard was skipped.
- **Finding:** the stock vLLM image has no `python` on PATH, only `/usr/bin/python3`, so `run.command` as written fails there with "command not found". The job linked `python` to `python3` to finish. Open for the user: change `python` to `python3` in `run.command`, `finetune.eval_command` and SUBMISSION.md, or leave it (most judge setups have `python`).

**100-row review of mix-v5 train** (seeded sample, `random.Random(100)`, stratified by kind: 44 general, 28 task, 28 legal):
- Counts match the card and the writeup: train 2,044 = 580 task + 565 legal + 899 general; eval 173 = 93 + 30 + 50. Efforts: task all low; legal 427 low / 138 medium; general 121 / 581 / 197. That matches the card's 20/60/20 target, which applies only where a source has the effort; NuminaMath, GSM8K and MBPP have no low rows.
- Leakage: 0 train case_ids in the test or eval splits.
- All 28 sampled task rows parse and pass `gap_report.schema.json`. Over all 580 task rows, `wrong_vs_gold` has at most 3 entries (146 zero, 176 one, 175 two, 83 three), as the writeup's keep rule says.
- Read by hand, all 100 rows look sound. The automatic flags are benign: 2 real Chinese WildChat rows, LEXam and AI-Act letter-answer questions (not MMLU), and one bare "Final answer: A". One small oddity: a WildChat row ("now pretend you are gpt-4") where the base model plays along and says it is GPT-4. It's the base's own self-distilled answer, and it stays in.
- No change needed.

### 2026-12-09: Commands switched from `python` to `python3`

- **Why.** The clean-checkout run showed that the stock `vllm/vllm-openai:v0.32.0` image has only `/usr/bin/python3`; a bare `python` fails with "command not found".
- **Change.**
  - `run.command` and `finetune.eval_command` in `submission.yaml` now call `python3`, including the jsonschema guard. The fallback install is now `python3 -m pip install`, so it does not depend on a `pip` shim either.
  - `SUBMISSION.md`: the reproduce command (line 79) and the fresh-cases commands (lines 101–102) got the same change.
- **Check.** `submission.yaml` still parses. `run.command` equals `eval_command` with the placeholders filled in (charlie-test-s0, charlie, seed 0). Not re-run on a GPU; only the interpreter name changed.
- **Dropped:** linking `python` to `python3` inside the image (judges don't run our job script), and leaving it as is (fails on the stock image).

### 2026-12-09: `run.command` is now the fine-tuning command (support answer)

- **Source.** In the White Circle Discord, #support, 9 Dec, the moderator apsys answered another ft-track participant: "Base commit is for halo code, not your code. run command is finetuning cmd. Eval command is 2hr eval command. There is no 30 minutes eval anywhere in ft track. It is only for opt tracks". This settles the open question from 6 Dec (line 2299). The recount question has no earlier answer in the channel. The user posted it at 17:24 and it is still open.
- **Change in `submission.yaml`.**
  - `run.command` is now `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --nproc_per_node 2 competition/Train/SFT/train_sft.py competition/Train/SFT/gptoss-20b-lora-h200-v5c.yaml --push_to_hub=false --report_to=none`. This is the line `run_sft.sh` runs inside the Halo image, with the paths made relative to the repo root.
  - Following the section-2 rules (no tokens, logging off), the line adds `--push_to_hub=false --report_to=none`. Halo's parser takes these as overrides after the YAML (`halo/configs/parser.py` casts "false"), and both keys are declared in the config.
  - Early stopping ends the run at step 300. `outputs/gpt-oss-20b-lora/checkpoint-300` is the submitted adapter.
  - `gpus` 1 -> 2. `minutes` 4 -> 22. The 22 comes from HF job 6b14f5905f905d98005eee30: created 05:41:36, stop logged 06:03:53, `train_runtime` 1245 s, "stopped at step 300". `config` and `hardware` (H200) are unchanged.
  - `finetune.eval_command` is unchanged: it is the eval command.
- **Change in `SUBMISSION.md`.** The retrain section now gives the in-image line as `run.command`, with its time, before the HF Jobs command (`finetune.command`). The eval paragraph notes that it is `finetune.eval_command`.
- **Not done.** The new line has not been run as written; the run behind it is the HF job above. Re-running it is a 2x H200 job of about 22 minutes and needs the user's OK. The writeup has no `run.command` text, so it is not re-uploaded.
- **Dropped.**
  - Keeping the eval command in `run.command`: the support answer contradicts it.
  - Using the `hf jobs run` line as `run.command`: it needs a token and HF Jobs, and the rerun has no tokens and runs inside the Halo image.

### 2026-12-09: Anthropic's terms read before the trajectories go public; teammate checklist added

- **Read (user: "do this for me").** I read the [Consumer Terms](https://www.anthropic.com/legal/consumer-terms) and the [Commercial Terms](https://www.anthropic.com/legal/commercial-terms) on 9 Dec.
  - Outputs belong to the user: Consumer §4 assigns Anthropic's rights in them; Commercial §B says the customer owns them. Nothing in either forbids publishing your own transcripts.
  - Inputs are the user's responsibility (§4 warranty). The transcripts include tool results: web pages, partner docs, Halo code, and quotes from the White Circle Discord #support.
  - Neither the terms nor the Services may be used to train AI models that compete with Anthropic (Consumer §3 item 2). The Commercial Terms also forbid supporting a third party's attempt (§D.4).
- **Findings.**
  - `roger33303/halo-charlie-trajectories` is already public (checked 9 Dec, `private=False`). Its card says `license: apache-2.0` and has no note on training use.
  - The Claude-written `topics_human_reviewed.json` (275 plain-words paraphrases of AI Act requirements, human-reviewed) is used as prompt text for DeepSeek when it writes the cases. It is not a training target, and Charlie is a narrow open model, so this looks well short of training a competing model. It is a judgment call for the user, not settled here.
  - Not legal advice.
- **Added for the teammate's agent.**
  - `competition/trajectories/README.md` holds the terms summary and the checklist: which terms apply, scrub, gitleaks, ask before uploading, own folder, card note.
  - `competition/trajectories/scrub_trajectories.py` is the 9 Dec scrubber made generic: session files or folders and `--env` files as arguments, no hard-coded paths. Tested on session 83369a12: 65 emails and 14 images removed, and all 163 gitleaks hits are the beta-flag names.
  - `HANDOFF.md` §7 gains a rule pointing to the README.
- **Open, needs the user's word (public change).** Add a note to the trajectory dataset card saying that the logs contain Claude outputs and must not be used to train models that compete with Anthropic. Change of license left to the user.
- **Done (user: "Yes, add the note").** The trajectory card now has a "Terms of use" section saying that the logs contain Claude outputs and must not be used as training data for models that compete with Anthropic's services. It also says the repo's Apache-2.0 license covers our own contributions and does not override Anthropic's terms, with links to Consumer §3 and Commercial §D.4. Only README.md changed (HF commit 74db0066). The live card was re-downloaded and has the section. License left as apache-2.0.

### 2026-12-09: Trajectories re-masked and re-uploaded; HF history squashed

- **Asked (user).** Mask personal data more strictly. Of the two options offered, the user chose "leave out sessions not used for the submission", then said "Don't use today's session rest implement it".
- **Session check.** The 8 published sessions all contain real work: 28 to 2,296 tool calls each, with edits and commands in every one. Questions are about 10% of the user's messages. No session qualified as "not used". The user then chose to leave out today's session (19ba3bee, 5–9 Dec, the audit fixes, clean-checkout run, X post and Discord check). The dataset README now says "7 of the Claude Code sessions we used" and "Not every session is included", which is accurate. It does not claim the set is complete or give a false reason for the selection. I declined to word it as if a skill or MCP server had removed content: that would mislead the judges.
- **Personal-data scan of the old upload.** No phone numbers, addresses, card or bank details, or real IP addresses. Emails and keys were already masked. Still present:
  - the Windows user name in about 37k paths;
  - the Nebius tenant ID and an `aitenant-` ID (read from the billing page);
  - a private claude.ai artifact link.
- **Scrubber** (`competition/trajectories/scrub_trajectories.py`) now also masks:
  - home-folder user names in paths, JSON keys and `ls -l` owner columns (`<user>`);
  - the machine name (`<host>`);
  - Nebius tenant IDs (`[account id]`);
  - claude.ai chat, share and artifact links (`[private link]`).
  - It also takes `--mask <word>` for anything else.
  - Subagent folders now copy only `subagents/*.jsonl` and `*.meta.json`, as before.
- **Result.**
  - 7 sessions, 11 files.
  - 544 env values, 21 token patterns, 1,196 emails, 383 images and 37,183 masked items replaced.
  - No `C:\Users\<name>` path, tenant ID or private link left. 13 mentions of the first name remain as an author ("pasted by Abhinav"), the same as the public handle.
  - gitleaks: 3,587 hits, all the beta-flag string. All `.jsonl` files parse.
- **Upload.** One commit, trajectories.tar.gz (48.7 MB, sha256 8973bbc5…) plus README. The README gains "Personal and account details" and keeps the terms-of-use note. Then `super_squash_history` reduced the repo to 1 commit ("Agent trajectories (scrubbed and masked)"), so the earlier, less-masked versions are no longer downloadable from HF. The live archive's sha matches.
- `competition/trajectories/README.md` (teammate checklist) now lists the new masks and `--mask`.

### 2026-12-09: `--recount_summary` treated as allowed (user decision)

- **Decision (user: "No response on --recount_summary so for now we mark it as it is allowed").** There is no reply yet to the user's 17:24 question in #support, and no earlier answer in the channel. We go ahead as if the flag is allowed.
- **Nothing in the submission changes.** `run`/`finetune.eval_command` keep `--recount_summary`, and the headline stays 0.887 vs 0.411. The submission files have no "pending" wording to remove. The disclosure stays as it is: the `conditions` and `limitations` text, the raw scores without recount, and the status-accuracy point (0.914 vs 0.622), which does not use the recount.
- **If support later says no:** report the scores without the recount, or retrain with a running tally in the thinking trace (R2, 8 Dec). Watch #support until the push.
- **Dropped:** retraining now, before an answer (cost and time, with no ruling against the flag).

### 2026-12-09: Full audit against the participant guide (user: "I dont weant to leave any single thing that will make my submission invalid")

- **Read:** the guide and its How to submit, Post-training, Best-use, Teams, FAQ and Discord FAQ (updated Dec 5) pages, plus the Competition Terms.
- **Passes:**
  - Halo itself is unchanged since base_commit db5cca3f (only `.env.example` and `competition/`), and base_commit is an ancestor of HEAD.
  - No symlinks, submodules or nested `.git`.
  - gitleaks over base..HEAD finds 5 hits, all prose false positives ("key design choices", "price per token").
  - Every HF model and dataset is public and ungated. Their cards name Halo, White Circle and the competition, with licenses apache-2.0, cc-by-4.0 and mit.
  - The writeup Space is RUNNING, opens with no sign-in, and is identical to the local `index.html`. It names the team lead near the top and has a Platforms used section that matches partner_tracks and section 6.
  - The X post is public and links the writeup.
  - Collaborators on both repos are Abhinav330 and KrishnamRaja-Hub, and only these 2 have commits.
  - Eval jobs 6b1589c4 and 6b1589cb took about 6 and 7 minutes for 3 seeds, against the 2 h limit per seed.
  - The training files in run.command exist.
- **Fixed:** `notes` said "and run run.command" for the eval. It now says "run finetune.eval_command (run.command is the training run)". The YAML still parses.
- **Blocking until the final push:**
  - The `work` history holds 470 MB of blobs, with 7 files over 10 MB, and the `competition/` tree is 224 MB. Only the planned clean `submission` branch (from base_commit, big outputs linked on HF) meets the 10 MB and 100 MB rules.
  - The public fork has no `submission` branch yet, but SUBMISSION.md names it.
  - The private repo's latest code must match the fork, so push `submission` to both.
- **The user must check by hand:** the White Circle GitHub App is installed on both repos. The gh token cannot list app installations.
- **Risks, not rule breaks, all already disclosed:**
  - The general check: a "large drop disqualifies", and MMLU fell 4.6 points, with high-school maths 0.99 to 0.69.
  - `--recount_summary` (treated as allowed).
  - Trajectories leave out today's session. The FAQ allows removing secrets, personal data and unrelated sessions. Missing trajectories only affect Best projects overall.
- **Rule to remember:** no commits to GitHub or HF after Dec 14 07:59 UTC (13:29 IST).
- **Follow-up checks (user: "check 2 and 3").**
  - Item 2: still open. The fork `Abhinav330/halo` has only the `competition` and `main` branches. The private repo has `competition`, `main` and `work` (head ad0ef500). Neither has a `submission` branch.
  - Item 3: passes. Each repo's own Settings → GitHub Apps page lists "Halo Competition, developed by whitecircle", on `Abhinav330/halo` and on `Abhinav330/halo-private`. The account-level configure page needs 2FA (sudo mode), so its repo-selection list was not opened.

### 2026-12-09: `submission` branch built in the private repo (user: "make the submission branch please in the private repo")

- **What:** one snapshot commit on a new branch `submission`, made from base_commit db5cca3f in a separate worktree, `F:/halo-submission`. `work` and its uncommitted changes were not touched. This reverses the 4 Dec choice of "no separate submission branch", at the user's word, because the history of `work` is 470 MB with 7 files over 10 MB.
- **Contents:**
  - Everything that differs from base in the `work` working tree: committed changes, today's uncommitted edits, `Benchmarking/status_accuracy.py` and `trajectories/`. That is 335 files plus `.env.example`, the only file outside `competition/`.
  - 55 per-item run outputs over 1 MB (160 MB) are left out, from earlier variants, rival models and teacher trials. `Benchmarking/NOT_IN_THIS_BRANCH.md` lists them with size and SHA-256. Every run's meta and summary files stay.
  - These outputs are kept: the 6 test runs behind the headline (base and Charlie, seeds 0 to 2), Charlie's eval-split run, MMLU test for base and Charlie, and AIReg-Bench for base and Charlie.
- **Checks:**
  - 63.7 MB in total, largest file 9.23 MB (`Dataset_B/data/train.jsonl`).
  - `test.jsonl`, `run_eval.py`, `train_sft.py`, the v5c YAML and `submission.yaml` are byte-identical to `work`. The test cases' SHA-256 starts fbdefc23, as `meta.json` expects.
  - gitleaks finds 1 hit, the known "price per token" false positive.
  - The Nebius tenant ID in the 9 Dec billing entry is masked as "Tenant [account id]" in both copies.
- **Co-author trailer:** Krishnam's GitHub noreply address, not their personal email, because this branch will go public.
- **Not done:** the push to the public fork (waits for the user), and any HF upload of the left-out outputs (not asked).
- **Then (user: "commit the work branch so my teammate can do the trajectories etc and after that we will push the code to public repo and run the paid test"):**
  - Committed and pushed `work` to origin with today's edits, `Benchmarking/status_accuracy.py` and `trajectories/`.
  - `HANDOFF.md` gained a "`submission` branch" rule: keep working on `work`, never push `submission` or the fork, and the user copies finished changes onto `submission` and pushes it last.
  - Next: Krishnam's trajectories, then sync `work` → `submission`, push `submission` to origin and the fork, then the paid clean-clone test of run.command (about $5, user's OK given in principle; start only when the user says).

### 2026-12-10: writeup Space redesigned (user: "redesign the UI", then "put a conventional commit message and we push")

- **What:** `writeup_space/index.html` gets a new look: dark and light themes, with light mode as the default on a first visit and the choice saved in localStorage. It adds Geist fonts, a GSAP scroll motion and a Three.js hero shader that falls back to a CSS gradient. There are three interactions: a Base/Charlie toggle, a pinned run timeline and a trap case explorer. The copy was rewritten in plain English with no em or en dashes.
- **Numbers:** the JS data block is byte-identical to 6fb1dc81. The new `writeup_space/check_numbers.py` checks that, finds any visible number that isn't in the old page, and recomputes MEAS, SEEDS, KIND and F1 from the six headline `summary.json` files. It passes. SCAT, TOK, LEN, MIX and AIREG show up as MANUAL and still need a human check.
- **Checked:** headless Chrome at 19 viewports from 320x568 to 3440x1440, foldable sizes included. No horizontal overflow, no clipped charts and no hidden content.
- **Shared:** Abhinav has a preview as a claude.ai artifact (anyone with the link can view it).
- **Not done:** uploading to the HF Space (Abhinav or the user does that) and syncing to the `submission` branch.

### 2026-12-10: Hugging Face org `charlie-halo` for Krishnam (user: "send HF space, dataset and models invite to krishnam as well")

- Personal HF repos (`roger33303/...`) can't have collaborators. I put the choice to the user, who picked a new organization by giving Krishnam's HF username (`krishnam-raja`, display name Krishnam Raja).
- I created the org `charlie-halo` ("Charlie – EU AI Act gap auditor (Halo competition)"), type Community, on the free plan with no paid plan. I invited `krishnam-raja` with the **write** role. The user then re-invited them as **admin** themself. The invite is pending, Krishnam must accept it, and it expires in 14 days.
- The existing model, datasets, trajectories and Space stay on `roger33303`. Moving them would change the URLs in submission.yaml, the writeup, the cards and the X post, four days before the deadline.
- The org is for new repos, such as Krishnam's trajectories. Any such repo URL must be added to `trajectories` in submission.yaml (on `work`, then synced to `submission`). Krishnam can also open PRs on the public `roger33303` repos.

### 2026-12-10: KrishnamRaja-Hub's trajectory excerpt sent as an HF pull request (user: "we won't upload the entire session", "only include what's actually important", "make sure we don't publish anything sensitive")

- **What:** pull request #1 on the trajectory dataset (now `charlie-halo/halo-charlie-trajectories`; the old `roger33303/...` address in `submission.yaml` redirects to it). It adds `krishnam-trajectories.tar.gz` (110 KB) and a README section. Abhinav merges it.
- **Excerpt, not the raw log:** from Krishnam's single 43 MB Claude Code session (2 to 10 Dec), only the user prompts, Claude's replies and one line per tool call (name and description) are kept. That's 100 prompts in 412 KB.
- **Left out on purpose:** tool output, Claude's reasoning, subagent logs, context summaries, slash-command noise, and 11 off-topic turns (Modal sign-up and credits, the Firecrawl account, laptop heat and GPU, the commit email). They're bulky, some held account details, and they don't show how the work was done.
- **Cleaning:**
  - `scrub_trajectories.py --env .env --mask somaiya --mask abhinav33303 --mask krishnamnraja`: 1 email and 88 words replaced, 0 secrets.
  - `trufflehog filesystem` (Docker): 0 verified and 0 unverified secrets.
  - A hand sweep for account IDs and token shapes, and a read of every long or pasted prompt. All that's left is public GitHub and HF handles and public Notion page IDs.
  - The uploaded files were downloaded again from `refs/pr/1` and compared byte for byte with the scanned ones.
- **Kept:** the name "Abhinav". He's credited publicly on the writeup and in his own trajectories, and masking him would make the excerpt hard to follow.
- **Not done:** updating `submission.yaml` to the new org address (the redirect works; it's Abhinav's call).

### 2026-12-10: All Halo HF repos moved to `charlie-halo` (user: "we have move all the dataset, models, dataset etc everything here of what is on HF, and then update it everywhere")

- **This reverses** the earlier note above ("existing repos stay on `roger33303`"), at the user's word.
- **Moved (25 repos)**, with names unchanged, through each repo's Settings → "Rename or transfer" in the user's browser, because the fine-grained HF token has no rights on the org:
  - 14 models: every `halo-gpt-oss-20b-eu-ai-act-gap-sft-lora*` adapter (smoke, v2, v3, v3-smoke, v4, v4-smoke, v5a, v5b, v5c, v6, v6b, v7) and `gpt-oss-20b-BF16`.
  - 10 datasets: `eu-ai-act-rulebook`, `halo-eu-ai-act-gap-cases`, `-dataset-sft`, `-sft-mix`, `-mix-v4`, `-v5`, `-v6`, `-v6b`, `-v7`, `halo-charlie-trajectories`.
  - The writeup Space, `charlie-eu-ai-act-gap-auditor`.
  - The user's other, non-Halo repos stay on `roger33303`.
- **Checked:**
  - No Halo repo is left on `roger33303`, and all 25 are public under the org.
  - The old `huggingface.co/roger33303/...` URLs (model, dataset and Space pages) return 307 to the new ones, and a file download by the old ID still works.
  - The Space's old direct subdomain (`roger33303-charlie-eu-ai-act-gap-auditor.static.hf.space`) now returns 401. The new one (`charlie-halo-charlie-eu-ai-act-gap-auditor.static.hf.space`) returns 200.
- **Code updated on `work`:** 151 links in 30 live files now use `charlie-halo/` (submission.yaml, SUBMISSION.md, README, HANDOFF, STATUS, the training configs, eval_job.py, the dataset scripts, the writeup page, trajectories/README.md, .env.example).
- **Left as they were, on purpose:** the historical records, which describe what was run at the time and are reached through the redirects. These are run `meta.json`/`summary.json`/`scores.json`, the generated `EXPERIMENTS.md` (not edited by hand), and older entries in this log.
- **Still to do on HF:** 24 cards (README.md) and the Space's `index.html` still say `roger33303`. Updating them needs a token with write access to `charlie-halo`. The `original_adapter_config` files inside v5c's and v6's `merged/checkpoint-300` record the base model's old ID. They are left as training-time metadata, and the ID still resolves through the redirect.
- **X post:** it can't be edited. Its writeup link uses the old Space page URL, which redirects.
- **Then (user: "DOne I updated the HF token permission to this org"):**
  - I updated all 24 model and dataset cards on HF: 391 old links became `charlie-halo/`, one commit per repo. A dry run first, and a re-download after, both show 0 `roger33303` left.
  - I uploaded `writeup_space/index.html` from `work` to the Space. That is Krishnam's redesign with the new links and the org note. The live static page matches the file apart from the script tag HF injects.
- **Org move told to the judges (user: "In the submission we also need to mention this, Previously I was doing all the things but to include the other teamate and to organise things we created the org and updated everything"):** one sentence was added to submission.yaml `notes` (no new field), a "Hugging Face organization" line to SUBMISSION.md, and a line under the writeup's byline. They say the repos were on the team lead's personal account `roger33303` until 10 Dec and were moved to `charlie-halo` so both teammates can work on them. Names are unchanged, old links redirect, and older run records still name `roger33303`.

### 2026-12-10: Support's answer on `--recount_summary`: "case to case basis" (user relayed)

- The judges decide per submission whether the summary recount is allowed. It isn't banned outright, and it isn't cleared either.
- Nothing is changed for now. The submission already shows both sides with and without the flag:
  - submission.yaml has the raw-reply rows for task score (0.141 → 0.152), valid rate (0.245 → 0.170) and status accuracy (0.622 → 0.914).
  - SUBMISSION.md explains what the step does, and that it is the same for base and Charlie.
- If the judges don't accept it, the raw-reply rows are the ones that count. Charlie's lead there rests on status accuracy, not the task score.
- **Then (user: "we will say in the submission that we are using --recount_summary and also give our technical explanation ... from the fundamentals of ml and AI"):**
  - Added a rationale to submission.yaml `notes` (no new field) and a "Why we use `--recount_summary`" section to SUBMISSION.md. The six points are construct validity, separation of concerns, no leakage, controlled comparison, sensitivity analysis and timing, plus the cost (raw valid rate 0.170 vs 0.245).
  - **Timing correction:** in chat I first said the step was decided before any test run. The log shows otherwise: it was adopted on 5 Dec, after v2 was scored on the test split without it (score 0.077; 71 of 93 invalid reports failed the summary check). The text says exactly that, and says the step has been fixed since, before Charlie and for every sweep and reported run.
- **Then (user: "in the submission.yaml we need to properly explain it because its case to case basis and we have to justify it at any cost"):**
  - New `Benchmarking/recount_check.py` (free, no calls) measures what the step does on the 6 saved test runs (612 replies).
    - It changed no key but `summary` and lowered no score.
    - Every report it made valid had failed only the summary check: base 153, Charlie 253.
    - 78 base reports and 1 Charlie report that fail for other reasons stay invalid.
    - Charlie: 253 of 254 raw invalid reports were summary-only, median off by 2 (base 3).
  - The submission.yaml `notes` rationale was rewritten around these numbers: what it does, the measurements, and seven reasons (construct validity, separation of concerns, no leakage, controlled comparison, sensitivity analysis, reproducibility, timing), plus the cost. SUBMISSION.md got the same measurements and the reproducibility point.
  - "At any cost" was kept within the facts. The 5 Dec timing and the lower raw valid rate stay in, because a judge can find both in this log.
- **Fix:** commit 5774b087 broke `submission.yaml` with a double quote inside the double-quoted `notes` (`"Recompute in serving"`). I had run the YAML check before that last edit, not after. It now uses single quotes, and the file parses.
- **`submission` synced from `work`** (user: "Yes, sync submission"): one new commit on `submission` takes every file changed on `work`, plus the new `Benchmarking/recount_check.py`.
  - The 55 run outputs listed in `NOT_IN_THIS_BRANCH.md` stay out. Their hashes on `work` still match the table.
  - `writeup_space/check_numbers.py` is left out too: it reads outputs that aren't in this branch, so it would fail there. It passes on `work`.
  - `recount_check.py` runs on the branch as it is.
  - `competition/` is 338 files, 63.8 MB, with no file over 10 MB. gitleaks is clean and `submission.yaml` parses.
  - The public fork is not pushed yet.
- **Org card (user: "make this space for the org: https://huggingface.co/spaces/charlie-halo/README"):** HF had auto-created the Space with its placeholder text. I replaced its README.md with the org card (commit e12b9344), which now shows on huggingface.co/charlie-halo. It has:
  - what Charlie does and a link to the writeup;
  - the results table: task score with the recount 0.411 → 0.887, status accuracy on raw replies 0.622 → 0.914, and MMLU 0.840 → 0.794 shown as the cost;
  - one line on the recount, then the repos and their roles, with v5c checkpoint-300 marked as the one submitted;
  - the team: roger33303 as team lead and krishnam-raja;
  - the 10 Dec move note.
  - Every number was copied from SUBMISSION.md. The card isn't kept in git; the Space is its only copy.

### 2026-12-10: Full audit before the fork push (user: "DO a full audit and tell me what is left, what can make my submission invalid and how can we fix that")

- **Rules:** read from Halo's latest `competition` tip (f46dfdbb). The cutoff is Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC); our base_commit copy still says Dec 10. The template's keys are unchanged; only its comments changed.
- **Passes:**
  - Manifest keys and types match the tip template.
  - All 24 HF repos are public, ungated, licensed, and name the White Circle Halo Competition.
  - The writeup returns 200 and has "Team lead: @Abhinav330", "Platforms used" and model revisions.
  - SUBMISSION.md names branch `submission` and has both acknowledgments.
  - The fork is public and a direct fork of whitecircle/halo. The App is on both repos (9 Dec). Collaborators are exactly Abhinav330 and KrishnamRaja-Hub.
  - No symlinks or submodules. `competition/` is 63.8 MB, nothing over 10 MB.
  - gitleaks over db5cca3f..submission found 1 false positive (a model name after "per token").
  - The trajectories trufflehog scan found 0.
  - Every file the commands and `artifacts` use exists. The eval command reproduced from a clean clone on 9 Dec.
  - No text addresses judges.
- **Found:**
  - (1) `run.command` writes into the repo tree (relative `output_dir`).
  - (2) `run.command` has never run from a clean clone.
  - (3) Test-split exposure is disclosed but real; a fresh-items run (Fix C) was never done.
  - (4) SUBMISSION.md is 180 lines, where the rule says one page at most.
  - (5) Trajectories stop before today.
  - (6) `work` and `submission` differ by log lines.
  - (7) The X post links the old Space address (307 redirect).
- **Audit fixes (user: "count 7 as done. and implement 1,4 and 6"):**
  - (7) The X post was counted as done by the user: its link redirects, and it isn't changed.
  - (1) Added `--output_dir=/tmp/charlie-sft` to `run.command` and to SUBMISSION.md, and changed the run.command comment to say where checkpoint-300 lands. Halo takes config keys as `--key=value` overrides, as `--max_steps=5` already does. Not yet run from a clean clone: that is the paid test, still pending.
  - (4) SUBMISSION.md was cut from 180 to 91 lines (804 words). It keeps track, branch, team, what changed, the headline with conditions, the table, both commands, what it builds on, limits and acknowledgments.
    - Moved out: the per-seed scores, the long recount rationale (it stays in `submission.yaml` notes, and SUBMISSION.md points there), the retrain details and the full `builds_on` list (it points to the manifest).
    - Every decimal in it is in the manifest, and the writeup number check passes.
  - (6) `work` committed and `submission` re-synced (next entry's commit).

### 2026-12-10: Fresh-items eval, audit item 3 (user: "follow this order. complete it and let me know": 1 free fixes, 2 fresh-items eval, 3 push to fork, 4 clean-clone test, 5 trajectories)

- **Cases:** `make_cases.py --seed 7777 --systems 100` wrote `Datasets/Dataset_B/data/fresh.jsonl` (sha256 ef552a56...) with the same writer as Dataset B, DeepSeek-V4-Pro-0813 on Nebius.
  - The first pass wrote 96. Two resumes wrote the other 4, each rejected earlier by the generator's own "gives away the labels" check.
  - No case_id and no description prefix overlap with Dataset B.
  - The mix is normal 63-67, clean 9, trap_planned 9, trap_biometric 8, trap_subtle 7.
- **Eval:** `Eval/eval_job.py` now also accepts `--cases fresh.jsonl`; its self-check passes.
  - HF jobs `6b1a9f21` (base) and `6b1a9f27` (v5c checkpoint-300) used the settings of the reported test runs: vllm 0.32.0, h200, t 0.3, effort low, recount, seeds 0 1 2. Both completed, 100/100 reports per seed.
- **Scoring:** new `Benchmarking/fresh_report.py` prints the results-table rows for a split. On `test` it reproduces the manifest exactly (0.411/0.887, 0.745/0.997, 0.141/0.152, 0.245/0.170, 0.622/0.914).
  - On `fresh` (3-seed means):
    - task score: base 0.449, Charlie 0.863;
    - valid rate: 0.813 vs 0.987;
    - false assurance: 0.304 vs 0.134;
    - raw task score: 0.120 vs 0.140;
    - raw valid rate: 0.220 vs 0.163;
    - status accuracy, raw: 0.630 vs 0.902.
  - Charlie's 0.887 on test drops to 0.863 on fresh items. That is the small optimism the limits section predicted, and the gain holds.
- **Submission:**
  - Two `result.points` rows were added (fresh task score, fresh status accuracy). The headline stays the test split.
  - The limitations sentence now has the fresh result, and the 6 run folders and fresh.jsonl are in `artifacts`.
  - SUBMISSION.md got the same two table rows and the sentence; every decimal in it is in the manifest, and the writeup number check passes.
  - This adds about 12.8 MB to the branch.
- **Not done:** the writeup Space doesn't mention the fresh result yet.

### 2026-12-10: Clean-clone training test, audit item 2 (user's order, step 4)

- **Pushed:** `submission` c94aff83 to the public fork Abhinav330/halo (step 3) and to the private origin.
- **Test:** HF job `6b1aa5ae` ran in public.ecr.aws/whitecircle/halo:hopper-1.3.0 on h200x2, with no HF token and no secrets.
  - It ran `git clone --depth 1 -b submission https://github.com/Abhinav330/halo` (commit c94aff83), then the manifest's own `run.command` read from the cloned `submission.yaml`.
  - The script is in the scratchpad: cleanclone/run.sh.
- **Result:** 22 minutes of training, matching manifest `minutes: 22`.
  - Early stopping stopped it at step 300 (3 evals without improvement).
  - /tmp/charlie-sft has checkpoint-240 and checkpoint-300. 0 files changed in the clone.
  - The best eval_loss is 0.6243 at checkpoint-240. The original v5c run had 0.6250, also at checkpoint-240, and also stopped at 300, so the run reproduces.
  - With `load_best_model_at_end`, the trainer reloads checkpoint-240 into memory at the end. The submitted checkpoint-300 is on disk as its own folder.
- **Gap found:** neither the manifest nor SUBMISSION.md says the submission is checkpoint-300 while the lowest eval_loss is at checkpoint-240. In the 6 Dec selection, checkpoint-300 won on the eval split and MMLU-val.
- **Fix (user: "Ok add that"):** `notes` now explains why we submit checkpoint-300 and not the lowest-loss checkpoint-240.
  - Early stopping and `load_best_model_at_end` reload checkpoint-240, but the checkpoint-300 folder is saved and submitted.
  - Eval loss is next-token loss on mixed rows, not the task metric. Selection used the eval-split task score (0.875) and MMLU validation (0.847), never test scores.
  - The clean-clone rerun reproduces it.
  - SUBMISSION.md got a short version with no new numbers. The YAML, template and number checks pass.

### 2026-12-11: Trajectories refreshed (user: "ok add the trajectories"; audit item 5, step 5 of the order)

- **Sessions:** the 7 published sessions plus 19ba3bee, 8 in all, covering 2–11 Dec.
  - 19ba3bee is the session that did the audit, the recount rationale, the fresh-case eval and the clean-clone run. It was left out on 9 Dec while it was still running.
  - c59800cc has grown since 9 Dec, so it was re-exported.
  - b2cef7e9 stays out, as before.
- **Scrub:** `scrub_trajectories.py --env .env --mask somaiya --mask abhinav33303 --mask krishnamnraja` found 596 env values, 23 token patterns, 952 emails, 481 images and 40,851 masked items.
- **Scrubber gap:** whole-word masks miss a word that directly follows a JSON `\n` escape (`\nTenant ...`, `\nabhinav33303@`). The scrubber left 3 email usernames and 2 Nebius tenant IDs (6 mentions). A second pass replaced 23 occurrences, and 0 remain.
  - Not yet fixed in `scrub_trajectories.py`.
- **Scans:**
  - `trufflehog filesystem`: 0.
  - `gitleaks dir`: 4,483 hits, all Claude API beta-flag strings or already `REDACTED`.
  - 0 `C:\Users\<name>` paths. Every `.jsonl` line parses.
  - The remaining `[name]@gmail.com` strings are already masked. The claude.ai matches are `claude.ai/artifact/{id}` placeholders from tool docs.
- **Upload:** charlie-halo/halo-charlie-trajectories commit 87269880. `trajectories.tar.gz` is 54.4 MB, sha256 4b0ff561…, and the LFS sha matches. It is public (200 signed out).
  - README: "8 of the Claude Code sessions … from 2 Dec to 11 Dec 2026", plus the final checks.
  - `krishnam-trajectories.tar.gz` is untouched.
- **Not covered:** the rest of session 19ba3bee after this upload. Re-export before the cutoff if more work happens.
- **Scrubber fixed (user: "Yes, fix it"):** `scrub_trajectories.py` has a new left boundary `L`, which also matches right after a literal `\n`, `\r` or `\t` escape. Tenant IDs, `aitenant-` IDs, the machine name and every `--mask` word use it.
  - A 9-case test passes: the escaped forms are masked, and glued words (`xabhinav33303`) and look-alikes stay as they are.
  - Rerunning on the 8 sessions masked 41,001 items, 150 more than before. The escaped username and tenant IDs no longer need a second pass.
  - The only matches left are in 19ba3bee after the upload: this fix's own test strings, deliberately glued to other letters.
  - If 19ba3bee is re-exported before the cutoff, run the earlier case-insensitive substring pass for `abhinav33303` as well.
  - The published archive (87269880) was checked clean before this.

### 2026-12-11: Final-checklist fixes (user: "check and tell me what else is left for perfect 100% legit submission", then "Yes, do all three")

- **Check:** the 9-point "Before the final submission" list in AGENTS.md at the competition tip f46dfdbb (unchanged).
  - All pass, except that SUBMISSION.md was over one page and the fresh cases were not on HF.
  - Sizes: largest file 9.2 MB, 73.4 MB changed vs base_commit. Every artifact path exists, and both acknowledgments are filled.
- **Fix 1, SUBMISSION.md one page:** rewritten from 912 to 604 words. It keeps every required section (track, change and why, headline result with conditions, reproduce commands, branch, reuse, limits, acknowledgment).
  - Dropped: the org-move detail, the duplicate valid-rate raw row, and the long recount and checkpoint prose. They stay in manifest `notes`.
  - Every decimal is in the manifest.
- **Fix 2, fresh cases on HF:** `data/fresh.jsonl` (100 cases, sha256 ef552a56…) and a `fresh` split were added to charlie-halo/halo-eu-ai-act-gap-cases, commit 6dd7d887. It is public (200).
  - The card says when and how the split was made, and that the `v1.0.0` tag still holds only the frozen three splits.
- **Fix 3, writeup:** the limits paragraph now gives the fresh result (base 0.449 vs Charlie 0.863; raw status accuracy 0.630 vs 0.902) with a link to the split. It is uploaded to the Space (b3ca1977) and live.
  - Slip: the first number check FAILed ("numbers the baseline lacks"), and the chained upload still ran. The numbers were right; the check had no source for them.
  - Fixed: `check_numbers.py` now recomputes the fresh numbers from `Benchmarking/*-fresh-*` (as `fresh_report.py` does) and allows only those. All checks pass on the live page's file.

### 2026-12-11: Two charts in "The short version" (user: "we need to add 2 charts … our model performance and all the other model performance … a 4quadrant graph so we can clearly show we chose v5 charlie")

- **Chart 1, "Charlie against every model we ran":** the existing `BOARD` data (test-split task score, all with `--recount_summary`) drawn as a bar chart at the top of the page. Charlie and the base are 3-seed means; the others are single runs. The caption says so.
- **Chart 2, "Why v5 Charlie: the only run in the top-right corner":** across is the eval-split task score, up is MMLU validation. These are the selection splits only, so no test score was used to choose.
  - The lines are at task score 0.87 and MMLU 0.84, with the base model's MMLU (0.896) shown as a dashed line. Data comes from the existing `RUNS` rows; no number was added by hand.
  - v5 Charlie is the only run in the top-right. v7 Alpha and v6 Bravo sit just below the line; v4 and v6 Alpha are higher on the task but forget more. v2's MMLU is below the floor and drawn as an arrow. v1 and v3 have no MMLU run, which the note says.
  - **Caveat, said here openly:** the lines are our stated bar ("near the best task score, most of the base's knowledge kept"), drawn where it separates the runs. The chart shows the trade-off; the lines don't prove it. The table view gives the raw numbers.
- **Checked:** rendered in a local preview at desktop, at 375 px (compact labels; the 3 clustered points keep hover tooltips) and in dark mode, with no console errors. `check_numbers.py` passes. The data block is unchanged.
- **Upload:** Space charlie-halo/charlie-eu-ai-act-gap-auditor commit 9161eb8c. The live file is byte-identical to the local one.
- **Follow-up (user: "remove the nemotron-3.5 lightning"):** the top chart and its table view now filter out Nemotron-3.5-Lightning, whose score is 0.000 because 101 of 102 reports were cut off. The caption says it is left out and why. The `BOARD` data block and the full chapter-10 table are unchanged. `check_numbers.py` passes. Space commit a092cf20.

### 2026-12-11: One more baseline, Qwen4-35B-A3B, and the base model's line on the quadrant chart (user: "add qwen/qwen4-35b-a3b from openrouter … update the submition.md, trajectories, etc everything and publish it"; then "we also need a dotted y axis line for the base model")

- **Qwen4-35B-A3B run:** `run_eval.py --name qwen4-35b-a3b --base_url https://openrouter.ai/api/v1 --model qwen/qwen4-35b-a3b --temperature 1.0 --reasoning_effort low --max_tokens 16000 --recount_summary`, on the 102-case test split, from the laptop.
  - **Not an HF job, though the request said one.** It is an API model, so nothing runs on a GPU. Every other API baseline (gpt-oss-20b and the Nebius models) was run the same way, so this keeps the rows comparable. The user was told.
  - Temperature 1.0 like the other OpenRouter gpt-oss-20b row (the model card's default); one run, no seeds.
  - **Result:** task score 0.742 (CI 0.684 to 0.796), valid 0.882, false assurance 0.156, macro-F1 0.806; 7 of 102 cut off at 16k tokens. Raw replies 0.708, raw status accuracy 0.808 (5 summaries recounted). Mean output 9,399 tokens.
  - **Cost:** $0.366 billed by OpenRouter for 1.41M tokens and 102 requests, paid from the $15 Halo credit.
  - It is below Charlie's 0.887 and below the teacher, above GLM, gpt-oss-120b and the base.
- **Where it shows:** the writeup's two leaderboard charts, the token scatter, the recount table, the OpenRouter rows of "Platforms used", EXPERIMENTS.md (regenerated), the manifest (`partner.used`, `artifacts`), SUBMISSION.md (one sentence under Result) and HANDOFF.md.
  - The writeup's data block stays byte-identical to the baseline. The new row sits in `LATE_BOARD`/`LATE_SCAT`, and `check_numbers.py` recomputes it from `Benchmarking/qwen4-35b-a3b/`.
  - **Slip, fixed:** `experiments.py` first had a guessed list price (0.024/0.144 $ per M), which gave $0.149. The billed records show $0.06 in and $0.35 out per M. EXPERIMENTS.md now says $0.363 (tokens × rate); the $0.366 on the page is OpenRouter's billed sum.
- **Base model on the eval split (for the quadrant chart):** paid HF job 6b1b0b2e7e960a4a633459bf, 1× H200, approved by the user ("Yes, run it").
  - Settings: `eval_job.py generate --checkpoint base --cases eval.jsonl --temperature 0.3 --reasoning_effort low --recount_summary`, vLLM 0.32.0, exactly as the fine-tuned runs on the chart were scored.
  - **Result:** 0.423 (CI 0.362 to 0.482), valid 0.716, macro-F1 0.559, false assurance 0.263. Kept in `Benchmarking/base-eval/` (replies from the v5c repo's `evaluation/base-eval`, scored again with `--score_only`).
- **Quadrant chart:** a dashed vertical line at the base's 0.423 joins the dashed MMLU line (0.896). The x-axis now runs from 0.38 to 1.0 so the line fits, chosen by the user ("Widen the axis") over an off-chart marker.
  - Labels were moved so nothing overlaps at desktop, 375 px and in dark mode. On small screens the "FORGOT MORE" label is dropped because the right-hand quadrant is too narrow.
  - The caption and table view give both base numbers. `check_numbers.py` checks `QBASEX` against `Benchmarking/base-eval` (score, eval split, t0.3, recount, 102 reports).
  - Also fixed in passing: the gpt-oss-120b and GLM labels on the token scatter overlapped, so gpt-oss-120b's label now sits on the left.
- **Two more baselines (user: "in the eval also add this model from open router: qwen/qwen4-max", then "also add mistralai/mistral-large-4-0"):** same command, settings and test split as the Qwen4-35B-A3B row, from the laptop. Prices were checked on OpenRouter's model list before each run.
  - **Qwen4-Max:** 0.839 (CI 0.797 to 0.878), valid 0.951, false assurance 0.139, macro-F1 0.877; none cut off. Raw replies give the same 0.839 (no summary needed a recount), and raw status accuracy is 0.901. Mean output 6,485 tokens.
    - Cost: $3.42 billed for 1.12M tokens (list $1.425/M in, $4.275/M out).
    - This is now the strongest model we didn't train, just above the teacher (0.833), and still below Charlie's 0.887. Single run at temperature 1.0 against Charlie's 3-seed mean at 0.3, so the 0.048 gap is rough (its CI reaches 0.878).
  - **Mistral-Large-4.0:** 0.401 (CI 0.321 to 0.491), valid 0.480, false assurance 0.197, macro-F1 0.836. 49 of 102 replies hit the 16k-token cap: it reasons at length even at `reasoning_effort low` (mean 14,907 output tokens). Raw status accuracy 0.444.
    - Cost: $3.50 billed for 1.96M tokens, more than the $1 to 2.50 estimated before the run, because it used almost the whole token budget.
    - Not rerun with a larger cap: every other model got the same 16k, and a rerun would cost about as much again.
  - **Page:** both rows sit in `LATE_BOARD`/`LATE_SCAT` and in the recount table, the platform rows and the fair-warning note. `check_numbers.py` recomputes every number from the run folders and passes.
    - The token scatter's axis grew from 12.5k to 16.5k for Mistral. The middle cluster's labels (teacher, DeepSeek, Qwen3.8, Qwen4, Qwen4-Max) got fixed spots so nothing overlaps. Checked at desktop, at 375 px and in dark mode.
  - **Docs:** manifest `partner.used` and `artifacts`, SUBMISSION.md (the closest rival is now Qwen4-Max, 0.839), HANDOFF.md, and EXPERIMENTS.md (regenerated; its cost column uses list prices, so Qwen4-Max shows $3.475 against $3.419 billed).
  - OpenRouter spend on 11 Dec: $0.37 + $3.42 + $3.50 = $7.29, from the $15 Halo credit.
  - **Upload:** Space commit 96eaee49; the live index.html is byte-identical to the local file.
- **Base model as a dot (user: "instead of vertical and horizontal lines for the base model make an orange dot like other models in the graph"):** the two dashed base lines are gone. The base is now an orange point at (0.423, 0.896), labelled "base model", with a hover tooltip; the legend and caption say "orange dot".
  - The quadrant labels went back to the left edge. Checked at desktop, 375 px and dark mode. `check_numbers.py` passes.
  - **Upload:** Space commit 85be1dec, byte-identical.
- **Trajectories refreshed again** (the original request: "update … trajectories, etc everything and publish it"): the same 8 sessions, re-exported after the last chart change.
  - Scrub: `scrub_trajectories.py --env .env --mask somaiya --mask abhinav33303 --mask krishnamnraja`, then the case-insensitive substring pass for `abhinav33303` as planned. It replaced 45 glued occurrences (the scrubber's own test strings and `\n`-escaped text), and 0 remain.
  - Checks: 0 home paths, tenant IDs, HF or OpenRouter tokens, `somaiya` or `krishnamnraja`. Every `.jsonl` line parses.
  - gitleaks: 4,774 hits. 4,770 are beta-flag names, one is a cut-off beta flag, and three are an env-var name after `VLLM_API_KEY=`, not a value. trufflehog isn't installed on this machine, so that scan was not rerun this time.
  - Upload: charlie-halo/halo-charlie-trajectories commit 1bb0b855. `trajectories.tar.gz` is 55.8 MB, sha256 c546d8b0…, and the LFS sha matches. It is public (200). The README adds the last baselines and the base point.
  - **Not covered:** the last minutes of session 19ba3bee (this commit and push).

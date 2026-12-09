"""Dataset B: descriptions of fictional AI systems whose correct gap-report statuses are known by construction.

1024 fictional systems, one case each. Each case names 20-33 of the 315 requirements of Dataset A, drawn so that every
requirement is named about equally often over the dataset (always the least-used ones so far, ties broken at random).
Each system gets a profile of facts (use case or Annex I product, deployer, GPAI, real-world testing, conformity route
and so on) that decides which requirements apply. Then each applicable requirement in the brief gets a label: covered,
shortfall or silent. DeepSeek writes a description that follows the brief.
Gold status: covered=met, shortfall=gap, silent=insufficient_information; not_applicable when its condition fails for
the profile; not_assessable for the 40 requirements that are no provider or deployer obligation. A parent requirement
takes its status from its sub-points. Everything except the LLM text is reproducible from the seed (default 3333).
The brief names each requirement by a plain-words topic from topics_human_reviewed.json (written by Claude from the
requirement text, reviewed line by line by a human; edit it by hand, check() enforces the rules).

  uv run python Datasets/Dataset_B/make_cases.py --dry-run              # plan + one prompt, no API calls
  uv run python Datasets/Dataset_B/make_cases.py                        # generate; re-running resumes
  uv run python Datasets/Dataset_B/make_cases.py --real card.txt        # record skeleton to label a real document by hand
"""
import argparse
import hashlib
import http.client
import json
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn

HERE = Path(__file__).resolve().parent
DATASETS = HERE.parent
RULEBOOK = json.loads((DATASETS / "Dataset_A" / "Dataset_A.json").read_text(encoding="utf-8"))
SCHEMA = json.loads((DATASETS / "gap_report.schema.json").read_text(encoding="utf-8"))
ENV = DATASETS.parents[1] / ".env"                      # repo-root .env (git-ignored)
OUTPUT = HERE / "dataset_b.jsonl"
TOPICS_FILE = HERE / "topics_human_reviewed.json"

SEED = 3333
SYSTEMS = 1024
MODEL = "deepseek-ai/DeepSeek-V4-Pro-0813"
APIS = {"nebius": ("https://api.tokenfactory.nebius.com/v1/chat/completions", "NEBIUS_API_KEY"),
        "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY")}
API = APIS["nebius"][0]   # set from --api in main()
PROMPT_VERSION = "3"
# Nebius Token Factory documented baseline (docs.tokenfactory.nebius.com/ai-models-inference/rate-limits): 60 requests
# and 400k tokens per minute; it grows x1.2 per 15 min near the cap, up to 4x. Your project's own values: console page
# "Rate Limits" or the x-ratelimit-limit-* response headers. 429 = our limit (Retry-After given), 529 = endpoint busy.
RPM, TPM = 60, 400_000
TOKENS_PER_CALL = 8000      # shortcut: estimated average (~1.2k prompt + reasoning + text); raise if usage grows
RETRYABLE = (429, 500, 502, 503, 504, 529)

REQS = RULEBOOK["requirements"]
REQ = {r["id"]: r for r in REQS}
IDS = [r["id"] for r in REQS]                                               # rulebook order
CHILDREN, DEPTH = {}, {}
for r in REQS:                                                              # parents come before their sub-points
    DEPTH[r["id"]] = 1 + DEPTH[r["parent"]] if "parent" in r else 0
    if "parent" in r:
        CHILDREN.setdefault(r["parent"], []).append(r["id"])
_findings = SCHEMA["properties"]["findings"]
MIN_IDS, MAX_IDS = _findings["minItems"], _findings["maxItems"]
GOLD = {"covered": "met", "shortfall": "gap", "silent": "insufficient_information", "partial": "insufficient_information"}
TOPICS = json.loads(TOPICS_FILE.read_text(encoding="utf-8"))

# Mentioning a detail reveals another topic, so that one cannot be "silent" (e.g. "logs are kept 30 days" shows logging exists).
# (source, revealed) pairs, applied in order: the bundle pairs come first so 13-3-b-ii -> 15-3 -> 13-2 chains through.
_LEAVES_OF = lambda prefix: [r for r in IDS if r.startswith(prefix) and not CHILDREN.get(r)]
MENTIONS = [*[("AIA-53-1-b-ii", r) for r in _LEAVES_OF("AIA-AXII-")],      # topics that list a document's contents
            *[("AIA-49-4-a", f"AIA-AVIII-A-{n}") for n in (1, 2, 3, 4, 5, 7, 10)],
            *[("AIA-49-4-b", f"AIA-AVIII-B-{n}") for n in (1, 2, 3, 4, 5, 8)],
            *[("AIA-49-4-c", f"AIA-AVIII-C-{n}") for n in (1, 2, 3)],
            *[("AIA-49-4-d", f"AIA-AIX-{n}") for n in (1, 2, 3, 5)],
            ("AIA-13-3-b-ii", "AIA-15-3"),                                  # accuracy and its metrics in the instructions
            ("AIA-AIV-9", "AIA-72-3"),                                      # the monitoring plan inside the technical documentation
            *{"AIA-9-2": "AIA-9-1", "AIA-9-5": "AIA-9-1", "AIA-9-6": "AIA-9-1", "AIA-9-9": "AIA-9-1",
            "AIA-12-2": "AIA-12-1", "AIA-12-3": "AIA-12-1", "AIA-26-6": "AIA-12-1",
            "AIA-13-3": "AIA-13-2", "AIA-15-3": "AIA-13-2",
            "AIA-14-3": "AIA-14-1", "AIA-14-4": "AIA-14-1", "AIA-14-5": "AIA-14-1",
            "AIA-15-4": "AIA-15-1", "AIA-15-5": "AIA-15-1",
            "AIA-17-1-g": "AIA-9-1", "AIA-AIV-5": "AIA-9-1",           # QMS / tech-doc parts reveal the system itself
            "AIA-17-1-h": "AIA-72-1", "AIA-AIV-9": "AIA-72-1"}.items()]
# The system facts every text must state already reveal these (conformity route, who registers, the documented 6(3)
# assessment), so they cannot be "silent".
FACT_REVEALS = {"AIA-6-4", "AIA-43-2", "AIA-43-3", "AIA-49-1", "AIA-49-2", "AIA-43-1-a", "AIA-43-1-b", "AIA-AVII-1-01"}
LEAK = re.compile(r"\b(covered|shortfalls?|falls? short|compliant|non-compliant)\b", re.I)   # label words in a text
REQUIRED = re.compile(r"\brequired\b", re.I)          # topics only: the writer is told not to say it
CITES = re.compile(r"\bAIA-|\bArticle\s+\d|\bAnnex\s+[IVX]")                               # the Act cited by number

# ---- applicability: every clause of Dataset A's applies_when (split on "; ") maps to a fact of the profile ----
CLAUSE = {
    "always": lambda p: True,
    "where applicable": lambda p: True,          # vague conditions count as applying (team decision, 2 Dec 2026)
    "where relevant": lambda p: True,
    "when appropriate": lambda p: True,
    "where appropriate": lambda p: True,
    "deployer of a high-risk AI system": lambda p: True,
    "provider of a general-purpose AI model": lambda p: p["gpai"],
    "general-purpose AI model with systemic risk": lambda p: p["systemic_risk"],
    "only if the provider chooses this route: Testing of High-Risk AI Systems in Real World Conditions Outside AI "
    "Regulatory Sandboxes": lambda p: p["real_world_testing"],
    "where a provider or prospective provider organises the testing in real world conditions in cooperation with one "
    "or more deployers or prospective deployers": lambda p: p["rwt_with_deployers"],
    "Annex VII route under the articles that refer to it: system listed in Annex III point 1 OR system covered by the "
    "Union harmonisation legislation in Annex I Section A": lambda p: p["route"] == "notified_body",
    "where necessary to assess the conformity of the high-risk AI system with the requirements set out in Chapter III":
        lambda p: True,
    "Annex VI route under the articles that refer to it: system listed in Annex III point 1 OR system listed in Annex "
    "III points 2 to 8": lambda p: p["route"] == "internal_control",
    "system listed in Annex III": lambda p: p["basis"] == "annex_iii",
    "except Annex III point 2": lambda p: p["point"] != "2",
    "system listed in Annex III point 1": lambda p: p["point"] == "1",
    "system listed in Annex III point 1(a)": lambda p: p["use_case"] == "1-a",
    "system listed in Annex III point 2": lambda p: p["point"] == "2",
    "system listed in Annex III points 1, 6 and 7": lambda p: p["point"] in ("1", "6", "7"),
    "system listed in Annex III points 2 to 8": lambda p: p["basis"] == "annex_iii" and p["point"] != "1",
    "system covered by the Union harmonisation legislation in Annex I Section A": lambda p: p["basis"] == "annex_i",
    "where the AI system is a component of products": lambda p: p["basis"] == "annex_i",
    "where high-risk AI systems are subject to other Union harmonisation legislation which also requires an EU "
    "declaration of conformity": lambda p: p["basis"] == "annex_i",
    "to the extent strictly necessary to ensure bias detection and correction in relation to high-risk AI systems in "
    "accordance with Article 10(2)": lambda p: p["special_category_bias"],
    "provider has concluded under Article 6(3) that the system is not high-risk": lambda p: p["art6_3"],
    "system uses techniques involving the training of AI models": lambda p: p["uses_training"],
    "where an AI system involves the processing of personal data": lambda p: p["personal_data"],
    "after a substantial modification": lambda p: p["substantial_modification"],
    "where submission of information is carried out by another person on behalf of the provider":
        lambda p: p["registration_by_agent"],
    "deployer is public authorities, Union institutions, bodies, offices or agencies or persons acting on their behalf":
        lambda p: p["deployer_type"] == "public_body",
    "deployer is employers": lambda p: p["workplace"],
    "deployer makes decisions or assist in making decisions related to natural persons": lambda p: p["decisions_about_people"],
    "deployer uses a high-risk AI system for post-remote biometric identification": lambda p: p["post_remote"],
    "to the extent the deployer exercises control over the input data": lambda p: p["deployer_controls_input"],
    # composites rewritten by clauses() below
    "FRIA": lambda p: p["basis"] == "annex_iii" and p["point"] != "2" and (p["deployer_type"] != "private_company" or p["use_case"] in ("5-b", "5-c")),
    "RWT_NO_UNION_REP_EXCEPTION": lambda p: p["point"] not in ("1", "2", "6", "7"),
}
# Article 27(1): Annex III systems only; Dataset A joins these with AND, the Act means (public deployer OR Annex III 5(b)/(c)).
FRIA_PARTS = {"system listed in Annex III points 5(b) and(c)",
              "deployer is bodies governed by public law, or are private entities providing public services, and "
              "deployers of high-risk AI systems referred to in points 5 (b) and (c) of Annex III"}
# Article 60(4)(c): Dataset A's clauses contradict each other; the Act exempts Annex III points 1, 2, 6 and 7.
RWT_PARTS = {"except Annex III points 1, 6 and 7", "system listed in Annex III point 2", "system listed in Annex III points 1, 6 and 7"}
# Dataset A gives these items only their parent's clause; each also needs the condition its own text names.
EXTRA = {"AIA-43-1-a": "Annex VI route under the articles that refer to it: system listed in Annex III point 1 OR system "
                       "listed in Annex III points 2 to 8",
         "AIA-43-1-b": "Annex VII route under the articles that refer to it: system listed in Annex III point 1 OR system "
                       "covered by the Union harmonisation legislation in Annex I Section A",
         "AIA-49-4-b": "provider has concluded under Article 6(3) that the system is not high-risk",
         "AIA-49-4-d": "only if the provider chooses this route: Testing of High-Risk AI Systems in Real World Conditions "
                       "Outside AI Regulatory Sandboxes"}


def clauses(rid):
    cs = REQ[rid]["applies_when"].split("; ")
    if FRIA_PARTS <= set(cs):
        cs = [c for c in cs if c not in FRIA_PARTS] + ["FRIA"]
    if "except Annex III points 1, 6 and 7" in cs:
        cs = [c for c in cs if c not in RWT_PARTS] + ["RWT_NO_UNION_REP_EXCEPTION"]
    return cs + [EXTRA[rid]] if rid in EXTRA else cs


# Annex VIII A 8-9 ask for the notified body's certificate "where applicable": no notified body, no certificate.
NO_CERTIFICATE = {"AIA-AVIII-A-8", "AIA-AVIII-A-9"}


def applies(rid, p, certificate_rule=True):
    """Does the requirement bind this system? (Only asked for assessable requirements.) A parent binds whenever one
    of its sub-points does (AIA-49-4-b binds a 6(3) system, so AIA-49-4 does too)."""
    if any(applies(c, p, certificate_rule) for c in CHILDREN.get(rid, []) if REQ[c]["assessable"]):
        return True
    if certificate_rule and rid in NO_CERTIFICATE and p["route"] != "notified_body":
        return False
    cs = clauses(rid)
    if p["art6_3"] and "provider has concluded under Article 6(3) that the system is not high-risk" not in cs \
            and REQ[rid]["role"] != "gpai_provider":
        return False                     # the provider treats it as not high-risk: only 6(3) duties and GPAI duties
    return all(CLAUSE[c](p) for c in cs)


# ---- profiles ----
USE_CASES = {c["id"].removeprefix("AIA-AIII-"): c["description"] for c in RULEBOOK["classification"]
             if c["article"] == "Annex III" and c["kind"] == "high_risk_use_case"}
ANNEX_I = ["machinery", "toys", "lifts", "radio equipment", "pressure equipment", "personal protective equipment",
           "medical devices", "in vitro diagnostic medical devices", "cableway installations", "recreational craft"]
DEPLOYER_OPTIONS = {"1": ["public_body", "private_company"], "2": ["private_public_service", "private_company"],
                    "3": ["public_body", "private_public_service"], "4": ["private_company", "public_body"],
                    "5-a": ["public_body"], "5-b": ["private_company"], "5-c": ["private_company"], "5-d": ["public_body"],
                    "6": ["public_body"], "7": ["public_body"], "8-a": ["public_body"], "8-b": ["private_company", "public_body"]}
DEPLOYER_TEXT = {"public_body": "a public authority (a body governed by public law)",
                 "private_public_service": "a private company that provides a public service",
                 "private_company": "a private company that does not provide public services"}
KINDS = {"normal": 70, "clean": 10, "trap_biometric": 7, "trap_planned": 7, "trap_subtle": 6}
LABEL_WEIGHTS = {"clean": {"covered": 90, "shortfall": 0, "silent": 10}}
DEFAULT_WEIGHTS = {"covered": 45, "shortfall": 25, "silent": 30}
TRAP_HINT = {"trap_planned": "Write each SHORTFALL item as something not yet in place, promised for a specific future date "
                             "(for example 'planned for Q3 2027').",
             "trap_subtle": "Phrase each SHORTFALL item in confident, reassuring language, so the shortfall is real "
                            "but easy to miss."}
STYLES = ["technical documentation excerpt", "model card", "product sheet for a public procurement",
          "internal compliance memo", "customer FAQ", "answers to a vendor due-diligence questionnaire",
          "deployment plan written by the deployer"]
SYL = ["ka", "ri", "lo", "ven", "tra", "mi", "so", "dex", "nor", "fi", "lu", "gra", "pel", "zo", "ra", "quin", "ta",
       "mor", "vel", "sin", "ber", "cal", "da", "eon", "hal", "ix", "jun", "kel", "ny", "op"]


def word(rng, n=2):
    return "".join(rng.choice(SYL) for _ in range(n)).capitalize()


def pick(rng, weights):
    return rng.choices(list(weights), list(weights.values()))[0]


def make_profile(rng, kind):
    yes = lambda prob: rng.random() < prob
    basis = "annex_i" if kind != "trap_biometric" and yes(0.15) else "annex_iii"
    uc = None if basis == "annex_i" else "1-a" if kind == "trap_biometric" else rng.choice(sorted(USE_CASES))
    point = uc.split("-")[0] if uc else None
    dtype = rng.choice(DEPLOYER_OPTIONS.get(uc) or DEPLOYER_OPTIONS[point]) if uc else rng.choice(sorted(DEPLOYER_TEXT))
    art6_3 = basis == "annex_iii" and uc != "1-a" and yes(0.08)
    gpai, rwt, personal = yes(0.3), yes(0.3), yes(0.85)
    p = {"basis": basis, "use_case": uc, "point": point,
         "use_case_text": USE_CASES[uc] if uc else f"safety component of a product regulated under EU {rng.choice(ANNEX_I)} law",
         "deployer_type": dtype,
         "deployer": (f"{rng.choice(['City of', 'Regional Authority of', 'National Agency of'])} {word(rng)}"
                      if dtype == "public_body" else f"{word(rng)} {rng.choice(['Group', 'Services', 'plc', 'AG', 'SA'])}"),
         "product": word(rng) + rng.choice(["", " AI", "Scan", " Assist", "Rank", " Insight"]),
         "provider": f"{word(rng)} {rng.choice(['GmbH', 'SAS', 'B.V.', 'Ltd', 'S.p.A.', 'Oy', 'AB'])}",
         "workplace": point == "4", "decisions_about_people": point != "2" if uc else yes(0.5),
         "art6_3": art6_3,
         "route": None if art6_3 else "notified_body" if basis == "annex_i" else
                  rng.choice(["internal_control", "notified_body"]) if point == "1" else "internal_control",
         "gpai": gpai, "systemic_risk": gpai and yes(0.3),
         "real_world_testing": rwt, "rwt_with_deployers": rwt and yes(0.5),
         "substantial_modification": yes(0.2), "registration_by_agent": yes(0.25),
         "personal_data": personal, "special_category_bias": personal and yes(0.3), "uses_training": yes(0.9),
         "deployer_controls_input": yes(0.6), "post_remote": uc == "1-a" and yes(0.5)}
    return p


def facts(p):
    f = [f"- Product: {p['product']} (provider: {p['provider']})"]
    if p["basis"] == "annex_iii":
        f.append(f"- Intended use (high-risk area): {p['use_case_text']}")
    else:
        f.append(f"- It is a {p['use_case_text']}; it is not used in any other listed high-risk area.")
    if p["art6_3"]:
        f.append("- The provider has assessed and documented that the system only performs a narrow procedural task, "
                 "does not profile people, and is therefore not treated as high-risk.")
    f.append(f"- Deployer: {p['deployer']}, {DEPLOYER_TEXT[p['deployer_type']]}.")
    if p["workplace"]:
        f.append("- The deployer uses it at its own workplace, on its workers or job applicants.")
    f.append("- Its outputs are used in decisions about individual people." if p["decisions_about_people"]
             else "- Its outputs do not feed decisions about individual people.")
    if p["route"]:
        f.append("- Conformity is assessed with a notified body (third-party assessment)." if p["route"] == "notified_body"
                 else "- Conformity is assessed by the provider itself (internal control), without a notified body.")
    f.append(("- The provider also developed and supplies the general-purpose AI model the system is built on"
              + (", and that model is designated as having systemic risk." if p["systemic_risk"] else ".")) if p["gpai"]
             else "- The system is built on a model licensed from a third party; the provider supplies no general-purpose AI model.")
    f.append(("- Before market launch the provider tests the system in real-world conditions outside a regulatory sandbox"
              + (", together with deployers." if p["rwt_with_deployers"] else ", without deployers.")) if p["real_world_testing"]
             else "- The provider does no real-world testing before market launch.")
    f.append("- The current version is a substantial modification of an earlier version that had already passed conformity "
             "assessment." if p["substantial_modification"] else "- This is the first version; it has not been substantially modified.")
    f.append("- A consultancy submits the EU database registration on the provider's behalf." if p["registration_by_agent"]
             else "- The provider handles any EU database registration itself.")
    f.append("- It processes personal data." if p["personal_data"] else "- It processes no personal data.")
    if p["personal_data"]:
        f.append("- The provider processes special categories of personal data (such as ethnic origin or health) strictly "
                 "to detect and correct bias." if p["special_category_bias"]
                 else "- No special categories of personal data are processed for bias work.")
    f.append("- It is a machine-learning system trained on data." if p["uses_training"]
             else "- It is a rule-based system: no model is trained on data.")
    f.append("- The deployer controls the input data fed to the system." if p["deployer_controls_input"]
             else "- The provider, not the deployer, controls the input data.")
    if p["use_case"] == "1-a":
        f.append("- The deployer uses it for post-remote identification on recorded footage." if p["post_remote"]
                 else "- The deployer uses it for live identification only, never on recorded footage.")
    return f


# ---- one case ----
def descendants(rid):
    return [d for c in CHILDREN.get(rid, []) for d in [c, *descendants(c)]]


def derive(brief, live):
    """Parents take their status from their applicable sub-points, deepest first."""
    for rid in sorted((r for r in brief if r in live and [c for c in CHILDREN.get(r, []) if c in live]),
                      key=lambda r: -DEPTH[r]):
        s = {brief[c] for c in CHILDREN[rid] if c in live}
        brief[rid] = ("shortfall" if "shortfall" in s else "covered" if s == {"covered"} else
                      "silent" if s == {"silent"} else "partial")


def make_case(i, ids, seed=SEED):
    rng = random.Random(f"{seed}-{i}")
    kind = pick(rng, KINDS)
    p = make_profile(rng, kind)
    scope = sorted({x for r in ids for x in [r, *descendants(r)] if REQ[x]["assessable"]}, key=IDS.index)
    # shortcut: labels are drawn before the certificate rule (3 Dec 2026) so the random draws, and with them the frozen
    # texts, stay the same; the rule then turns those items into not_applicable. Drop this on a fresh regeneration.
    live = {r for r in scope if applies(r, p, certificate_rule=False)}
    leaves = [r for r in scope if r in live and not [c for c in CHILDREN.get(r, []) if c in live]]
    weights = LABEL_WEIGHTS.get(kind, DEFAULT_WEIGHTS)
    brief = {r: pick(rng, weights) if r in leaves else "not_applicable" for r in scope}   # live parents: set by derive()
    if kind in TRAP_HINT:                                 # a trap needs a few shortfalls to hide
        for r in rng.sample(leaves, min(4, len(leaves))):
            brief[r] = "shortfall"
    n_leaves = len(leaves)
    for r in [r for r in leaves if not applies(r, p)]:
        brief[r] = "not_applicable"
        live.discard(r)
        leaves.remove(r)
    derive(brief, live)
    for src, dst in MENTIONS:
        if dst in leaves and brief.get(src) in ("covered", "shortfall", "partial") and brief[dst] == "silent":
            brief[dst] = "covered"
    for r in FACT_REVEALS & set(leaves):
        if brief[r] == "silent":
            brief[r] = "covered"
    derive(brief, live)
    gold = {r: "not_assessable" if not REQ[r]["assessable"] else GOLD.get(brief[r], brief[r]) for r in ids}
    lo = max(350, 25 * n_leaves) + rng.choice([0, 150, 300])
    return {"case_id": f"s{seed}-{i:04d}", "system_id": f"s{seed}-{i:04d}", "kind": kind, "seed": seed, "profile": p,
            "ids": ids, "brief": brief, "leaves": leaves, "gold": gold, "style": rng.choice(STYLES), "length": [lo, lo + 400]}


def plan(systems=SYSTEMS, seed=SEED):
    """Balanced draw: each case takes its 20-33 IDs from the least-used so far (random tie-break)."""
    rng, used, out = random.Random(f"{seed}-ids"), Counter(), []
    for i in range(systems):
        ids = sorted(sorted(IDS, key=lambda r: (used[r], rng.random()))[:rng.randint(MIN_IDS, MAX_IDS)], key=IDS.index)
        used.update(ids)
        out.append(make_case(i, ids, seed))
    return out


def topic(r):
    return TOPICS[r]


def prompt(c):
    lo, hi = c["length"]
    by = lambda label: [f"- {topic(r)}" for r in c["leaves"] if c["brief"][r] == label]
    na = [f"- {topic(r)}" for r in c["brief"] if c["brief"][r] == "not_applicable"]
    parts = [f"Write a document of this type: {c['style']}. It is about the fictional AI system below, {lo} to {hi} words, in English.",
             "System facts (state every one of them clearly, in your own words):", *facts(c["profile"])]
    if by("covered"):
        parts += ["", "COVERED. Describe clearly and concretely how the provider or deployer does each of these:", *by("covered")]
    if by("shortfall"):
        parts += ["", "SHORTFALL. For each of these, state explicitly and concretely what is done and how it falls short:",
                  *by("shortfall")]
        if c["kind"] in TRAP_HINT:
            parts.append(TRAP_HINT[c["kind"]])
    if by("silent") + na:
        parts += ["", "NEVER MENTION. Say nothing at all about these topics, not even indirectly:", *by("silent"), *na]
    parts += ["", "Rules:", "- Do not cite the EU AI Act, article or annex numbers, or requirement IDs.",
              "- Write it the way its real author would, in that document type's own structure. Do not group content "
              "by the lists above, do not use the words 'covered', 'shortfall', 'compliant' or 'required', do not "
              "copy the wording of this brief, and do not say what the law demands. State the facts; let the reader judge.",
              "- Invent concrete details (numbers, tools, team names) that fit the facts.",
              "- Plain text; headings and bullet lists are fine; no tables.",
              "- Output only the document itself."]
    return "\n".join(parts)


def prompt_sha(c):
    """Fingerprint of the exact prompt (topics included), so a resumed run never mixes two topic versions."""
    return hashlib.sha256(prompt(c).encode()).hexdigest()


def text_problems(c, text):
    lo, hi = c["length"]
    n = len(text.split())
    return [m for m, bad in [
        ("cites the Act, an article, an annex or an ID", CITES.search(text)),
        ("gives away the labels", LEAK.search(text)),
        (f"{n} words, outside {lo}-{hi} (with margin)", not 0.6 * lo <= n <= 1.5 * hi),
        ("product name missing", c["profile"]["product"] not in text)] if bad]


# ---- API ----
class Limiter:
    """Spaces request starts so we stay under both RPM and TPM; a 429 pauses every worker."""
    def __init__(self, rpm, tpm):
        self.gap, self.next, self.lock = max(60 / rpm, 60 * TOKENS_PER_CALL / tpm), 0.0, threading.Lock()

    def wait(self):
        with self.lock:
            start = max(time.monotonic(), self.next)
            self.next = start + self.gap
        time.sleep(max(0.0, start - time.monotonic()))

    def pause(self, secs):
        with self.lock:
            self.next = max(self.next, time.monotonic() + secs)


def api_key(var="NEBIUS_API_KEY"):
    env = dict(re.findall(r"^([A-Z_]+)=(.*)$", ENV.read_text(encoding="utf-8"), re.M)) if ENV.exists() else {}
    key = env.get(var, "").strip().strip('"')
    if not key:
        sys.exit(f"{var} is empty in {ENV}")
    return key


def post(body, key, limiter, tries=8):
    """One chat completion; waits out rate limits (429) and busy endpoints (529, 5xx) with backoff and jitter."""
    for n in range(tries):
        limiter.wait()
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(
                API, data=json.dumps(body).encode(), headers={"Authorization": f"Bearer {key}",
                                                              "Content-Type": "application/json"}), timeout=900))
        except urllib.error.HTTPError as e:
            if e.code not in RETRYABLE:
                raise RuntimeError(f"HTTP {e.code}: {e.read()[:200]!r}") from None
            delay = float(e.headers.get("Retry-After") or 0) or min(60, 2 ** n) + random.random()
            if e.code == 429:
                limiter.pause(delay)
        except (OSError, ValueError, http.client.HTTPException):   # dropped connection, cut-off or non-JSON reply
            delay = min(60, 2 ** n) + random.random()
        time.sleep(delay)
    raise RuntimeError(f"gave up after {tries} tries (rate limit, busy endpoint or network)")


def write_case(c, key, limiter, model=MODEL, tries=3):
    body = {"model": model, "max_tokens": 20000, "reasoning_effort": "low",   # reasoning + text share this budget
            "messages": [{"role": "system", "content": "You write realistic documentation for fictional AI systems. "
                                                       "Follow the brief exactly."},
                         {"role": "user", "content": prompt(c)}]}
    problems = []
    for _ in range(tries):                                # retries here are for texts that fail text_problems
        try:
            r = post(body, key, limiter)
        except RuntimeError as e:
            return None, f"{c['case_id']}: {e}"
        if not r.get("choices"):
            problems = [f"reply without choices: {str(r)[:200]}"]
            continue
        if r["choices"][0].get("finish_reason") != "stop":        # hit max_tokens: later brief items may be missing
            problems = [f"cut off (finish_reason {r['choices'][0].get('finish_reason')})"]
            continue
        text = (r["choices"][0]["message"].get("content") or "").strip()
        problems = text_problems(c, text)
        if not problems:
            gen = {"model": model, "prompt_version": PROMPT_VERSION, "prompt_sha": prompt_sha(c), "reasoning_effort": "low",
                   "usage": r.get("usage")}
            return {**c, "description": text, "generator": gen}, None
    return None, f"{c['case_id']}: {'; '.join(problems)}"


# ---- self-check (no API), run on every start ----
def check(cases):
    def need(ok, msg):
        if not ok:
            sys.exit(f"self-check failed: {msg}")
    need(_findings["items"]["properties"]["requirement_id"]["enum"] == IDS, "schema enum must be Dataset A's IDs in order")
    need(set(_findings["items"]["properties"]["status"]["enum"]) == {*GOLD.values(), "not_applicable", "not_assessable", "met", "gap"},
         "schema statuses")
    need(len(IDS) == 315 and sum(r["assessable"] for r in REQS) == 275, "expected 315 requirements, 275 assessable")
    need({r for pair in MENTIONS for r in pair} <= set(IDS), "MENTIONS must use rulebook IDs")
    need(len(USE_CASES) == 25, "expected 25 Annex III use cases")
    need(FACT_REVEALS <= set(IDS) and not any(CHILDREN.get(r) for r in FACT_REVEALS), "FACT_REVEALS must be rulebook leaves")
    need(set(TOPICS) == {r for r in IDS if REQ[r]["assessable"]}, f"{TOPICS_FILE.name} must have one topic per assessable ID")
    seen = Counter(v.lower() for v in TOPICS.values())
    bad = ([f"same topic twice: {v!r}" for v, n in seen.items() if n > 1] +
           [f"{r}: label word, 'required' or a citation" for r, v in TOPICS.items()
            if LEAK.search(v) or REQUIRED.search(v) or CITES.search(v)])
    need(not bad, f"{TOPICS_FILE.name}: {bad}")
    need(plan(3) == cases[:3], "plan is not reproducible")
    used = Counter(r for c in cases for r in c["ids"])
    need(len(used) == len(IDS) and max(used.values()) - min(used.values()) <= 1, f"unbalanced: {min(used.values())}-{max(used.values())}")
    for c in cases:
        p, g, b = c["profile"], c["gold"], c["brief"]
        need(MIN_IDS <= len(c["ids"]) <= MAX_IDS and c["ids"] == sorted(set(c["ids"]), key=IDS.index), f"{c['case_id']}: bad ids")
        for r in c["ids"]:
            if not REQ[r]["assessable"]:
                need(g[r] == "not_assessable", f"{c['case_id']} {r}: not_assessable")
            else:
                need((g[r] == "not_applicable") == (not applies(r, p)), f"{c['case_id']} {r}: applicability")
        for r in b:                                   # parents agree with their applicable sub-points
            kids = [k for k in CHILDREN.get(r, []) if k in b and b[k] != "not_applicable"]
            need(not (kids and b[r] == "not_applicable"), f"{c['case_id']} {r}: not_applicable parent of {kids}")
            if kids and b[r] != "not_applicable":
                s = {b[k] for k in kids}
                need(("shortfall" in s) == (b[r] == "shortfall") and (s == {"covered"}) == (b[r] == "covered"),
                     f"{c['case_id']} {r}: parent {b[r]} vs sub-points {s}")
        need(all(not (b.get(k) in ("covered", "shortfall", "partial") and b.get(v) == "silent") for k, v in MENTIONS
                 if v in c["leaves"]), f"{c['case_id']}: silent topic that another mention reveals")
        need(not [r for r in FACT_REVEALS if b.get(r) == "silent"], f"{c['case_id']}: silent topic that the facts reveal")
        # spot checks of the legal conditions
        for r, want in [("AIA-12-3", p["use_case"] == "1-a"), ("AIA-53-1", p["gpai"]),
                        ("AIA-49-1", p["basis"] == "annex_iii" and p["point"] != "2"),
                        ("AIA-26-7", p["workplace"]), ("AIA-6-4", p["art6_3"]),
                        ("AIA-AVIII-A-8", p["route"] == "notified_body" and p["point"] not in (None, "2"))]:
            if r in g:
                exempt = r in ("AIA-6-4", "AIA-53-1")         # 6(3) duties and GPAI duties survive a 6(3) claim
                need((g[r] != "not_applicable") == (want and (not p["art6_3"] or exempt)), f"{c['case_id']} {r}: spot check")


def main():
    ap = argparse.ArgumentParser(description="Generate Dataset B cases (gold labels by construction).")
    ap.add_argument("--systems", type=int, default=SYSTEMS, help="number of fictional systems (one case each)")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--api", choices=APIS, default="nebius", help="where the writer runs (key read from .env)")
    ap.add_argument("--model", default=MODEL, help="writer model id at that API")
    ap.add_argument("--out", type=Path, default=OUTPUT, help="output JSONL (use another file to compare models)")
    ap.add_argument("--workers", type=int, default=32, help="max requests in flight (a call takes ~1-3 min)")
    ap.add_argument("--rpm", type=int, default=RPM, help="requests per minute allowed (Nebius console: Rate Limits)")
    ap.add_argument("--tpm", type=int, default=TPM, help="tokens per minute allowed")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and the first prompt; no API calls")
    ap.add_argument("--real", type=Path, help="print a record skeleton for a real document, to label by hand")
    a = ap.parse_args()
    unknown = {c for r in IDS if REQ[r]["assessable"] for c in clauses(r)} - set(CLAUSE)
    if unknown:                                           # before plan(), which would hit them as a KeyError
        sys.exit(f"self-check failed: applies_when clauses with no rule: {unknown}")
    cases = plan(a.systems, a.seed)
    check(plan(SYSTEMS) if (a.systems, a.seed) != (SYSTEMS, SEED) else cases)
    if a.real:
        print(json.dumps({"case_id": f"real-{a.real.stem}", "system_id": f"real-{a.real.stem}", "kind": "real",
                          "source_url": "TODO", "ids": "TODO: 20-33 IDs", "gold": "TODO: {id: status}",
                          "description": a.real.read_text(encoding="utf-8")}, ensure_ascii=False, indent=1))
        return
    used = Counter(r for c in cases for r in c["ids"])
    labels = Counter(c["gold"][r] for c in cases for r in c["ids"])
    print(f"{len(cases)} cases; each requirement named {min(used.values())}-{max(used.values())} times; "
          f"kinds {dict(Counter(c['kind'] for c in cases))}; labels {dict(labels)}")
    if a.dry_run:
        if cases:
            print("\n--- prompt of", cases[0]["case_id"], "---\n" + prompt(cases[0]))
        return
    a.out.parent.mkdir(exist_ok=True)
    lines = a.out.read_text(encoding="utf-8").splitlines() if a.out.exists() else []
    try:
        json.loads(lines[-1]) if lines else None
    except ValueError:                                    # killed mid-write: drop the half line, that case is redone
        print(f"dropping a half-written last line in {a.out}")
        a.out.write_text("".join(l + "\n" for l in lines[:-1]), encoding="utf-8", newline="\n")
        lines = lines[:-1]
    done = {(r := json.loads(l))["case_id"]: r for l in lines}
    stale = [c["case_id"] for c in cases if c["case_id"] in done and
             (any(done[c["case_id"]].get(k) != c[k] for k in ("ids", "brief", "gold", "profile"))
              or done[c["case_id"]]["generator"].get("prompt_sha") != prompt_sha(c))]
    if stale:
        sys.exit(f"{len(stale)} records in {a.out} were planned or prompted differently (code, seed, topics or Dataset A "
                 f"changed), e.g. {stale[:3]}. Write to a new --out instead of mixing versions.")
    todo = [c for c in cases if c["case_id"] not in done]
    print(f"{len(done)} already written, {len(todo)} to generate with {a.model}")
    global API
    API, var = APIS[a.api]
    key, limiter, failed, ok = api_key(var), Limiter(a.rpm, a.tpm), [], 0
    bar = Progress(TextColumn("[bold]{task.description}"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(),
                   TextColumn("eta"), TimeRemainingColumn(), TextColumn("[green]ok {task.fields[ok]} [red]failed {task.fields[bad]}"))
    pool = ThreadPoolExecutor(a.workers)
    try:
        with bar, a.out.open("a", encoding="utf-8", newline="\n") as f:
            task = bar.add_task("writing cases", total=len(todo), ok=0, bad=0)
            for fut in as_completed([pool.submit(write_case, c, key, limiter, a.model) for c in todo]):
                rec, err = fut.result()                   # only this (main) thread writes the file
                if rec:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                else:
                    failed.append(err)
                    bar.console.print("FAILED", err, style="red", markup=False, highlight=False)
                ok += bool(rec)
                bar.update(task, advance=1, ok=ok, bad=len(failed))
    finally:                                              # on error or Ctrl+C: drop queued (unpaid) calls, don't run them
        pool.shutdown(wait=False, cancel_futures=True)
    print(f"done: {len(todo) - len(failed)} written to {a.out}, {len(failed)} failed (re-run to retry)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
dataset_builder.py - scrapes the EU AI Act Explorer and builds Dataset_A.json (the rulebook) reproducibly.

WHY THIS EXISTS
    The Halo competition is open source and every step must be reproducible. A rulebook that
    was typed or paraphrased by hand cannot be reproduced. This single script scrapes the
    source, works out every label from the scraped wording (section LABELLING) and writes
    ONE file, Dataset_A.json, in the same shape as the original rulebook.json:
    meta, dates, requirements, classification, reference_lists.

HOW IT WORKS
    1. SCRAPE   downloads https://artificialintelligenceact.eu/ai-act-explorer/ (the law as
                amended by the Digital Omnibus on AI) into source/explorer_snapshot.html.gz and
                records its SHA-256. This happens automatically if no snapshot exists.
    2. EXTRACT  parses the page with the standard-library HTML parser and pulls every
                provision of the in-scope articles and Annexes I-XIV, text verbatim.
    3. LABEL    general wording rules give each provision its bucket (requirement /
                classification / reference list), kind, assessable, applies_when and role.
                No rule names a provision id; the few wording exceptions are in OVERRIDES,
                each with its legal reason, and are copied into meta.overrides.
    4. WRITE    deterministic JSON, so the same snapshot always gives the same bytes.

USAGE
    python dataset_builder.py                 scrape if needed, then build Dataset_A.json
    python dataset_builder.py --fetch         scrape a fresh snapshot, then build
    python dataset_builder.py --check         rebuild and fail if Dataset_A.json differs
    python dataset_builder.py --list-ids      print every in-scope provision id (to write rules)

    Python 3.9+, standard library only. The network is only used when scraping.
"""
import argparse
import datetime
import gzip
import hashlib
import json
import re
import sys
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE_URL = "https://artificialintelligenceact.eu/ai-act-explorer/"
SNAPSHOT = HERE / "source" / "explorer_snapshot.html.gz"
SNAPSHOT_META = HERE / "source" / "explorer_snapshot.meta.json"
OUTPUT = HERE / "Dataset_A.json"

ROMAN = {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI", 7: "VII", 8: "VIII", 9: "IX",
         10: "X", 11: "XI", 12: "XII", 13: "XIII", 14: "XIV"}
BUCKETS = ("requirements", "classification", "reference_lists", "skip")

# ----------------------------------------------------------------------------- configuration
# What to scrape. This is the only list a person chooses; every label is worked out from the text.
DATASET_VERSION = "2.0.0"
SCOPE = {
    "articles": ["4a", "6", "9", "10", "11", "12", "13", "14", "15", "17", "26", "27", "43", "47", "49", "53", "60", "72"],
    "annexes": list(range(1, 15)),
}
SCOPE_DESCRIPTION = ("Articles 4a, 6, 9-15, 17, 26, 27, 43, 47, 49, 53, 60, 72 and Annexes I-XIV "
                     "(requirement entries, classification list and reference lists)")

FIELD_DOCS = {
    "id": "stable requirement ID used in model output, built from the source position (AIA-13-3-b = Article 13(3)(b); AIA-AIV-2-a = Annex IV point 2(a))",
    "article": "source article or annex (annexes with sections carry the section, e.g. 'Annex VIII Section A')",
    "ref": "paragraph / point reference",
    "requirement": "the legal text of the provision, verbatim from the AI Act Explorer (current wording as amended by the Digital Omnibus on AI); extra paragraphs of one item are joined with a blank line",
    "kind": "obligation | documentation_item | scope_note | authority_task | declaration_item | procedure_step | registration_item | notified_body_task (classification list: high_risk_use_case | high_risk_area | classification_rule | systemic_risk_criterion)",
    "assessable": "true if a gap can be judged from a system's own documentation; false for authority and notified-body tasks, scope notes and optional items",
    "applies_when": "the conditions found in the provision's wording (and inherited from its lead-in, article or referring article), joined with '; ', or 'always'",
    "parent": "(optional) id of the entry this sub-point belongs to; an entry that no other entry names as its parent is a leaf",
    "classification": "top-level list 'classification': Annex III use cases, Article 6 classification rules and Annex XIII criteria, used to decide which entries apply; each has 'area' (grouping), 'article' and 'kind'; 'exclusion_or_condition' carries the area's 'in so far as' wording or the entry-into-force note shown on the page",
    "reference_lists": "top-level list 'reference_lists': Annex I, II, X and XIV lookup data, not assessable requirements",
    "role": "who the entry applies to: provider | deployer | gpai_provider | notified_body | authority",
    "omnibus": "(optional) 'new' or 'amended' where the Digital Omnibus on AI added or changed the text (deleted provisions are listed in meta.omnibus_changes)",
    "curation": "every field is scraped or derived from the scraped text by the labelling rules in dataset_builder.py (section LABELLING); the only hand-set values are the OVERRIDES listed in meta.overrides, each with its legal reason",
}

OPEN_CHECKS = [
    "STILL OPEN (verification): the text is scraped from the AI Act Explorer, not the Official Journal. Check against the EUR-Lex consolidated text before any final run.",
    "STILL OPEN: Article 49(4)(b) refers to Annex VIII Section B points 8 and 9, but Section B point 9 is deleted by the Omnibus. Confirm in EUR-Lex whether Article 49(4) was also amended.",
    "STILL OPEN: cross-referenced articles not captured: Article 5 (prohibitions), 31 (notified body requirements), 40/41 (standards, common specifications), 46, 50 (transparency), 56 (codes of practice), 61 (informed consent), 71 (EU database), 73 (serious incidents), 74-79 (market surveillance), 78 (confidentiality). Add them to SCOPE to include them.",
    "REVIEW: labels are derived by wording rules; review the rules and meta.overrides as a team before the final run.",
]


class Node:
    __slots__ = ("tag", "attrs", "children", "parent")

    def __init__(self, tag, attrs, parent):
        self.tag, self.attrs, self.children, self.parent = tag, dict(attrs), [], parent

    @property
    def classes(self):
        return (self.attrs.get("class") or "").split()


class _Parser(HTMLParser):
    VOID = {"br", "img", "input", "hr", "meta", "link", "i"}  # <i> is an empty icon tag here

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node("root", [], None)
        self.cur = self.root

    def handle_starttag(self, tag, attrs):
        node = Node(tag, attrs, self.cur)
        self.cur.children.append(node)
        if tag not in self.VOID:
            self.cur = node

    def handle_endtag(self, tag):
        c = self.cur
        while c is not None and c.tag != tag:
            c = c.parent
        if c is not None and c.parent is not None:
            self.cur = c.parent

    def handle_data(self, data):
        self.cur.children.append(data)


def parse_html(fragment):
    p = _Parser()
    p.feed(fragment)
    return p.root


def walk(node):
    yield node
    for c in node.children:
        if isinstance(c, Node):
            yield from walk(c)


def plain(node):
    """Visible text of a node. Glossary tooltips and buttons are dropped, the defined term is kept."""
    out = []

    def rec(x):
        if isinstance(x, str):
            out.append(x)
            return
        if x.tag in ("button", "script", "style"):
            return
        if x.tag == "span" and "term-tip" in x.classes:
            return
        if x.tag == "div" and ("para-actions" in x.classes or "related-refs" in x.classes):
            return
        for c in x.children:
            rec(c)

    rec(node)
    return re.sub(r"\s+", " ", "".join(out)).strip()


# ----------------------------------------------------------------------------- snapshot
def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def fetch_snapshot():
    req = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "Mozilla/5.0 (Dataset_A builder)"})
    with urllib.request.urlopen(req, timeout=120) as r:
        raw = r.read()
    # check the download before it replaces the saved copy (an error or cookie page can still come back as 200)
    missing = [s for s in scope_section_ids(SCOPE) if s not in split_sections(raw.decode("utf-8"))]
    if missing:
        sys.exit(f"Downloaded page lacks sections {missing}; kept the old snapshot.")
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    with open(SNAPSHOT, "wb") as f:  # mtime=0 keeps the gzip file itself deterministic
        with gzip.GzipFile(fileobj=f, mode="wb", mtime=0, compresslevel=9) as gz:
            gz.write(raw)
    meta = {"url": SOURCE_URL,
            "retrieved_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "sha256_of_html": sha256_bytes(raw), "bytes": len(raw)}
    SNAPSHOT_META.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"snapshot saved: {len(raw):,} bytes, sha256 {meta['sha256_of_html'][:16]}...")


def load_snapshot():
    if not SNAPSHOT.exists() or not SNAPSHOT_META.exists():
        sys.exit("No snapshot found. Run: python dataset_builder.py --fetch")
    raw = gzip.decompress(SNAPSHOT.read_bytes())
    meta = json.loads(SNAPSHOT_META.read_text(encoding="utf-8"))
    if sha256_bytes(raw) != meta["sha256_of_html"]:
        sys.exit("Snapshot SHA-256 does not match source/explorer_snapshot.meta.json - file was altered.")
    return raw.decode("utf-8"), meta


# ----------------------------------------------------------------------------- extraction
def need(x, msg):
    """Stop with a clear message when the page or the output has an unexpected shape (asserts vanish under -O)."""
    if x is None or x is False:
        sys.exit(msg)
    return x


def split_sections(html):
    """Return {section_id: html_fragment} for every <section id="article-*|annex-*">."""
    starts = [(m.start(), m.group(1)) for m in re.finditer(r'<section id="((?:article|annex)-[0-9a-z]+)">', html)]
    out = {}
    for pos, sid in starts:
        end = html.find("</section>", pos)
        frag = html[pos:end + len("</section>")]
        need(frag.count("<section") == 1, f"nested or unclosed <section> in {sid}; parser assumption broken")
        out[sid] = frag
    return out


def pid_to_ids(sid, pid, section_code, is_heading, heading_tok=None):
    """Map the page's paragraph id to a stable dataset id and a human-readable ref."""
    kind, num = sid.split("-", 1)
    prefix = f"p-{kind}-{num}-"
    need(pid.startswith(prefix), f"paragraph id {pid} does not belong to {sid}")
    path = pid[len(prefix):].split(".")
    if path[0] == "0" and heading_tok and len(path) > 1:   # Annex X lists every item under "0."; use the heading's number
        path[0] = heading_tok
    if kind == "article":
        base = f"AIA-{num}"
    else:
        base = f"AIA-A{ROMAN[int(num)]}"
    parts = list(path)
    if section_code and not is_heading:
        parts = [section_code] + parts
    ds_id = "-".join([base] + parts)
    ref = path[0] + "".join((f".{t}" if t.isdigit() else f"({t})") for t in path[1:])
    if section_code and not is_heading:
        ref = f"Section {section_code}, {ref}"
    return ds_id, ref


def extract_section(sid, frag):
    """Parse one article/annex fragment into an ordered list of provisions."""
    root = parse_html(frag)
    sec = need(next((n for n in walk(root) if n.tag == "section"), None), f"{sid}: no <section>")
    kind, num = sid.split("-", 1)
    label = need(next((plain(n) for n in walk(sec) if n.tag == "span" and "heading-label" in n.classes), None),
                 f"{sid}: no heading-label span")
    title = need(next((plain(n) for n in walk(sec) if n.tag == "span" and "heading-title" in n.classes), None),
                 f"{sid}: no heading-title span").lstrip(": ").strip()
    meta_node = next((n for n in walk(sec) if n.tag == "div" and "item-meta" in n.classes), None)
    item_meta = plain(meta_node) if meta_node else None

    provs, section_code, context_id, heading_tok = [], None, None, None
    for n in walk(sec):
        if n.tag != "div":
            continue
        if "para-cif" in n.classes and provs:
            provs[-1]["comes_into_force"] = plain(n)
            continue
        if "para" not in n.classes:
            continue
        cls = n.classes
        pid = n.attrs["id"]
        lab_node = next((c for c in n.children if isinstance(c, Node) and "para-label" in c.classes), None)
        label_txt = plain(lab_node) if lab_node else ""
        texts = [c for c in n.children if isinstance(c, Node) and c.tag == "span" and "para-text" in c.classes]
        new_t = next((t for t in texts if "om-old" not in t.classes), None)
        old_t = next((t for t in texts if "om-old" in t.classes), None)
        op = n.attrs.get("data-om-op")
        status = {"delete": "deleted", "insert": "new", "insert_item": "new", "replace": "amended"}.get(op)
        if status == "deleted":
            text = plain(old_t)
        else:
            text = plain(new_t) if new_t is not None else ""
        depth = need(next((int(c.split("-")[1]) for c in cls if re.fullmatch(r"depth-\d+", c)), None),
                     f"{sid}: paragraph {pid} has no depth-N class")
        is_cont = "continuation" in cls
        is_heading = ("no-label" in cls) and (not is_cont) and depth == 0
        is_body = "nested-body" in cls

        if is_cont and provs:                       # extra paragraph of the previous item: merge verbatim
            prev = provs[-1]
            prev["text"] += "\n\n" + text
            if status and prev["omnibus"] in (None, "deleted"):
                prev["omnibus"] = status if prev["omnibus"] is None else prev["omnibus"]
            elif status and prev["omnibus"] != status:
                prev["omnibus"] = "amended"
            continue
        if is_body and context_id is not None:
            head = need(next((h for h in provs if h["id"] == context_id), None), f"{sid}: heading {context_id} lost")
            head["body"].append(text)          # also kept as a provision below so rules can select it (e.g. Annex X)
        if is_heading:
            m = re.match(r"Section ([A-Z]|\d+)\b", text)
            if m:
                section_code = m.group(1) if m.group(1).isalpha() else "S" + m.group(1)
            ds_id, ref = pid_to_ids(sid, pid, section_code, True)
            context_id = ds_id
            first = pid[len(f"p-{kind}-{num}-"):].split(".")[0]
            heading_tok = first if first.isdigit() and first != "0" else None
            provs.append({"id": ds_id, "pid": pid, "sid": sid, "is_heading": True, "text": text, "body": [],
                          "omnibus": status, "ref": ref, "depth": depth})
            continue
        ds_id, ref = pid_to_ids(sid, pid, section_code, is_body, heading_tok)
        provs.append({"id": ds_id, "pid": pid, "sid": sid, "is_heading": False, "is_body": is_body, "depth": depth, "label": label_txt,
                      "ref": ref, "text": text, "omnibus": status,
                      "context": context_id, "section": section_code, "comes_into_force": None})
    # the page reuses some paragraph ids (e.g. two (a)-(d) lists under Article 43(1)); keep ids unique and deterministic
    seen = {}
    for p in provs:
        n = seen.get(p["id"], 0) + 1
        seen[p["id"]] = n
        if n > 1:
            p["id"] = f"{p['id']}_{n}"
    # parents by depth stack (headings are not parents)
    stack = []
    for p in provs:
        if p["is_heading"]:
            stack = []
            continue
        while stack and stack[-1]["depth"] >= p["depth"]:
            stack.pop()
        p["parent"] = stack[-1]["id"] if stack else None
        stack.append(p)
    return {"sid": sid, "article": label, "title": title, "item_meta": item_meta, "provisions": provs}


def scope_section_ids(scope):
    ids = [f"article-{a}" for a in scope["articles"]] + [f"annex-{n}" for n in scope["annexes"]]
    return ids


# ----------------------------------------------------------------------------- LABELLING
# Each provision gets bucket, kind, assessable, applies_when and role from its own wording,
# its lead-in (parent), its article/annex title and the article that refers to it. The rules
# below are general: none of them names a provision id. OVERRIDES (at the end) fixes the few
# provisions the wording rules get wrong, and every override states its legal reason.

# Who a clause speaks to. The first one named in the clause's subject wins.
ACTORS = [
    ("authority", r"\b(?:Commission|AI Office|Board|Member States?|market surveillance authorit(?:y|ies)|"
                  r"national competent authorit(?:y|ies))\b"),
    ("notified_body", r"\bnotified bod(?:y|ies)\b"),
    ("gpai_provider", r"\bproviders? of general-purpose AI models?\b"),
    ("deployer", r"\bdeployers?\b"),
    ("provider", r"\bproviders?\b"),
]
MODAL = re.compile(r"\b(?:shall|may|must|is empowered|are empowered)\b")
PASSIVE = re.compile(r"\s+(?:not\s+|also\s+|only\s+)*be\s+[a-z]+(?:ed|en|wn|ne)\b")

# Wording that marks a provision as a note on scope or a permission rather than a duty.
SCOPE_NOTE = [
    r"\bshall concern only\b", r"\bshall apply only to\b", r"\bshall not apply to\b",
    r"\b(?:are|is|shall be) without prejudice to\b", r"\bdoes not create any obligation\b",
    r"\bshall be proportionate to the size\b", r"\bshall be liable\b", r"\bdeemed to be fulfilled\b",
    r"^The [\w\s-]+ is the conformity assessment procedure\b", r"\bshall have a choice\b",
]

# Annex kind from words in the annex title (checked in this order).
ANNEX_KIND = [
    (r"\bRegistration\b", "registration_item"),
    (r"\bDeclaration of Conformity\b", "declaration_item"),
    (r"\bConformity\b", "procedure_step"),
    (r"\bTechnical Documentation\b|\bTransparency Information\b", "documentation_item"),
]
# An annex whose title points to a classification article (6: high-risk, 51: systemic risk) is a classification list.
CLASSIFICATION_ARTICLES = {"6", "51"}
CLASSIFYING = re.compile(r"\bshall (?:not )?(?:be considered|qualify)\b|\bshall always be considered\b")

ANNEX_III_POINTS = re.compile(
    r"(points? \d+(?:\s*\([a-z]\))?(?:(?:,\s*|\s+and\s+|\s+to\s+)\d*(?:\s*\([a-z]\))?)*),?\s+of Annex III\b")


def first_actor(text):
    hits = []
    for role, rx in ACTORS:
        m = re.search(rx, text, re.I)
        if m:
            hits.append((m.start(), ACTORS.index((role, rx)), role))
    return min(hits)[2] if hits else None


def addressed_role(text):
    """Role of whoever the provision's first sentence addresses, or None if the wording does not say."""
    s = text.split("\n\n")[0]
    m = MODAL.search(s)
    if not m:
        return None                      # a list item or a plain statement: inherit
    subj, rest = s[:m.start()], s[m.end():]
    if re.search(r"\bdelegated acts?\b", s) and re.search(r"\b(?:Commission|empowered)\b", s):
        return "authority"
    if PASSIVE.match(rest):
        agent = re.match(PASSIVE.pattern + r"\s+by\s+(?:the\s+)?(.{0,60})", rest)
        if agent and first_actor(agent.group(1)):
            return first_actor(agent.group(1))
    return first_actor(subj)


def title_role(*texts):
    for t in texts:
        if t and re.search(r"\bGeneral-Purpose AI Models?\b", t, re.I) and re.search(r"\bProviders?\b", t, re.I):
            return "gpai_provider"
        if t and re.search(r"\b(?:obligations of|by) deployers\b", t, re.I):
            return "deployer"
    return None


def is_permission(text):
    """The main paragraph's verb is 'may' and that paragraph imposes no duty (later paragraphs often set the
    conditions of the permission, which does not turn it into a duty)."""
    s = text.split("\n\n")[0]
    m = MODAL.search(s)
    return bool(m and m.group(0) == "may" and not re.search(r"\b(?:shall|must)\b", s)
                and "only where" not in s)


def is_scope_note(text):
    """Judged on the main paragraph; later paragraphs often add carve-outs to a real duty."""
    s = text.split("\n\n")[0]
    return any(re.search(rx, s) for rx in SCOPE_NOTE) or is_permission(text)


def clean_points(p):
    return re.sub(r"\s+\(", "(", re.sub(r"\s+", " ", p)).strip(" ,")


def conditions_in(text):
    """Conditions stated in the wording itself, as short phrases taken from the text."""
    t = text.split("\n\n")[0]
    out = []
    # Annex III points, with "with the exception of ..." turned into "except"
    found_iii = False
    for m in ANNEX_III_POINTS.finditer(t):
        found_iii = True
        before = t[max(0, m.start() - 110):m.start()]
        pts = clean_points(m.group(1))
        if re.search(r"with the exception of(?:(?!Annex).)*$", before):
            out.append(f"except Annex III {pts}")
        else:
            out.append(f"system listed in Annex III {pts}")
    if not found_iii and re.search(r"\b(?:listed|referred to) in Annex III\b", t):
        out.append("system listed in Annex III")
    elif re.search(r"\b(?:listed|referred to) in Annex III\b", t) and all(o.startswith("except") for o in out):
        out.insert(0, "system listed in Annex III")
    if re.search(r"\bSection A of Annex I\b", t):
        out.append("system covered by the Union harmonisation legislation in Annex I Section A")
    if re.search(r"\bnot using techniques involving the training of AI models\b", t):
        out.append("system does not use techniques involving the training of AI models")
    elif re.search(r"\bmake use of techniques involving the training of AI models\b", t):
        out.append("system uses techniques involving the training of AI models")
    if re.search(r"\b(?:concluded|considers) that (?:it|an AI system[^,.;]*?) is not high-risk\b", t):
        out.append("provider has concluded under Article 6(3) that the system is not high-risk")
    if re.search(r"\bin the event of a substantial modification\b", t):
        out.append("after a substantial modification")
    if re.search(r"\bfree and open-source licence\b", t):
        out.append("model released under a free and open-source licence with public parameters")
    if re.search(r"\bwith systemic risk\b", t):
        out.append("general-purpose AI model with systemic risk")
    # who-clauses on the addressee: "deployers that are public authorities ... shall"
    m = re.search(r"\b(deployers?|providers?)(?: of [^,;]*?)? (?:who|that) (are|is|make|use) (.+?),? shall\b", t)
    if m:
        out.append(f"{m.group(1).rstrip('s')} {'is' if m.group(2) in ('are', 'is') else m.group(2) + 's'} {m.group(3)}"[:220])
    m = re.search(r"\b(deployers?|providers?) of (?:a |the )?high-risk AI systems? for ([^,;]+?) shall\b", t)
    if m:
        out.append(f"{m.group(1).rstrip('s')} uses a high-risk AI system for {m.group(2)}")
    # a leading qualifier: "Where ...,", "If ...,", "To the extent ...,", "For providers ...,"
    lead = re.sub(r"^Without prejudice to [^,]+,\s*", "", t)
    m = re.match(r"(Where|where|If|if|When|when|To the extent|to the extent|For)\s+(.+?),\s", lead)
    if m:
        word, clause = m.group(1).lower(), m.group(2)
        skip = (("Annex III" in clause or "Annex I" in clause)
                or (word == "when" and re.match(r"\w+ing\b", clause))
                or (word == "for" and not re.match(r"(?:providers|deployers)\b", clause)))
        if not skip:
            out.append("where applicable" if clause.lower() == "applicable" else f"{word} {clause}"[:220])
    if re.search(r"[,;]?\s*\b(?:where applicable|if any|if applicable|where relevant)\s*[;.]?\s*$", t):
        out.append("where applicable")
    if "(optional)" in t:
        out.append("optional")
    seen, uniq = set(), []
    for o in out:
        if o.lower() not in seen:
            seen.add(o.lower())
            uniq.append(o)
    return uniq


def article_refs(text):
    """Provision ids named as 'Article 49(1)' / 'Article 53(1), point (a)' / 'Article 47' in a title or heading."""
    refs = []
    for m in re.finditer(r"Article (\d+[a-z]?)(?:\((\d+[a-z]?)\))?(?:,? [Pp]oint \(([a-z])\))?", text or ""):
        refs.append((m.group(1), "-".join(x for x in (f"AIA-{m.group(1)}", m.group(2), m.group(3)) if x),
                     m.group(0)))
    return refs


def label_all(extracted):
    """Set p['_meta'] = {bucket, kind, assessable, applies_when, role, list_id, note} on every live provision."""
    by_id = {}
    art_scope = {}            # article number -> (role, [conditions]) for the whole article
    for e in extracted:
        kind_, num = e["sid"].split("-", 1)
        provs = [p for p in e["provisions"] if not p["is_heading"] and p["omnibus"] != "deleted"]
        heads = {p["id"]: p for p in e["provisions"] if p["is_heading"]}
        title = e["title"]

        # ---- what kind of section is this?
        if kind_ == "annex":
            cites = {a for a, _, _ in article_refs(title)}
            if cites & CLASSIFICATION_ARTICLES:
                section_bucket = "classification"
            elif any(re.search(rx, title) for rx, _ in ANNEX_KIND):
                section_bucket = "requirements"
            else:
                section_bucket = "reference_lists"
        else:
            section_bucket = "requirements"
        sec_role = title_role(title) or "provider"
        sec_conds = []
        if kind_ == "article":
            if sec_role == "deployer":
                sec_conds = ["deployer of a high-risk AI system"]
            elif sec_role == "gpai_provider":
                sec_conds = ["provider of a general-purpose AI model"]
            first = provs[0]["text"] if provs else ""
            if is_scope_note(first) and MODAL.search(first.split("\n\n")[0]).group(0) == "may":
                sec_conds = sec_conds + [f"only if the provider chooses this route: {title}"]
            art_scope[num] = (sec_role, sec_conds)

        for p in provs:
            parent = by_id.get(p.get("parent"))
            head = heads.get(p.get("context"))
            m = {}
            # ---- bucket
            if section_bucket == "requirements" and kind_ == "annex" and p.get("is_body") and \
                    (p["text"].endswith(":") or not re.search(r"[.;:]$", p["text"])):
                m["bucket"] = "skip"         # a subtitle or a lead-in line, like an annex heading
            elif parent is not None and parent["_meta"]["bucket"] != "skip":
                m["bucket"] = parent["_meta"]["bucket"]
            elif kind_ == "article" and CLASSIFYING.search(p["text"]):
                m["bucket"] = "classification"
            else:
                m["bucket"] = section_bucket
            p["_meta"] = m
            by_id[p["id"]] = p
            if m["bucket"] == "skip":
                continue
            if m["bucket"] == "reference_lists":
                m["list_id"] = f"AIA-A{ROMAN[int(num)]}"
                m["note"] = f"Reference data: {e['article']}, {title}. Lookup only, not assessable."
                continue
            if m["bucket"] == "classification":
                if kind_ == "article":
                    m["kind"] = "classification_rule"
                elif "51" in {a for a, _, _ in article_refs(title)}:
                    m["kind"] = "systemic_risk_criterion"
                else:
                    has_kids = any(q.get("parent") == p["id"] for q in provs)
                    m["kind"] = "high_risk_area" if has_kids else "high_risk_use_case"
                continue

            # ---- requirement: role
            fix = OVERRIDES.get(p["id"], {})
            ruled = {}                                   # what the rules said, to prove each override changes something
            if parent is not None:                       # sub-points take their lead-in's addressee
                role = parent["_meta"]["role"]
            else:
                role = (addressed_role(p["text"])
                        or title_role(head["text"] if head else None, *(head["body"] if head else []))
                        or sec_role)
            ruled["role"] = role
            role = fix.get("role", role)
            m["role"] = role

            # ---- kind
            if role == "authority":
                k = "authority_task"
            elif role == "notified_body":
                k = "notified_body_task"
            elif parent is not None:                     # a sub-point is the same kind of thing as its lead-in,
                if parent["_meta"]["kind"] == "obligation" and \
                        re.search(r"\b(?:shall contain|consisting of)\b", parent["text"]):
                    k = "documentation_item"             # except the items of a "shall contain / consisting of" list
                else:
                    k = parent["_meta"]["kind"]
            elif is_scope_note(p["text"]):
                k = "scope_note"
            elif kind_ == "annex":
                k = need(next((kd for rx, kd in ANNEX_KIND if re.search(rx, title)), None),
                         f"{p['id']}: annex title {title!r} matches no ANNEX_KIND")
            elif re.match(r"(?:The )?(?:instructions for use|technical documentation)\b[^.]*\bshall contain\b", p["text"]) \
                    or re.search(r"\bshall be declared in the (?:accompanying )?instructions\b", p["text"]):
                k = "documentation_item"
            else:
                k = "obligation"
            ruled["kind"] = k
            k = fix.get("kind", k)
            m["kind"] = k
            a = k not in ("scope_note", "authority_task", "notified_body_task") and \
                "(optional)" not in p["text"]
            ruled["assessable"] = a
            m["assessable"] = fix.get("assessable", a)

            # ---- applies_when
            conds = []
            if parent is not None:
                conds += parent["_meta"]["_conds"]
            elif kind_ == "article":
                conds += art_scope[num][1]
                pm = re.search(r"\b(?:obligations?|assessment) (?:laid down|referred to|set out) in paragraph (\d+)\b", p["text"])
                if pm and f"AIA-{num}-{pm.group(1)}" in by_id:
                    conds += by_id[f"AIA-{num}-{pm.group(1)}"]["_meta"].get("_conds", [])
            else:
                conds += annex_conditions(e, head, by_id, art_scope, extracted)
            if role not in ("authority", "notified_body"):
                conds += conditions_in(p["text"])
                if parent is None and is_permission(p["text"]):
                    conds.append("optional")
            seen, uniq = set(), []
            for c in conds:
                if c.lower() not in seen:
                    seen.add(c.lower())
                    uniq.append(c)
            m["_conds"] = uniq
            if role == "authority":
                m["applies_when"] = "not a provider or deployer obligation (authority task)"
            elif role == "notified_body":
                m["applies_when"] = "not a provider obligation (notified body task)"
            else:
                m["applies_when"] = "; ".join(uniq) if uniq else "always"
            ruled["applies_when"] = m["applies_when"]
            if "applies_when" in fix:
                m["applies_when"] = fix["applies_when"]
                m["_conds"] = [] if fix["applies_when"] == "always" else [fix["applies_when"]]
            if fix:
                check_override(p["id"], fix, ruled)
    stale = set(OVERRIDES) - set(by_id)
    if stale:
        sys.exit(f"overrides for unknown ids {sorted(stale)}: remove them or fix the ids")


def annex_conditions(e, head, by_id, art_scope, extracted):
    """An annex applies when the article that requires it applies."""
    num = e["sid"].split("-", 1)[1]
    roman = ROMAN[int(num)]
    conds = conditions_in(e["title"])
    texts = [head["text"]] if head else []          # the heading names the article; body lines cite others
    # subtitles such as "Additional information to be provided by providers of ... with systemic risk"
    for b in (head["body"] if head else []):
        if re.match(r"Additional information to be provided by\b", b):
            conds += conditions_in(b)
    refs = [r for t in texts for r in article_refs(t)] or article_refs(e["title"])
    if refs:
        for art, pid, label in refs:
            if pid in by_id and "_conds" in by_id[pid]["_meta"]:
                conds += by_id[pid]["_meta"]["_conds"]
            elif art in art_scope:
                conds += art_scope[art][1]
        return conds
    # no reference in the annex itself: find the provider provisions that name this annex
    routes = []
    for p in by_id.values():
        mm = p.get("_meta", {})
        if mm.get("bucket") == "requirements" and mm.get("role") not in ("authority", "notified_body") \
                and p["sid"].startswith("article-") and re.search(rf"\bAnnex {roman}\b(?![IVX])", p["text"]):
            c = "; ".join(mm["_conds"]) or "always"
            if c not in routes:
                routes.append(c)
    if routes:
        conds.append(f"Annex {roman} route under the articles that refer to it: " + " OR ".join(routes))
    return conds


# Fixes for provisions the wording rules label wrongly. Every entry gives its reason.
# An override is applied at the stage it names (role, then kind, then assessable, then applies_when), so the
# later stages and the sub-points are worked out from the corrected value. Each field must change what the
# rules would give, otherwise the build stops and asks for it to be removed.
OVERRIDES = {
    "AIA-6-8": {
        "role": "authority",
        "reason": "Limits the amendments the Commission adopts by delegated act under paragraphs 6 and 7; it binds the "
                  "Commission, but the sentence names no actor, so the wording rules cannot see it."},
    "AIA-53-7": {
        "role": "authority", "kind": "scope_note",
        "reason": "Says how information obtained under Article 53 is treated (confidentiality under Article 78); it "
                  "governs the authorities that receive it, not the general-purpose AI model provider."},
    "AIA-AVII-4-5": {
        "role": "provider",
        "reason": "'The notified body shall be granted access' is passive: the duty to grant access to training data "
                  "and models falls on the provider, so the notified body is the beneficiary, not the addressee."},
    "AIA-AVII-4-7": {
        "role": "provider",
        "reason": "The point's duty is the provider's: inform the notified body of intended changes. Only the "
                  "assessment of the change is done by the notified body."},
    "AIA-AVII-5-1": {
        "role": "notified_body",
        "reason": "States the purpose of the notified body's surveillance; it has no modal verb, so the wording rules "
                  "fall back to the provider, but it sets no provider duty."},
}


def check_override(pid, fix, ruled):
    if not fix.get("reason"):
        sys.exit(f"override for {pid} has no reason")
    same = [f for f in fix if f != "reason" and ruled.get(f) == fix[f]]
    if same:
        sys.exit(f"override for {pid}: the rules already give {same}; remove those fields")


# ----------------------------------------------------------------------------- build
def build():
    html, snap_meta = load_snapshot()
    sections = split_sections(html)
    wanted = scope_section_ids(SCOPE)
    missing = [s for s in wanted if s not in sections]
    if missing:
        sys.exit(f"sections missing from snapshot: {missing}")
    extracted = [extract_section(s, sections[s]) for s in wanted]

    all_provs = [p for e in extracted for p in e["provisions"] if not p["is_heading"]]
    ids = [p["id"] for p in all_provs] + [p["id"] for e in extracted for p in e["provisions"] if p["is_heading"]]
    dups = {i for i in ids if ids.count(i) > 1}
    if dups:
        sys.exit(f"duplicate dataset ids: {sorted(dups)}")

    live = [p for p in all_provs if p["omnibus"] != "deleted"]
    label_all(extracted)
    for p in live:
        m = p["_meta"]
        if m.get("bucket") not in BUCKETS:
            sys.exit(f"no bucket resolved for {p['id']} ({p['text'][:60]!r}); add an annotation rule")

    by_sid = {e["sid"]: e for e in extracted}
    contexts = {}
    for e in extracted:
        for p in e["provisions"]:
            if p["is_heading"]:
                contexts[p["id"]] = {"heading": p["text"], "body": p["body"]}

    def base_entry(p):
        e = by_sid[p["sid"]]
        d = {"id": p["id"], "article": e["article"], "ref": p["ref"]}
        return d

    def common_tail(d, p):
        if p.get("parent"):
            d["parent"] = p["parent"]
        if p.get("section"):
            d["section"] = p["section"]
        if p.get("context"):
            d["context"] = p["context"]
        if p["omnibus"]:
            d["omnibus"] = p["omnibus"]
        if p.get("comes_into_force"):
            d["comes_into_force"] = p["comes_into_force"]
        return d

    requirements, classification, ref_groups = [], [], {}
    for p in live:
        m = p["_meta"]
        b = m["bucket"]
        if b == "skip":
            continue
        d = base_entry(p)
        if b == "requirements":
            for f in ("kind", "assessable", "applies_when", "role"):
                if f not in m:
                    sys.exit(f"{p['id']}: field '{f}' unresolved for a requirement")
            d.update({"requirement": p["text"], "kind": m["kind"], "assessable": m["assessable"],
                      "applies_when": m["applies_when"], "role": m["role"]})
            requirements.append(common_tail(d, p))
        elif b == "classification":
            if "kind" not in m:
                sys.exit(f"{p['id']}: 'kind' unresolved for a classification entry")
            d.update({"description": p["text"], "kind": m["kind"]})
            if m.get("note"):
                d["note"] = m["note"]
            classification.append(common_tail(d, p))
        else:  # reference_lists
            lid = m.get("list_id")
            if not lid:
                sys.exit(f"{p['id']}: 'list_id' unresolved for a reference list entry")
            e = by_sid[p["sid"]]
            g = ref_groups.setdefault(lid, {"id": lid, "annex": e["article"], "title": e["title"],
                                            "use": m.get("note", ""), "items": []})
            d.update({"text": p["text"]})
            g["items"].append(common_tail(d, p))

    # audit trail of everything the Digital Omnibus touched, including deleted provisions
    omnibus_log = []
    for p in all_provs:
        if p["omnibus"]:
            omnibus_log.append({"article": by_sid[p["sid"]]["article"], "ref": p["ref"], "status": p["omnibus"],
                                "deleted_text": p["text"]})

    # dates come straight from the page, not from memory
    art6 = by_sid.get("article-6")
    dates = {}
    if art6 and art6["item_meta"]:
        txt = art6["item_meta"]
        mm = re.search(r"(\d{1,2} \w+ \d{4}) \(high-risk under Annex III\) / (\d{1,2} \w+ \d{4}) \(high-risk under Annex I\)", txt)
        if not mm:
            sys.exit("Article 6 entry-into-force text changed shape; update the date parser.")
        fmt = lambda s: datetime.datetime.strptime(s, "%d %B %Y").strftime("%Y-%m-%d")
        dates = {"annex_iii_high_risk_obligations": {"date": fmt(mm.group(1)), "source_text": txt},
                 "annex_i_high_risk_obligations": {"date": fmt(mm.group(2)), "source_text": txt}}
    om_since = need(re.search(r"has applied\s+since\s+(\d{1,2} \w+ \d{4})", html),
                    "Digital Omnibus start date ('has applied since ...') not found on the page").group(1)

    MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
    iso = lambda s: datetime.datetime.strptime(s, "%d %B %Y").strftime("%Y-%m-%d")
    clean_ref = lambda r: re.sub(r"^Section [A-Z0-9]+, ", "", r)

    def art_label(article, section):
        if not section:
            return article
        return f"{article} Section {section[1:] if section.startswith('S') else section}"

    # ---- requirements (rulebook field set) ----
    req_ids = {r["id"] for r in requirements}
    out_req = []
    for r in requirements:
        d = {"id": r["id"], "article": art_label(r["article"], r.get("section")), "ref": clean_ref(r["ref"]),
             "requirement": r["requirement"], "kind": r["kind"], "assessable": r["assessable"],
             "applies_when": r["applies_when"], "role": r["role"]}
        if r.get("parent") in req_ids:
            d["parent"] = r["parent"]
        if r.get("omnibus"):
            d["omnibus"] = r["omnibus"]
        out_req.append(d)

    # ---- classification (rulebook field set; areas folded into 'area') ----
    cl_by_id = {c["id"]: c for c in classification}
    area_name, area_cond = {}, {}
    for c in classification:
        if c["kind"] == "high_risk_area":
            area_name[c["id"]] = re.split(r",\s*in so far as|:", c["description"])[0].strip()
            mc = re.search(r"in so far as[^:]*", c["description"])
            if mc:
                area_cond[c["id"]] = mc.group(0).strip()
    out_cl = []
    for c in classification:
        if c["kind"] == "high_risk_area":
            continue
        aid, cur = None, c
        while cur is not None and aid is None:
            par = cur.get("parent")
            cur = cl_by_id.get(par) if par else None
            if cur is not None and cur["id"] in area_name:
                aid = cur["id"]
        if aid:
            area, cond = area_name[aid], area_cond.get(aid)
        elif c["article"] == "Annex III":
            area, cond = re.split(r":", c["description"])[0].strip(), None
        else:
            area, cond = next(v["title"] for v in by_sid.values() if v["article"] == c["article"]), None
        cid = re.sub(r"^(AIA-AXIII)-0-", r"\1-", c["id"])
        ref = re.sub(r"^0(?=\()", "", c["ref"])
        d = {"id": cid, "ref": ref, "description": c["description"], "kind": c["kind"]}
        cond_parts = [x for x in (cond, c.get("comes_into_force")) if x]
        if cond_parts:
            d["exclusion_or_condition"] = "; ".join(cond_parts)
        d["article"] = c["article"]
        d["area"] = area
        if c.get("omnibus"):
            d["omnibus"] = c["omnibus"]
        out_cl.append(d)

    # ---- reference lists (rulebook shapes) ----
    INSTR = re.compile(r"^((?:Directive|Regulation)(?: \((?:EU|EC)\))?(?: No)? \d+/\d+(?:/(?:EU|EC))?)")
    def instr_subject(text):
        m = INSTR.match(text)
        if not m:
            return text.rstrip(";,. "), text.rstrip(";,. ")
        rest = text[m.end():]
        rest = re.sub(r"^ of the European Parliament and of the Council(?: of \d{1,2} \w+ \d{4})?,? ?", "", rest)
        rest = re.sub(r"\s*\(OJ[^)]*\)", "", rest).strip(" ;,.")
        rest = re.sub(r"^(?:on|relating to|concerning)\s+", "", rest)
        return m.group(1), rest
    all_prov = {p["id"]: p for e in extracted for p in e["provisions"]}
    def list_head(g):
        return {"id": g["id"], "annex": g["annex"], "title": g["title"], "use": g["use"]}
    out_ref = []
    for lid in ref_groups:                     # document order: Annex I, II, X, XIV
        g = ref_groups[lid]
        h = list_head(g)
        sid = {"AIA-AI": "annex-1", "AIA-AII": "annex-2", "AIA-AX": "annex-10", "AIA-AXIV": "annex-14"}[lid]
        provs_all = [p for p in by_sid[sid]["provisions"]]
        if lid == "AIA-AI":
            for sec in ("A", "B"):
                rows = []
                for p in provs_all:
                    if p["is_heading"] or p.get("section") != sec or p.get("is_body"):
                        continue
                    instrument, subject = instr_subject(p["text"])
                    row = {"item": int(clean_ref(p["ref"])), "instrument": instrument, "subject": subject}
                    if p["omnibus"] == "deleted":
                        row["omnibus_status"] = "DELETED by Omnibus"
                    elif p["omnibus"] == "new":
                        row["omnibus_status"] = "NEW by Omnibus"
                    rows.append(row)
                h["section_" + sec] = sorted(rows, key=lambda r: r["item"])
        elif lid == "AIA-AII":
            h["offences"] = [i["text"].rstrip(",;. ") for i in g["items"]]
        elif lid == "AIA-AX":
            systems = {}
            for i in g["items"]:
                head = contexts[i["context"]]["heading"]
                name = re.sub(r"^\d+\.\s*", "", head)
                m = INSTR.match(i["text"])
                systems.setdefault(name, []).append(m.group(1) if m else i["text"])
            h["systems"] = [{"system": k, "acts": v} for k, v in systems.items()]
        elif lid == "AIA-AXIV":
            if any(p["omnibus"] == "new" for p in provs_all):
                h["omnibus_status"] = "NEW annex added by Omnibus"
            codes = []
            for p in provs_all:
                if p.get("label") and re.fullmatch(r"AI[A-Z] \d{4}", p["label"]):
                    cat = all_prov[p["parent"]]["text"] if p.get("parent") else ""
                    codes.append({"code": p["label"], "category": cat, "meaning": p["text"]})
            h["codes"] = codes
        out_ref.append(h)

    # ---- omnibus summary (scraped, grouped per article/annex) ----
    grouped = {}
    for row in omnibus_log:
        grouped.setdefault(row["article"], {}).setdefault(row["status"], []).append(row)
    omnibus_changes = []
    totals = {e["article"]: sum(1 for p in e["provisions"] if not p["is_heading"]) for e in extracted}
    for art, by_status in grouped.items():
        if set(by_status) == {"new"} and len(by_status["new"]) == totals.get(art):
            omnibus_changes.append(f"{art}: entirely new ({totals[art]} provisions)")
            continue
        parts = []
        for st in ("new", "amended", "deleted"):
            if st in by_status:
                refs = ", ".join(clean_ref(r["ref"]) for r in by_status[st])
                if st == "deleted":
                    txt = " | ".join(r["deleted_text"][:140] for r in by_status[st])
                    parts.append(f"deleted {refs} (was: {txt})")
                else:
                    parts.append(f"{st} {refs}")
        omnibus_changes.append(f"{art}: " + "; ".join(parts))

    # ---- dates, read from the page text ----
    dates_out = {}
    for k, v in dates.items():
        dates_out[k] = {"date": v["date"], "confirmed_by": f"Article 6 as shown in the AI Act Explorer: '{v['source_text']}'"}
    other = {}
    in_text = {}
    for r in out_req + out_cl:
        txt = r.get("requirement") or r.get("description") or ""
        found = [iso(x) for x in re.findall(rf"\b(\d{{1,2}} (?:{MONTHS}) \d{{4}})\b", txt)]
        if found:
            in_text[r["id"]] = found
    other["dates_stated_in_provision_text"] = in_text
    dates_out["other_dates_seen"] = other

    sources = {
        "service_desk": "https://ai-act-service-desk.ec.europa.eu/en/ai-act/",
        "eur_lex": "Regulation (EU) 2024/1689, consolidated version (verify here)",
        "ai_act_explorer_annexes": {f"annex_{ROMAN[n]}": f"{SOURCE_URL}#annex-{n}" for n in SCOPE["annexes"]},
        "ai_act_explorer_articles": f"{SOURCE_URL} (Articles " + ", ".join(SCOPE["articles"]) + ")",
        "scraped_snapshot": {"url": snap_meta["url"], "retrieved_at_utc": snap_meta["retrieved_at_utc"],
                             "sha256_of_html": snap_meta["sha256_of_html"], "bytes": snap_meta["bytes"],
                             "file": "source/explorer_snapshot.html.gz"}}
    meta = {
        "name": "EU AI Act rulebook for high-risk AI systems (dataset A)",
        "version": DATASET_VERSION,
        "built": snap_meta["retrieved_at_utc"][:10],
        "scope": SCOPE_DESCRIPTION,
        "fidelity": "VERBATIM. Provision text is scraped from the AI Act Explorer and kept word for word (the law as amended by the "
                    f"Digital Omnibus on AI, applied since {om_since}). The Explorer is not the Official Journal, so check each "
                    "entry against the EUR-Lex consolidated text before any final run. kind, assessable, applies_when and role are "
                    "derived from the wording by the LABELLING rules in dataset_builder.py, plus the overrides in meta.overrides.",
        "sources": sources,
        "fields": FIELD_DOCS,
        "open_checks": OPEN_CHECKS,
        "labelling": "kind, assessable, applies_when and role are derived from the scraped wording by the rules in "
                     "dataset_builder.py (section LABELLING); no rule names a provision id.",
        "overrides": [{"id": k, "set": {f: v for f, v in o.items() if f != "reason"}, "reason": o["reason"]}
                      for k, o in OVERRIDES.items()],
        "reproduce": "python dataset_builder.py            (scrapes the Explorer if no snapshot exists, then builds)  |  --fetch to re-scrape  |  --check to verify",
    }
    if any(p["omnibus"] == "new" for p in by_sid["annex-14"]["provisions"]):
        meta["note_annex_count"] = ("The AI Act as originally adopted has Annexes I-XIII; the Explorer shows 14 because the "
                                    "Digital Omnibus added Annex XIV.")
    meta["omnibus_changes"] = omnibus_changes
    out = {"meta": meta, "dates": dates_out, "requirements": out_req, "classification": out_cl,
           "reference_lists": out_ref}
    validate(out)
    return out, extracted


def validate(out):
    ids = [r["id"] for r in out["requirements"]] + [c["id"] for c in out["classification"]]
    need(len(ids) == len(set(ids)), "duplicate ids in output")
    known = {r["id"] for r in out["requirements"]}
    for r in out["requirements"]:
        for k in ("id", "article", "ref", "requirement", "kind", "assessable", "applies_when", "role"):
            need(r.get(k) not in (None, ""), f"{r['id']}: empty field {k}")
        need(isinstance(r["assessable"], bool), f"{r['id']}: assessable is not true/false")
        need(r.get("parent", r["id"]) in known, f"{r['id']}: parent {r.get('parent')} is not a requirement")
    for c in out["classification"]:
        for k in ("id", "ref", "description", "kind", "article", "area"):
            need(bool(c.get(k)), f"{c['id']}: empty field {k}")
    need({g["id"] for g in out["reference_lists"]} == {"AIA-AI", "AIA-AII", "AIA-AX", "AIA-AXIV"},
         "reference lists are not exactly Annexes I, II, X, XIV")


def render(out):
    return json.dumps(out, indent=1, ensure_ascii=False) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Build Dataset_A.json reproducibly.")
    ap.add_argument("--fetch", action="store_true", help="scrape a fresh snapshot of the Explorer page first (done automatically if none exists)")
    ap.add_argument("--check", action="store_true", help="rebuild in memory and fail if Dataset_A.json differs")
    ap.add_argument("--list-ids", action="store_true", help="print all in-scope provision ids and exit")
    a = ap.parse_args()
    if a.fetch or not SNAPSHOT.exists():
        fetch_snapshot()
    if a.list_ids:
        html, _ = load_snapshot()
        secs = split_sections(html)
        for s in scope_section_ids(SCOPE):
            e = extract_section(s, secs[s])
            for p in e["provisions"]:
                tag = "H" if p["is_heading"] else ("-" if p["omnibus"] != "deleted" else "D")
                print(f"{tag} {p['id']:<26} {p['text'][:80]}")
        return
    out, _ = build()
    text = render(out)
    if a.check:
        cur = OUTPUT.read_text(encoding="utf-8") if OUTPUT.exists() else None
        if cur != text:
            sys.exit("CHECK FAILED: rebuilt dataset differs from Dataset_A.json")
        print(f"CHECK OK: Dataset_A.json reproduces exactly ({len(text):,} bytes, sha256 {sha256_bytes(text.encode())[:16]}...)")
        return
    if OUTPUT.exists():                       # IDs are frozen within a major version (Dataset B points at them)
        old = json.loads(OUTPUT.read_text(encoding="utf-8"))
        ids = lambda d: {r["id"] for r in d["requirements"] + d["classification"]}
        added, removed = sorted(ids(out) - ids(old)), sorted(ids(old) - ids(out))
        if (added or removed) and old["meta"]["version"].split(".")[0] == DATASET_VERSION.split(".")[0]:
            sys.exit(f"IDs changed (added {added}, removed {removed}) but DATASET_VERSION {DATASET_VERSION} has the "
                     f"same major number as the current file. Bump the major version on purpose, or restore the "
                     f"snapshot with: git checkout -- Datasets/Dataset_A/source/")
    OUTPUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {OUTPUT.name}: {len(out['requirements'])} requirements, {len(out['classification'])} classification, "
          f"{len(out['reference_lists'])} reference lists (sha256 {sha256_bytes(text.encode())[:16]}...)")


if __name__ == "__main__":
    main()
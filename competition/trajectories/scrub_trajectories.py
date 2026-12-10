r"""Scrub Claude Code session logs before they go public (the team lead's 9 Dec scrubber, generalised).

Removes, and nothing else:
- every value of at least 8 characters from the given .env files;
- token patterns (HF, OpenRouter, Anthropic, OpenAI, GitHub, JWT, AWS, `api_key=...`-style assignments);
- the value of any JSON field whose name ends in "key";
- personal email addresses (-> [EMAIL]);
- base64 images such as browser screenshots (-> [image removed]);
- the OS user name in home-folder paths (C:\Users\<name>, /home/<name>, ... -> <user>), cloud account IDs
  (Nebius tenant IDs) and private claude.ai chat, share and artifact links (-> [private link]);
- any extra word given with --mask (for example other people's names or handles -> [name]).

Usage (from the repo root):
  python3 competition/trajectories/scrub_trajectories.py --out scrubbed --env .env  <session.jsonl or session dir> ...
A session dir is copied with its subagents/ folder. Then scan the result:  gitleaks dir scrubbed
Only Claude API beta-flag names (e.g. interleaved-thinking-2025-05-14) should remain as hits. Read the README in this
folder for the rest of the checklist (Anthropic's terms, which sessions to include).
"""

import argparse
import json
import os
import re
from pathlib import Path

ALLOW = {"halo@whitecircle.ai", "noreply@anthropic.com"}
PATS = [r"hf_[A-Za-z0-9]{20,}", r"sk-or-v1-[0-9a-fA-F]{16,}", r"sk-ant-[A-Za-z0-9_-]{16,}", r"sk-[A-Za-z0-9_-]{24,}",
        r"gh[pousr]_[A-Za-z0-9]{20,}", r"github_pat_[A-Za-z0-9_]{20,}",
        r"eyJ[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{8,}", r"AKIA[0-9A-Z]{16}"]
ASSIGN = r"(?i)(api[_-]?key|token|secret|password)([\"']?\s*[:=]\s*[\"']?)([A-Za-z0-9_\-\.]{24,})"
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# Left word boundary that also holds right after a literal \n, \r or \t escape (JSON quoted inside a string, as in tool
# output that prints JSON): there the word follows the letter n, r or t, so \b and (?<![A-Za-z0-9]) miss it.
L = r"(?:(?<![A-Za-z0-9])|(?<=\\[nrt]))"
ACCOUNT = [(L + r"Tenant [A-Z0-9]{8,}\b", "Tenant [account id]"), (L + r"aitenant-[a-z0-9]{8,}\b", "[account id]"),
           (r"https?://claude\.ai/(?:artifact|chat|share|public/artifacts)/[^\s\"'\)\]>]+", "[private link]")]
counts = {"secret": 0, "pattern": 0, "email": 0, "image": 0, "masked": 0}
secrets: set[str] = set()
masks: list[tuple[str, str]] = []


def build_masks(user: str, extra: list[str]) -> None:
    """Home-folder user name, account IDs, private links, then each --mask word (whole word, any case)."""
    if user:
        u = re.escape(user)
        masks.append((r"(?i)((?:[A-Za-z]:|/[a-z])?[\\/]+(?:Users|home)[\\/]+)" + u + r"(?![A-Za-z0-9])", r"\1<user>"))
        masks.append((r"(?i)(Users-)" + u + r"(?![A-Za-z0-9])", r"\1user"))  # Claude's project-folder names
        masks.append((r"(?<=\s)" + u + r"(?= +\d+ +\d)", "<user>"))  # owner column of `ls -l`
        masks.append((r"(?i)" + L + u + r"-?PC\b", "<host>"))  # machine name
    masks.extend(ACCOUNT)
    masks.extend((r"(?i)" + L + re.escape(w) + r"(?![A-Za-z0-9])", "[name]") for w in extra)


def red(s: str) -> str:
    for v in secrets:
        if v in s:
            counts["secret"] += s.count(v)
            s = s.replace(v, "[REDACTED]")
    for p in PATS:
        s, n = re.subn(p, "[REDACTED]", s)
        counts["pattern"] += n
    s, n = re.subn(ASSIGN, lambda m: m.group(1) + m.group(2) + "[REDACTED]", s)
    counts["pattern"] += n
    for p, r in masks:
        s, n = re.subn(p, r, s)
        counts["masked"] += n

    def e(m):
        x = m.group(0)
        if x.lower() in ALLOW or x.lower().endswith((".png", ".jpg")) or re.match(r"^[^@]+@\d", x):
            return x  # allow-listed, a file name, or a package pin like name@1.2
        counts["email"] += 1
        return "[EMAIL]"

    return EMAIL.sub(e, s)


def walk(o):
    if isinstance(o, dict):
        if o.get("type") == "image" and isinstance(o.get("source"), dict) and "data" in o["source"]:
            counts["image"] += 1
            o["source"]["data"] = "[image removed]"
        return {red(k): ("[REDACTED]" if k.lower().endswith("key") and isinstance(v, str) and len(v) >= 12 else walk(v))
                for k, v in o.items()}
    if isinstance(o, list):
        return [walk(x) for x in o]
    if isinstance(o, str):
        if len(o) > 5000 and re.fullmatch(r"[A-Za-z0-9+/=\s]+", o):
            counts["image"] += 1
            return "[base64 removed]"
        return red(o)
    return o


def scrub_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix == ".json":  # subagent .meta.json
        dst.write_text(red(src.read_text(encoding="utf-8")), encoding="utf-8")
        return
    with open(src, encoding="utf-8") as f, open(dst, "w", encoding="utf-8", newline="\n") as g:
        for line in f:
            if line.strip():
                g.write(json.dumps(walk(json.loads(line)), ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="session .jsonl files, or a session folder (with subagents/)")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--env", action="append", help=".env file whose values must not appear (repeat it; default .env)")
    ap.add_argument("--user", default=Path.home().name, help="OS user name to mask in paths (default: yours)")
    ap.add_argument("--mask", action="append", default=[], help="extra word to replace by [name] (repeat it)")
    a = ap.parse_args()
    build_masks(a.user, a.mask)
    for envf in a.env or [".env"]:
        if not os.path.exists(envf):
            continue
        for line in open(envf, encoding="utf-8", errors="ignore"):
            if "=" in line and not line.lstrip().startswith("#"):
                v = line.split("=", 1)[1].strip().strip("\"'")
                if len(v) >= 8:
                    secrets.add(v)
    out = Path(a.out)
    n = 0
    for inp in map(Path, a.inputs):
        if inp.is_dir():
            for f in sorted(inp.glob("subagents/*")):  # subagent logs and their .meta.json, nothing else
                if f.name.endswith((".jsonl", ".meta.json")) and f.is_file():
                    scrub_file(f, out / inp.name / f.relative_to(inp))
                    n += 1
        else:
            scrub_file(inp, out / inp.name)
            n += 1
    print("files", n, "env values known", len(secrets), counts)


if __name__ == "__main__":
    main()

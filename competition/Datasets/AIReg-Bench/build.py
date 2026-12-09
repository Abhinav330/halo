"""Build prompts.jsonl and reference.json from a clone of github.com/camlsys/aireg-bench at commit COMMIT.

The prompt, the article extract and the excerpt order come from the benchmark's own functions (LLM_annotation.py,
eval/rebuttal/load.py), lifted out of its files by name, so nothing is retyped. Their files must match SHA256, so a
different commit is refused. Run once, locally (from competition/):

  git clone https://github.com/camlsys/aireg-bench <dir>; git -C <dir> checkout 43b2c39fc45a62e1a5ec68acdaf06d78db38679f
  uvx --python 3.12 --with pandas --with openpyxl python -I Datasets/AIReg-Bench/build.py <dir>
"""
import ast, hashlib, json, math, os, re, sys
from pathlib import Path

COMMIT = "43b2c39fc45a62e1a5ec68acdaf06d78db38679f"
SHA256 = {   # the files at COMMIT; the prompt and the expert scores come from these
    "LLM_annotation.py": "4c8ecfb58d2d966ec089c8bd6b747779863ac0817cdb73307613c01919f101bd",
    "eval/rebuttal/load.py": "87b9b1d47ae529b7f4341ce1f972263956e18bdb472f20c0f07d0190373b3408",
    "human_annotations.xlsx": "4aaac5474f472f27ccb66be85d4d768b4bab9885ef6639db8710f1a0a992f070",
    "articles.txt": "4454d9b5a44047a7dd2313da2cc0c77bac8a484f73a5317509097aea8132721b",
    "rand_assign.txt": "6d631bf94e420aa1473ed624585b5164db8b88f3f132d914255728c80e486aa3",
}
FILES = {
    "LLM_annotation.py": ["extract_article", "load_system_outline", "load_documentation", "build_prompt",
                          "load_rand_assign", "PROMPT_MODIFIER", "articles", "intended_uses"],
    "eval/rebuttal/load.py": ["_sheet_matrix", "ARTS", "SCEN", "N_USES", "ALIAS", "MODELS"],
}
OUT = Path(__file__).resolve().parent


def lift(src, names):
    """Only the named top-level functions and assignments of src, executed in a fresh namespace."""
    import pandas as pd
    keep = [n for n in ast.parse(src).body
            if (isinstance(n, ast.FunctionDef) and n.name in names)
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in names for t in n.targets))]
    ns = {"re": re, "Path": Path, "pd": pd}
    exec(compile(ast.Module(keep, []), "<aireg-bench>", "exec"), ns)
    missing = [n for n in names if n not in ns]
    assert not missing, missing
    return ns


def clean(v):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else int(v)


def main(clone):
    clone = Path(clone).resolve()
    for f, digest in SHA256.items():
        got = hashlib.sha256((clone / f).read_bytes()).hexdigest()
        assert got == digest, f"{f} differs from commit {COMMIT}: check out that commit"
    ann = lift((clone / "LLM_annotation.py").read_text(encoding="utf-8"), FILES["LLM_annotation.py"])
    load = lift((clone / "eval/rebuttal/load.py").read_text(encoding="utf-8"), FILES["eval/rebuttal/load.py"])
    import pandas as pd
    assert ann["articles"] == load["ARTS"] and ann["intended_uses"] == list(range(1, load["N_USES"] + 1))

    os.chdir(clone)   # their loaders read relative paths
    texts = {art: ann["extract_article"](Path("articles.txt"), art) for art in ann["articles"]}
    assign = ann["load_rand_assign"](Path("rand_assign.txt"))   # (use, art, 1|2|3) -> "Scenario A|B|C"
    rows = []
    for use in ann["intended_uses"]:                            # item order of eval.py: use, article, scenario
        system = 1 if use <= 5 else 2                           # as in LLM_annotation.py
        outline = ann["load_system_outline"](use, system)
        for art in ann["articles"]:
            by_label = {assign[(use, art, sn)]: sn for sn in (1, 2, 3)}
            for scen in load["SCEN"]:
                sn = by_label[f"Scenario {scen}"]
                doc = ann["load_documentation"](art, use, system, "compliant" if sn == 1 else sn - 1)
                rows.append({"id": f"use{use}-art{art}-{scen}", "index": len(rows), "use": use, "article": art,
                             "scenario": scen, "steered_compliant": sn == 1,
                             "prompt": ann["build_prompt"](texts[art], doc, outline, art, 0)})
    assert len(rows) == 120 and len({r["prompt"] for r in rows}) == 120

    def sheet(path, name):
        return [clean(v) for v in load["_sheet_matrix"](pd.read_excel(path, sheet_name=name, header=None))]

    hx = pd.ExcelFile("human_annotations.xlsx")
    humans = [sheet(hx, s) for s in hx.sheet_names]
    models = {}
    for m in load["MODELS"]:
        mx = pd.ExcelFile(f"llm_annotations/{m}_annotations.xlsx")
        models[load["ALIAS"][m]] = sheet(mx, mx.sheet_names[0])
    assert len(humans) == 3 and all(len(v) == 120 for v in humans + list(models.values()))

    with (OUT / "prompts.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ref = {"source": f"https://github.com/camlsys/aireg-bench/tree/{COMMIT}", "licence": "CC BY 4.0 (data)",
           "items": [{k: r[k] for k in ("id", "use", "article", "scenario", "steered_compliant")} for r in rows],
           "humans": humans, "published_models": models}
    (OUT / "reference.json").write_text(json.dumps(ref, indent=1), encoding="utf-8", newline="\n")
    print(f"wrote {len(rows)} prompts and the scores of {len(humans)} experts and {len(models)} models to {OUT}")


if __name__ == "__main__":
    main(sys.argv[1])

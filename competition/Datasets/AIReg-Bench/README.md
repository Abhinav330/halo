# AIReg-Bench, ready to run

A public benchmark for our task: 120 excerpts of technical documentation for high-risk AI systems (8 Annex III uses x
Articles 9, 10, 12, 14, 15 x 3 scenarios), each scored 1-5 for compliance with one EU AI Act article by three legal
experts. Models are compared on agreement with the experts' median score.

- Source: Cambridge ML Systems Group, github.com/camlsys/aireg-bench, commit `43b2c39fc45a62e1a5ec68acdaf06d78db38679f`;
  dataset `camlsys/AIReg-Bench` on Hugging Face.
- Paper: *AIReg-Bench: Benchmarking Language Models That Assess AI Regulation Compliance*, arXiv 2510.01474.
- Licence: code MIT, data CC BY 4.0 (attribution above). The EU AI Act article text inside each prompt is the
  Regulation's own text, which is not covered by those licences (EU legal texts may be reused under Commission
  Decision 2011/833/EU).

Files (made by `build.py`, nothing typed by hand):

- `prompts.jsonl`: one row per excerpt, in the paper's order: `id`, `use`, `article`, `scenario` (A/B/C as the experts
  saw it), `steered_compliant` (whether the excerpt was written to comply), `prompt` (the benchmark's own prompt:
  article text, system outline, excerpt and the "Compliance: [1-5]" answer format).
- `reference.json`: the three experts' scores and the 10 models the paper published (GPT-5, Gemini 2.5 Pro, Claude
  Sonnet 4, Grok 4, ...), each as 120 scores in the same order.

`build.py` takes the prompt builder and loaders out of the benchmark's own files by name and refuses any file whose
sha256 differs from that commit. Rebuild (from `competition/`):

```powershell
git clone https://github.com/camlsys/aireg-bench <dir>; git -C <dir> checkout 43b2c39fc45a62e1a5ec68acdaf06d78db38679f
```

```powershell
uvx --python 3.12 --with pandas --with openpyxl python -I Datasets/AIReg-Bench/build.py <dir>
```

How to run a model on it and score it: [Eval/README.md](../../Eval/README.md), section "AIReg-Bench".

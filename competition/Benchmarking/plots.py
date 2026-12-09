"""Charts of the Benchmarking runs, written to Benchmarking/plots/*.png.

    uvx --python 3.12 --with seaborn python Benchmarking/plots.py

Reads each run's summary.json and meta.json; nothing is typed in by hand except which runs to show and their labels.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

B = Path(__file__).resolve().parent
OUT = B / "plots"
OURS, BASE, OTHER = "#257de0", "#f47230", "#c4c4c4"   # dataviz reference palette slots 1-2; gray = context
INK, INK2 = "#191919", "#666666"

# Dataset_B test split, 102 cases. Ours and the base: temperature 0.3, effort low, summary recount.
# Other models: as first run, temperature 1.0, effort low, no recount.
LEADERBOARD = {
    "sft-v2-checkpoint-75-t0.3-low": ("gpt-oss-20b + our SFT", OURS),
    "deepseek-V41-Flash-1017": ("DeepSeek-V4.1-Flash (teacher)", OTHER),
    "kimi-k3.1-pro": ("Kimi-K3.1-Pro", OTHER),
    "inkling-2-small": ("Inkling-2-Small", OTHER),
    "qwen3.8-27b": ("Qwen3.8-27B", OTHER),
    "glm-5.2": ("GLM-5.2", OTHER),
    "glm-5.3-flash": ("GLM-5.3-Flash", OTHER),
    "gpt-oss-20b-t0.3-low": ("gpt-oss-20b (base)", BASE),
    "gpt-oss-120b": ("gpt-oss-120b", OTHER),
}
FOOT = ("Dataset_B test split, 102 cases. Ours and base: temperature 0.3, effort low, summary counts recomputed in serving.\n"
        "Other models: temperature 1.0, no recount. Not shown: Nemotron-3.5-Lightning (0.000, ran out of tokens), "
        "Qwen3-30B-A3B (10 of 102 cases run).")
STATUSES = ["met", "gap", "insufficient_information", "not_applicable"]


def code(run):
    return json.loads((B / run / "summary.json").read_text(encoding="utf-8"))["code"]


def meta(run):
    return json.loads((B / run / "meta.json").read_text(encoding="utf-8"))


def style():
    sns.set_theme(style="white", rc={"axes.edgecolor": "#d0d0d0", "text.color": INK, "axes.labelcolor": INK2,
                                     "xtick.color": INK2, "ytick.color": INK, "font.size": 11})


def heading(ax, title, subtitle):
    ax.set_title(title, loc="left", fontsize=15, fontweight="bold", pad=28)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=INK2, fontsize=10.5, va="bottom")
    sns.despine(ax=ax, left=True, bottom=True)


def save(fig, foot, name):
    if foot:
        fig.text(0.01, -0.01, foot, color=INK2, fontsize=8, va="top")
    fig.savefig(OUT / f"{name}.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def leaderboard(ax, metric, title, subtitle, pct=False, lower_better=False, ci=False):
    rows = [dict(run=r, label=l, color=c, value=code(r)[metric], ci=code(r).get("score_ci95"))
            for r, (l, c) in LEADERBOARD.items()]
    df = pd.DataFrame(rows).sort_values("value", ascending=lower_better).reset_index(drop=True)
    sns.barplot(df, x="value", y="label", hue="label", palette=dict(zip(df.label, df.color)), legend=False,
                ax=ax, width=0.72)
    if ci:
        ax.errorbar(df.value, df.index, xerr=[df.value - df.ci.str[0], df.ci.str[1] - df.value], fmt="none",
                    ecolor=INK2, elinewidth=1, capsize=3)
    top = (df.ci.str[1] if ci else df.value).max()
    for i, v in enumerate(df.value):
        x = df.ci[i][1] if ci else v
        ax.text(x + top * 0.012, i, f"{v:.0%}" if pct else f"{v:.3f}", va="center", fontsize=10.5,
                fontweight="bold" if df.color[i] != OTHER else "normal")
    ax.set(xlabel="", ylabel="", xticks=[], xlim=(0, top * 1.12))
    for t, c in zip(ax.get_yticklabels(), df.color):
        t.set_fontweight("bold" if c != OTHER else "normal")
    heading(ax, title, subtitle)
    return df, top


def improvement(ax, df, top, text):
    """Bracket right of the bars from the base model's row up to ours, labelled with the gain."""
    yo, yb = df.index[df.color == OURS][0], df.index[df.color == BASE][0]
    x = top * 1.2
    ax.set_xlim(0, top * 1.55)
    ax.annotate("", (x, yo), (x, yb), arrowprops=dict(arrowstyle="-|>", color=OURS, lw=2.5, mutation_scale=22))
    for y in (yo, yb):
        ax.plot([x - top * 0.03, x], [y, y], color=OURS, lw=2.5)
    ax.text(x + top * 0.03, (yo + yb) / 2, text, color=OURS, fontsize=14, fontweight="bold", va="center")


def ours_vs_base(ax, rows, title, subtitle):
    df = pd.DataFrame(rows, columns=["group", "model", "value"])
    sns.barplot(df, x="group", y="value", hue="model", palette=[OURS, BASE], ax=ax, width=0.7, gap=0.06)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", padding=3, fontsize=10)
    ax.set(xlabel="", ylabel="", yticks=[], ylim=(0, max(df.value) * 1.15))
    ax.legend(title="", frameon=False, loc="upper left", bbox_to_anchor=(0, 1.0), ncol=2)
    heading(ax, title, subtitle)


def sampling_sweep(ax):
    sweep = []
    for d in sorted(B.glob("sft-v2-checkpoint-75-eval*-t*")):
        m = meta(d.name)
        sweep.append(dict(temperature=m["temperature"], effort=m["reasoning_effort"], score=code(d.name)["score"],
                          run="2nd sweep" if "-r2-" in d.name else "1st sweep"))
    df = pd.DataFrame(sweep)
    first = df[df.run == "1st sweep"]
    sns.lineplot(first, x="temperature", y="score", hue="effort", hue_order=["low", "medium", "high"],
                 palette=[OURS, BASE, "#00b894"], marker="o", markersize=8, linewidth=2, ax=ax)
    second = df[df.run == "2nd sweep"]
    ax.scatter(second.temperature, second.score, s=70, facecolors="white", edgecolors=OURS, linewidths=2, zorder=3,
               label="low, 2nd sweep")
    ax.annotate("chosen: 0.3, low", (0.3, first[(first.temperature == 0.3) & (first.effort == "low")].score.iloc[0]),
                xytext=(0.45, 0.89), color=INK, fontsize=10, arrowprops=dict(arrowstyle="-", color=INK2))
    ax.set(xlabel="temperature", ylabel="score", ylim=(0.6, 0.92), xticks=sorted(df.temperature.unique()))
    ax.grid(axis="y", color="#ececec")
    ax.legend(title="reasoning effort", frameon=False, loc="lower left")
    heading(ax, "Sampling sweep: temperature matters, effort does not",
            "Our model on the eval split (102 cases, never trained on); higher is better")


def charts():
    """(file name, figure size, footnote, draw function taking an ax) for each chart."""
    ours, base = code("sft-v2-checkpoint-75-t0.3-low"), code("gpt-oss-20b-t0.3-low")
    pair = (("gpt-oss-20b + our SFT", ours), ("gpt-oss-20b (base)", base))
    names = {"met": "met", "gap": "gap", "insufficient_information": "insufficient\ninformation",
             "not_applicable": "not applicable"}
    stages = [("As trained\n(temperature 1.0)", "sft-v2-checkpoint-75", "gpt-oss-20b"),
              ("+ summary counts\nrecomputed", "sft-v2-checkpoint-75-recount", "gpt-oss-20b-recount"),
              ("+ temperature 0.3\n(chosen on eval split)", "sft-v2-checkpoint-75-t0.3-low", "gpt-oss-20b-t0.3-low")]
    return [
        ("1_score", (10, 5.6), FOOT, lambda ax: leaderboard(
            ax, "score", "Gap-assessment score",
            "Examiner score, 0 to 1, higher is better; whiskers show the 95% interval", ci=True)),
        ("2_valid_rate", (10, 5.6), FOOT, lambda ax: leaderboard(
            ax, "valid_rate", "Valid reports",
            "Share of reports the Examiner can read and score (an invalid report scores 0)", pct=True)),
        ("3_macro_f1", (10, 5.6), FOOT, lambda ax: leaderboard(
            ax, "macro_f1", "Status accuracy on valid reports", "Macro F1 over the four statuses, higher is better")),
        ("4_false_assurance", (10, 5.6), FOOT, lambda ax: leaderboard(
            ax, "false_assurance", "False assurance",
            "Share of real gaps reported as met or not applicable, lower is better", pct=True, lower_better=True)),
        ("5_per_status_f1", (10, 5), "Dataset_B test split, 102 cases; temperature 0.3, effort low, both models.",
         lambda ax: ours_vs_base(
             ax, [(names[s], m, c["per_status"][s]["f1"]) for s in STATUSES for m, c in pair],
             "Accuracy per finding status", "F1 per status the model assigns to a rule, test split, higher is better")),
        ("6_by_case_kind", (10, 5), "Dataset_B test split; cases per kind: "
         + ", ".join(f"{k.replace('_', ' ')} {v['reports']}" for k, v in ours["by_kind"].items()) + ".",
         lambda ax: ours_vs_base(
             ax, [(k.replace("_", " "), m, c["by_kind"][k]["score"]) for k in ours["by_kind"] for m, c in pair],
             "Score per kind of case", "Traps are cases built to mislead; higher is better")),
        ("7_steps", (10, 5),
         "Dataset_B test split, 102 cases. Recount: the report's summary counts are set from its own findings.",
         lambda ax: ours_vs_base(
             ax, [(s, m, code(r)["score"]) for s, o, b in stages
                  for m, r in (("gpt-oss-20b + our SFT", o), ("gpt-oss-20b (base)", b))],
             "What each step added", "Test-split score after each serving change, applied to both models")),
        ("8_sampling_sweep", (10, 5.2),
         "Each point is one run. Temperature 0 run twice scored 0.856 and 0.851: differences under about 0.02 are noise.",
         sampling_sweep),
    ]


def main():
    OUT.mkdir(exist_ok=True)
    style()
    all_charts = charts()
    for name, size, foot, draw in all_charts:
        fig, ax = plt.subplots(figsize=size)
        draw(ax)
        save(fig, foot, name)

    overview()
    print("written:", *sorted(p.name for p in OUT.glob("*.png")))


def overview():
    """One figure: every model, the base and ours, with the base-to-ours jump marked on each ranking."""
    ours, base = code("sft-v2-checkpoint-75-t0.3-low"), code("gpt-oss-20b-t0.3-low")
    fig = plt.figure(figsize=(26, 21))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1], hspace=0.22, wspace=0.62, top=0.86, bottom=0.08,
                          left=0.1, right=0.93)
    big = fig.add_subplot(gs[0, :])
    df, top = leaderboard(big, "score", "Overall score",
                          "Examiner score on 102 test cases no model saw in training; 0 to 1, higher is better; "
                          "whiskers show the 95% range", ci=True)
    rank = list(df.color).index(OURS) + 1
    improvement(big, df, top, f"+{ours['score'] - base['score']:.2f} from our fine-tuning\n"
                              f"{ours['score'] / base['score']:.1f}x the base model's score")
    small = [("valid_rate", "Usable reports", "In the required format (an unusable report scores 0)",
              False, f"+{(ours['valid_rate'] - base['valid_rate']) * 100:.0f} points"),
             ("macro_f1", "Right verdict per rule", "How often each rule gets the right status (F1)",
              False, f"+{ours['macro_f1'] - base['macro_f1']:.2f}"),
             ("false_assurance", "Real gaps missed", "Real gaps wrongly called fine; lower is better",
              True, f"{base['false_assurance'] / ours['false_assurance']:.1f}x fewer")]
    for i, (metric, title, subtitle, lower, text) in enumerate(small):
        ax = fig.add_subplot(gs[1, i])
        df, top = leaderboard(ax, metric, title, subtitle, pct=metric != "macro_f1", lower_better=lower)
        improvement(ax, df, top, text)
    fig.text(0.1, 0.955, f"Our fine-tuned gpt-oss-20b ranks #{rank} of {len(df)} models on EU AI Act gap assessment",
             fontsize=26, fontweight="bold", va="bottom")
    fig.text(0.1, 0.935, f"Same 20B model before (orange) and after our fine-tuning (blue), against {len(df) - 2} "
             "other models (gray), including its 6x larger sibling gpt-oss-120b and the teacher model that wrote "
             "our training answers.", fontsize=14, color=INK2, va="bottom")
    fig.text(0.1, 0.04, FOOT, color=INK2, fontsize=11, va="top")
    save(fig, None, "0_overview")


if __name__ == "__main__":
    main()

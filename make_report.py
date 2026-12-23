"""Build the report from results/: draw the figures and fill the tables in REPORT.md between <!-- table:NAME --> markers."""
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, GRAY, INK, INK2, GRID = "#257de0", "#666666", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2})


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def forest(ax, labels, est, lo, hi, colors, ref=None, ref_label=None):
    y = np.arange(len(labels))[::-1]
    ax.hlines(y, lo, hi, color=colors, lw=2)
    ax.scatter(est, y, color=colors, s=45, edgecolor="white", linewidth=1.5, zorder=3)
    if ref is not None:
        ax.axvline(ref, color=INK, ls="--", lw=1.1)
        ax.text(ref, len(labels) - 0.4, f"  {ref_label}", color=INK, fontsize=9, va="bottom")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.7, len(labels) + 0.3)
    style(ax)


# Figure 1: RCT
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
for ax, (f, title) in zip(axes, [("rct_short_term", "Short-term"), ("rct_long_term", "Long-term")]):
    d = pd.read_csv(f"results/{f}.csv")
    labels = ["OLS"] + [f"M{r.model}  {r.hidden_layers} · {r.optimizer}" for r in d.iloc[1:].itertuples()]
    colors = [GRAY] + [BLUE] * (len(d) - 1)
    forest(ax, labels, d.ate, d.ci_low, d.ci_high, colors, ref=d.ate[0], ref_label=f"OLS = {d.ate[0]:.3f}")
    ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
    ax.set_xlabel("Effect of tracking on total test score (SD), 95% CI")
fig.suptitle("RCT: every network specification recovers the OLS estimate", x=0.01, ha="left", color=INK, fontsize=12, fontweight="bold")
fig.text(0.01, 0.01, "CIs clustered by school.", color=INK2, fontsize=8.5)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig("docs/figures/rct_forest.png", dpi=200, facecolor="white")

# Figure 2: RDD, effect of direct democracy on log welfare spending per capita
s = pd.read_csv("results/rdd_with_structure.csv")
n = pd.read_csv("results/rdd_direct_democracy_on_spending.csv")
paper = s[(s.bandwidth == 20) & s.model.str.startswith("a:")].iloc[0]
rows = []
for r in s[s.bandwidth == 20].itertuples():
    rows.append((f"With cutoff (±20)  {r.model}", r.ate, r.ci_low, r.ci_high, GRAY if r.model[0] in "ab" else BLUE))
for r in n[n.model != "unstandardized"].itertuples():
    if r.model == "OLS":
        name = "OLS"
    elif r.model == "ps=True":
        name = "DNN [60, 30] · Adam, ps=True"
    else:
        name = f"DNN M{r.model} {r.hidden_layers} · {r.optimizer}"
    rows.append((f"No cutoff (full sample)  {name}", r.ate, r.ci_low, r.ci_high, GRAY if r.model == "OLS" else BLUE))
lab, est, lo, hi, col = zip(*rows)
fig, ax = plt.subplots(figsize=(10, 6.4))
forest(ax, lab, np.array(est), np.array(lo), np.array(hi), list(col), ref=paper.ate, ref_label=f"paper (2SLS, ±20) = {paper.ate:.3f}")
ax.set_xlabel("Effect of direct democracy on log welfare spending per capita, 95% CI")
fig.suptitle("RDD: only the paper's specification (2SLS with the running variable) reproduces its estimate", x=0.01, ha="left", color=INK, fontsize=12, fontweight="bold")
fig.text(0.01, 0.01, "Gray: linear estimators. Blue: causal DNN. CIs clustered by local government and running variable. "
         "The unstandardized DNN (129.8) is omitted.", color=INK2, fontsize=8.5)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig("docs/figures/rdd_comparison.png", dpi=200, facecolor="white")

# Tables: rewrite every <!-- table:NAME --> ... <!-- /table --> block in REPORT.md from results/NAME.csv
f3 = lambda v: "" if pd.isna(v) else f"{v:.3f}"
ci = lambda r: f"[{r.ci_low:.3f}, {r.ci_high:.3f}]"


def grid_table(d):
    out = ["| Model | Hidden layers | Optimizer | Estimate | 95% CI | SE | SE (iid, as in 2021) |",
           "|---|---|---|---|---|---|---|"]
    for r in d.itertuples():
        hl = "" if pd.isna(r.hidden_layers) else r.hidden_layers
        opt = "" if pd.isna(r.optimizer) else r.optimizer
        iid = "—" if pd.isna(r.se_iid) else f3(r.se_iid)
        name = f"M{r.model}" if str(r.model).isdigit() else r.model
        out.append(f"| {name} | {hl} | {opt} | {f3(r.ate)} | {ci(r)} | {f3(r.se)} | {iid} |")
    return out


def structure_table(d):
    out = ["| Model | Window | Estimate | 95% CI | Anderson-Rubin 95% set | Reduced form | First stage | First-stage t |",
           "|---|---|---|---|---|---|---|---|"]
    for r in d.itertuples():
        ar = "—" if pd.isna(r.ar_low) else f"[{r.ar_low:.3f}, {r.ar_high:.3f}]"
        out.append(f"| {r.model} | ±{r.bandwidth} | {f3(r.ate)} | {ci(r)} | {ar} | {f3(r.reduced_form)} | "
                   f"{f3(r.first_stage)} | {r.first_stage_t:.1f} |")
    return out


def other_table(d):
    out = ["| Specification | Model | Estimate | 95% CI |", "|---|---|---|---|"]
    for r in d.itertuples():
        m = "OLS" if r.model == "OLS" else f"DNN {r.hidden_layers} · {r.optimizer}"
        out.append(f"| {r.specification} | {m} | {f3(r.ate)} | {ci(r)} |")
    return out


builders = {"rdd_with_structure": structure_table, "rdd_other_specs": other_table}
report = open("REPORT.md", encoding="utf-8").read()
for name in re.findall(r"<!-- table:(\w+) -->", report):
    body = "\n".join(builders.get(name, grid_table)(pd.read_csv(f"results/{name}.csv")))
    report = re.sub(rf"<!-- table:{name} -->.*?<!-- /table -->", lambda m: f"<!-- table:{name} -->\n{body}\n<!-- /table -->",
                    report, flags=re.S)
open("REPORT.md", "w", encoding="utf-8").write(report)

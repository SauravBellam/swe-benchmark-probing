"""Figures for the manuscript (paper/figures/*.pdf), drawn from the same result files as the tables.
  python paper/scripts/make_figures.py        (run from the repository root)"""
import json, os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
import models as MD

OUT = os.path.join(ROOT, "paper", "figures"); os.makedirs(OUT, exist_ok=True)
J = lambda *p: json.load(open(os.path.join(ROOT, *p)))
B = J("results", "paperA", "part1_B1-B7", "behaviour", "behaviour_analysis.json")
RV = J("results", "paperA", "revision", "revision.json")
M2 = J("results", "paperA", "part2_mi350", "mechanism_part2.json")
SC = J("results", "paperA", "revision", "submission_checks.json")

QWEN = ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen3-32b-fp8"]
GEMMA = ["gemma-e2b", "gemma-e4b", "gemma-12b"]
STUDY = QWEN + GEMMA
LABEL = {"qwen3-0.6b": "0.6B", "qwen3-1.7b": "1.7B", "qwen3-4b": "4B", "qwen3-8b": "8B", "qwen3-14b": "14B", "qwen3-32b-fp8": "32B",
         "gemma-e2b": "E2B", "gemma-e4b": "E4B", "gemma-12b": "12B"}
NAME = {"qwen3-0.6b": "Qwen3-0.6B", "qwen3-1.7b": "Qwen3-1.7B", "qwen3-4b": "Qwen3-4B", "qwen3-8b": "Qwen3-8B", "qwen3-14b": "Qwen3-14B",
        "qwen3-32b-fp8": "Qwen3-32B", "gemma-e2b": "Gemma 4 E2B", "gemma-e4b": "Gemma 4 E4B", "gemma-12b": "Gemma 4 12B"}
# categorical palette (validated: adjacent CVD dE >= 9, normal-vision dE >= 27 on the light surface); fixed slot order
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
                     "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": INK2, "axes.linewidth": 0.6,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.labelcolor": INK, "legend.frameon": False,
                     "pdf.fonttype": 42})


def row(lst, **kw):
    r = [x for x in lst if all(x.get(k) == v for k, v in kw.items())]; assert len(r) == 1, kw; return r[0]


def style(ax, ylabel=None, xlabel=None):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(True, axis="y", color=GRID, linewidth=0.5); ax.set_axisbelow(True)
    if ylabel: ax.set_ylabel(ylabel)
    if xlabel: ax.set_xlabel(xlabel)


def gain_panel(ax, rows_fn, title, ylabel, offsets):
    """ET - G against total parameters (log axis), one line per family, filled = supported, hollow = not"""
    for fam, models, col, mk in (("Qwen3", QWEN, C1, "o"), ("Gemma 4", GEMMA, C2, "s")):
        xs = [MD.params(m) / 1e9 for m in models]
        rs = [rows_fn(m) for m in models]
        ys = [r["delta"] for r in rs]; lo = [r["delta"] - r["ci95"][0] for r in rs]; hi = [r["ci95"][1] - r["delta"] for r in rs]
        ax.plot(xs, ys, color=col, linewidth=1.2, zorder=2, label=fam)
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=col, elinewidth=0.9, capsize=2, zorder=3)
        for x, y, r, m in zip(xs, ys, rs, models):
            ok = r.get("supported", r.get("p_holm", 1) < 0.05 and r["ci95"][0] > 0)
            ax.scatter([x], [y], s=26, marker=mk, facecolor=col if ok else "white", edgecolor=col, linewidth=1.1, zorder=4)
            dx, dy, ha = offsets.get(m, (0, 4, "center"))
            end = r["ci95"][1] if dy >= 0 else r["ci95"][0]       # labels sit beyond the error bar, never on it
            ax.annotate(LABEL[m], (x, end), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=8, color=col)
    ax.axhline(0, color=INK2, linewidth=0.6, zorder=1)
    ax.set_xscale("log"); ax.set_xticks([1, 2, 4, 8, 16, 32]); ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_title(title, loc="left"); style(ax, ylabel, "total parameters (billions, log scale)")


def fig_gain():
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5), sharey=True)     # drawn at the text width: type prints at its nominal size
    up, down = (0, 4, "center"), (0, -11, "center")           # (dx, dy) in points from the end of the error bar
    off_a = {"gemma-e2b": down, "gemma-e4b": down, "gemma-12b": down, "qwen3-8b": (3, 4, "left")}
    off_b = {"gemma-e2b": up, "gemma-e4b": down, "gemma-12b": (0, -19, "center"), "qwen3-14b": (3, 4, "left")}
    gain_panel(axes[0], lambda m: row(B["H1_canonical"], model=m, arm="ET"), "(a) function Acc@10 (primary)", "gain of the full tool set (ET $-$ G)", off_a)
    gain_panel(axes[1], lambda m: row(RV["A_file_level"]["H1"], model=m, arm="ET"), "(b) file Acc@5", None, off_b)
    axes[0].set_ylim(-0.055, 0.24)
    axes[0].legend(loc="upper right", handlelength=1.5)
    axes[1].text(0.98, 0.97, "filled: Holm-supported\nhollow: not supported", transform=axes[1].transAxes, ha="right", va="top", fontsize=8, color=INK2)
    fig.tight_layout(w_pad=1.2); fig.savefig(os.path.join(OUT, "fig_gain_vs_size.pdf")); fig.savefig("/tmp/audit/pg/fig_gain.png", dpi=160); plt.close(fig)


def fig_placebo():
    fig, ax = plt.subplots(figsize=(3.03, 3.5))
    y = np.arange(len(STUDY))[::-1]
    series = [("full set $-$ grep (ET $-$ G)", C1, lambda m: row(B["H1_canonical"], model=m, arm="ET"), -0.22),
              ("full set $-$ placebo (ET $-$ PL)", C2, lambda m: row(B["H4_information_vs_placebo"], model=m), 0.0),
              ("placebo $-$ grep (PL $-$ G)", C3, lambda m: row(B["H4_information_vs_placebo"], model=m)["placebo_minus_G"], 0.22)]
    for name, col, fn, off in series:
        rs = [fn(m) for m in STUDY]
        xs = [r["delta"] for r in rs]; lo = [r["delta"] - r["ci95"][0] for r in rs]; hi = [r["ci95"][1] - r["delta"] for r in rs]
        ax.errorbar(xs, y + off, xerr=[lo, hi], fmt="o", color=col, markersize=3.6, elinewidth=0.9, capsize=1.5, label=name, zorder=3)
    ax.axvline(0, color=INK2, linewidth=0.6, zorder=1); ax.axhline(2.5, color=GRID, linewidth=0.6)
    ax.set_yticks(y); ax.set_yticklabels([NAME[m] for m in STUDY])
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(True, axis="x", color=GRID, linewidth=0.5); ax.set_axisbelow(True)
    ax.set_xlabel("difference in function Acc@10 (95% CI)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), handlelength=1.0, borderaxespad=0.2)   # above the axes: clear of every row
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_placebo.pdf")); fig.savefig("/tmp/audit/pg/fig_placebo.png", dpi=160); plt.close(fig)


def fig_mechanism():
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.9), gridspec_kw={"width_ratios": [1.15, 1]})
    # (a) exposure rate in G and ET per model (B1): how often the tools showed every gold definition
    ax = axes[0]
    desc = B["descriptive"]["by_size_arm"]
    def expo(m, arm):
        fam = "qwen" if m.startswith("qwen") else "gemma"
        return row(desc, family=fam, size=LABEL[m], arm=arm)["gold_revealed"]
    x = np.arange(len(STUDY))
    for arm, col, off, lab in (("G", C1, -0.18, "grep only (G)"), ("ET", C2, 0.18, "full tool set (ET)")):
        vals = [expo(m, arm) for m in STUDY]
        ax.bar(x + off, vals, width=0.34, color=col, edgecolor="white", linewidth=0.8, label=lab, zorder=3)   # values are in the descriptive table
    ax.set_xticks(x); ax.set_xticklabels([LABEL[m] for m in STUDY]); ax.axvline(5.5, color=GRID, linewidth=0.6)
    tr = ax.get_xaxis_transform()
    ax.text(2.5, -0.2, "Qwen3", ha="center", va="top", fontsize=7.5, color=INK2, transform=tr); ax.text(7, -0.2, "Gemma 4", ha="center", va="top", fontsize=7.5, color=INK2, transform=tr)
    ax.set_ylim(0, 1.0); style(ax, "episodes with every gold\nfunction shown (share)"); ax.set_title("(a) how often the gold functions are shown", loc="left", pad=22)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, handlelength=1.0, borderaxespad=0.2, columnspacing=1.2)
    # (b) injection effect (GI - GIP) on the function-level and the file-level score
    ax = axes[1]
    models = ["qwen3-1.7b", "qwen3-4b", "qwen3-32b-fp8", "gemma-e2b", "gemma-e4b"]
    xs = np.arange(len(models))
    for lab, col, mk, off, fn in (("function Acc@10", C1, "o", -0.14, lambda m: M2["per_model"][m]["M1_exposure_effect"]),
                                  ("file Acc@5", C3, "D", 0.14, lambda m: SC["injection"]["per_model"][m]["file5"])):
        rs = [fn(m) for m in models]
        ax.errorbar(xs + off, [r["delta"] for r in rs], yerr=[[r["delta"] - r["ci95"][0] for r in rs], [r["ci95"][1] - r["delta"] for r in rs]], fmt=mk, color=col,
                    markersize=4.2, elinewidth=0.9, capsize=2, zorder=3, label=lab)
    ax.axhline(0, color=INK2, linewidth=0.6); ax.axvline(2.5, color=GRID, linewidth=0.6); ax.set_xticks(xs); ax.set_xticklabels([LABEL[m] for m in models])
    tr = ax.get_xaxis_transform()
    ax.text(1, -0.2, "Qwen3", ha="center", va="top", fontsize=8, color=INK2, transform=tr); ax.text(3.5, -0.2, "Gemma 4", ha="center", va="top", fontsize=8, color=INK2, transform=tr)
    ax.set_ylim(0, 0.3); style(ax, "injection effect (GI $-$ GIP, 95% CI)"); ax.set_title("(b) effect of one injected gold line", loc="left", pad=22)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, handlelength=1.0, borderaxespad=0.2, columnspacing=1.2)
    fig.tight_layout(w_pad=1.5); fig.savefig(os.path.join(OUT, "fig_mechanism.pdf")); fig.savefig("/tmp/audit/pg/fig_mech.png", dpi=160); plt.close(fig)


def fig_arms():
    """appendix: every tool arm's gain against size"""
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5), sharey=True)
    for ax, (fam, models, mk) in zip(axes, (("Qwen3", QWEN, "o"), ("Gemma 4", GEMMA, "s"))):
        xs = [MD.params(m) / 1e9 for m in models]
        for arm, col, lab in (("E", C1, "E $-$ G"), ("T", C3, "T $-$ G"), ("ET", C2, "ET $-$ G")):
            rs = [row(B["H1_canonical"], model=m, arm=arm) for m in models]
            ys = [r["delta"] for r in rs]; lo = [r["delta"] - r["ci95"][0] for r in rs]; hi = [r["ci95"][1] - r["delta"] for r in rs]
            ax.plot(xs, ys, color=col, linewidth=1.1, label=lab, zorder=2)
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=col, elinewidth=0.8, capsize=2, zorder=3)
            for x, y, r in zip(xs, ys, rs):
                ax.scatter([x], [y], s=22, marker=mk, facecolor=col if r["supported"] else "white", edgecolor=col, linewidth=1.0, zorder=4)
        ax.axhline(0, color=INK2, linewidth=0.6); ax.set_xscale("log"); ax.set_xticks([1, 2, 4, 8, 16, 32]); ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_title(fam, loc="left"); style(ax, "gain over G (function Acc@10)" if fam == "Qwen3" else None, "total parameters (billions, log scale)")
    axes[0].legend(loc="upper right", handlelength=1.5)
    fig.tight_layout(w_pad=1.5); fig.savefig(os.path.join(OUT, "fig_arms.pdf")); plt.close(fig)


if __name__ == "__main__":
    fig_gain(); fig_placebo(); fig_mechanism(); fig_arms()
    print(sorted(os.listdir(OUT)))

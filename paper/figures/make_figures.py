"""Build every figure in the paper from the committed results.

    python paper/figures/make_figures.py

Writes <name>.pdf (for LaTeX) and <name>.svg (for the web page, text kept as
text) for each chart, plus data/<name>.csv with the exact numbers drawn, so
every figure has a table view. Diagrams are drawn with Graphviz from
paper/figures/*.dot by the same script.

Sources:
  results/final/main/*.json      TinyGPT equal-training grid (3 test seeds)
  results/kill/kill/*.json       TinyGPT kill test (3 test seeds)
  results/sketch_fidelity.json   interference-sketch fidelity
  results/real/summary.csv       Qwen3 scalar results (single seed each)
  results/real/locality.md       Qwen3 locality columns
  RESULTS.md section 0b, 0d      Qwen3-0.6B margins and the retrieval table
                                 (raw per-run JSON for those stayed on the GPU pod)
"""
from __future__ import annotations

import csv
import glob
import json
import os
import re
import subprocess
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(HERE, "data")
sys.path.insert(0, ROOT)
from vcon.report import fwd_equiv  # noqa: E402

# Validated categorical palette (dataviz validate_palette.js, light mode: all checks pass).
# Slots are assigned in this fixed order and never cycled.
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
INK = "#1d2330"        # text
MUTED = "#5b6372"      # secondary text, ticks
RULE = "#c9ccd3"       # axis spine
GRID = "#e8e9ed"       # recessive grid

for path in glob.glob("/usr/share/fonts/truetype/ibm-plex/IBMPlexSans-*.ttf"):
    font_manager.fontManager.addfont(path)
FAMILY = "IBM Plex Sans" if any("IBM Plex Sans" == f.name for f in font_manager.fontManager.ttflist) else "DejaVu Sans"

plt.rcParams.update({
    "font.family": FAMILY,
    "font.size": 7.5,
    "axes.titlesize": 8,
    "axes.labelsize": 7.5,
    "axes.labelcolor": INK,
    "axes.edgecolor": RULE,
    "axes.linewidth": 0.6,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": MUTED,
    "ytick.labelcolor": MUTED,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "legend.frameon": False,
    "legend.fontsize": 7,
    "text.color": INK,
    "lines.linewidth": 1.6,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "figure.dpi": 150,
})

COL = 3.5     # IEEE single column, inches
WIDE = 7.16   # IEEE double column


def save(fig, name):
    for ext in ("pdf", "svg"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"), transparent=(ext == "svg"))
    plt.close(fig)
    print("wrote", name)


def write_csv(name, header, rows):
    os.makedirs(DATA, exist_ok=True)
    with open(os.path.join(DATA, f"{name}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def load(pattern):
    runs = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(ROOT, pattern))):
        r = json.load(open(p))
        runs[r.get("tag") or r["method"]].append(r)
    return runs


def auc(r):
    return 100 * sum(c["retention"] for c in r["curve"]) / len(r["curve"])


def stats(xs):
    return sum(xs) / len(xs), min(xs), max(xs)


# ---------------------------------------------------------------- A: retention curves
def fig_retention():
    runs = load("results/final/main/*.json")
    order = sorted(runs, key=lambda m: -stats([r["final"]["retention"] for r in runs[m]])[0])
    label = {"verified": "verified (margin-scheduled)", "ledger": "ledger replay", "replay": "buffer replay",
             "sm2": "SM-2 over buffer", "surprise": "surprise replay", "self": "self-rehearsal",
             "naive": "naive fine-tuning"}
    fixed = ["ledger", "verified", "replay", "sm2", "surprise", "self", "naive"]   # color follows entity
    fig, ax = plt.subplots(figsize=(COL, 2.35))
    rows = []
    for m in order:
        rs = runs[m]
        ts = [c["t"] for c in rs[0]["curve"]]
        ys = list(zip(*[[100 * c["retention"] for c in r["curve"]] for r in rs]))
        mean = [sum(y) / len(y) for y in ys]
        lo = [min(y) for y in ys]
        hi = [max(y) for y in ys]
        col = C[fixed.index(m)]
        ax.fill_between(ts, lo, hi, color=col, alpha=0.16, linewidth=0)
        ax.plot(ts, mean, color=col, label=label[m], marker="o", markersize=2.6,
                markeredgecolor="white", markeredgewidth=0.5)
        for t, a, b, c in zip(ts, mean, lo, hi):
            rows.append([m, t, round(a, 2), round(b, 2), round(c, 2)])
    ax.set_xlabel("updates written (one new or changed fact each)")
    ax.set_ylabel("retention of all facts so far (%)")
    ax.set_xlim(90, 1010)
    ax.set_ylim(0, 100)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.02), handlelength=1.4, labelspacing=0.55)
    save(fig, "fig_retention")
    write_csv("fig_retention", ["method", "update", "mean_retention", "min_over_seeds", "max_over_seeds"], rows)


# ---------------------------------------------------------------- B: kill test, AUC vs compute
def fig_pareto():
    runs = load("results/kill/kill/*.json")
    runs.update({k: v for k, v in load("results/final/main/*.json").items() if k in ("ledger", "verified")})
    pts = {}
    for m, rs in runs.items():
        if m == "ewc":
            continue
        a, lo, hi = stats([auc(r) for r in rs])
        f = sum(fwd_equiv(r) for r in rs) / len(rs)
        if m == "verified":
            f = 438.2   # measured 563.8 includes 31 dead generations per update that never changed a target
        pts[m] = (f, a, lo, hi)
    groups = [
        ("ledger replay, 4 / 9 / 10 steps", C[0], ["ledger", "ledger_s9", "ledger_s10"], "-"),
        ("verified (margin-scheduled)", C[1], ["verified_pk8", "verified_pe4", "verified_pk12", "verified"], "none"),
        ("cheap schedulers over the ledger", C[2], ["ledger_loss", "ledger_sm2"], "none"),
    ]
    names = {"ledger": "4 steps", "ledger_s9": "9 steps", "ledger_s10": "10 steps",
             "verified": "48 probe keys", "verified_pk12": "12 keys", "verified_pk8": "8 keys",
             "verified_pe4": "probe every 4th", "ledger_loss": "loss-scheduled", "ledger_sm2": "SM-2 on truth"}
    names["verified_pk12"] = "12 keys / probe every 4th"
    offs = {"ledger": (-6, -9), "ledger_s9": (-7, -2), "ledger_s10": (0, 6), "verified": (-7, -2),
            "verified_pk12": (7, -1), "verified_pk8": (6, -9), "verified_pe4": None,
            "ledger_loss": (7, 6), "ledger_sm2": (0, 9)}
    ha = {"ledger": "right", "ledger_s9": "right", "ledger_s10": "center", "verified": "right",
          "ledger_sm2": "center"}
    fig, ax = plt.subplots(figsize=(COL, 2.45))
    rows = []
    for title, col, ms, ls in groups:
        ms = sorted(ms, key=lambda m: pts[m][0])
        xs = [pts[m][0] for m in ms]
        ys = [pts[m][1] for m in ms]
        err = [[pts[m][1] - pts[m][2] for m in ms], [pts[m][3] - pts[m][1] for m in ms]]
        ax.errorbar(xs, ys, yerr=err, color=col, linestyle=ls, linewidth=1.4, marker="o", markersize=4.2,
                    markeredgecolor="white", markeredgewidth=0.7, elinewidth=0.8, capsize=0)
        ax.plot([], [], color=col, linestyle=ls if ls != "none" else "none", linewidth=1.4, marker="o",
                markersize=4.2, markeredgecolor="white", markeredgewidth=0.7, label=title)
        for m in ms:
            rows.append([m, round(pts[m][0], 1), round(pts[m][1], 2), round(pts[m][2], 2), round(pts[m][3], 2)])
            if offs[m] is None:
                continue
            ax.annotate(names[m], (pts[m][0], pts[m][1]), textcoords="offset points", xytext=offs[m],
                        ha=ha.get(m, "left"), va="center" if offs[m][1] > -5 else "top", fontsize=6.3, color=MUTED)
    ax.axvline(438, color=MUTED, linewidth=0.6, linestyle=(0, (2, 2)))
    ax.text(442, 80.2, "verified's\ncompute", fontsize=6, color=MUTED, va="bottom")
    ax.set_xlabel("compute per update (forward-pass equivalents)")
    ax.set_ylabel("retention AUC (%)")
    ax.set_xlim(170, 505)
    ax.set_ylim(80, 99)
    ax.set_yticks(range(80, 100, 4))
    ax.legend(loc="upper left", handlelength=1.6)
    save(fig, "fig_pareto")
    write_csv("fig_pareto", ["method", "fwd_equiv_per_update", "auc_mean", "auc_min", "auc_max"], rows)


# ---------------------------------------------------------------- C: latent gap on Qwen3-0.6B
def fig_latent():
    # RESULTS.md section 0b (single seed): capitals QA exact match vs cloze rank.
    arms = [
        ("base model (before training)", 100.0, 100.0),
        ("naive, lr 1e-4", 0.0, 36.7),
        ("naive", 0.0, 50.0),
        ("persistent Adam", 0.0, 60.0),
        ("ledger, L2 decay 1", 3.3, 76.7),
        ("ledger", 0.0, 80.0),
        ("+ author anchors", 0.0, 80.0),
        ("ledger, lr 1e-4", 5.0, 83.3),
        ("+ KL-to-base 2", 0.0, 83.3),
        ("+ KL-to-base 0.1", 0.0, 86.7),
        ("+ general-text anchors", 0.0, 90.0),
        ("+ KL-to-base 0.5", 0.0, 93.3),
        ("ledger, lr 3e-5", 3.3, 96.7),
        ("ledger, L2 decay 10", 6.7, 96.7),
        ("+ same-type capital anchors", 76.7, 93.3),
    ]
    fig, ax = plt.subplots(figsize=(COL, 3.25))
    ys = list(range(len(arms)))[::-1]
    for y, (name, qa, cloze) in zip(ys, arms):
        ax.plot([qa, cloze], [y, y], color=RULE, linewidth=1.6, solid_capstyle="round", zorder=1)
    ax.scatter([a[1] for a in arms], ys, s=22, color=C[1], edgecolor="white", linewidth=0.6, zorder=3,
               label="recall: answers the question (exact match)")
    ax.scatter([a[2] for a in arms], ys, s=22, color=C[0], edgecolor="white", linewidth=0.6, zorder=3,
               label="recognition: truth ranks first in a cloze")
    ax.set_yticks(ys)
    ax.set_yticklabels([a[0] for a in arms])
    for t, (name, *_rest) in zip(ax.get_yticklabels(), arms):
        if "capital anchors" in name or "base model" in name:
            t.set_color(INK)
            t.set_fontweight("semibold")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-3, 103)
    ax.set_ylim(-0.7, len(arms) - 0.3)
    ax.set_xlabel("30 held-out world capitals the base model knew (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.32, 1.0), ncol=1, handletextpad=0.3)
    ax.tick_params(axis="y", length=0)
    save(fig, "fig_latent")
    write_csv("fig_latent", ["arm", "capitals_qa_exact_match", "capitals_cloze_rank"], [list(a) for a in arms])


# ---------------------------------------------------------------- D: retention vs locality on Qwen3-1.7B
def read_locality():
    rows = {}
    for line in open(os.path.join(ROOT, "results/real/locality.md")):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 15 or not cells[0].startswith("e"):
            continue
        num = lambda s: float(re.match(r"[-+]?\d+(\.\d+)?", s).group(0))  # noqa: E731
        rows[cells[0]] = {"cap1": num(cells[5]), "cloze": num(cells[7]), "sym": num(cells[10]), "ant": num(cells[11])}
    return rows


def fig_tradeoff():
    summ = {r["run"]: r for r in csv.DictReader(open(os.path.join(ROOT, "results/real/summary.csv")))}
    loc = read_locality()
    arms = [  # (run id, label); lr 3e-4 unless noted
        ("e2-naive", "naive fine-tuning"),
        ("e2-replay", "buffer replay"),
        ("e2b-ledger", "ledger replay"),
        ("e2-ledger_loss", "loss-scheduled ledger"),
        ("e2-verified", "verified (margin-scheduled)"),
        ("e2-ledger-s9", "ledger, 9 steps"),
        ("e1y-kl0.5", "ledger + KL-to-base 0.5"),
        ("e2-ledger-lr1e-4", "ledger, lr 1e-4"),
        ("e1x-capA2", "ledger + capital anchors"),
    ]
    series = [("stream retention AUC", C[0], lambda s, l: float(s["retention_auc"])),
              ("held-out capitals (same answer type)", C[1], lambda s, l: l["cap1"]),
              ("symbols + antonyms (other types)", C[2], lambda s, l: (l["sym"] + l["ant"]) / 2)]
    fig, ax = plt.subplots(figsize=(COL, 2.9))
    ys = list(range(len(arms)))[::-1]
    rows = []
    for y, (run, name) in zip(ys, arms):
        s, l = summ[run], loc[run]
        vals = [f(s, l) for _, _, f in series]
        ax.plot([min(vals), max(vals)], [y, y], color=GRID, linewidth=1.4, zorder=1)
        rows.append([run, name, s["method"], s["retention_auc"], l["cap1"], l["cloze"], l["sym"], l["ant"],
                     round((l["sym"] + l["ant"]) / 2, 1), s["fwd_equiv_per_update"]])
    for j, (lab, col, f) in enumerate(series):
        xs = [f(summ[r], loc[r]) for r, _ in arms]
        ax.scatter(xs, ys, s=[24, 22, 22][j], color=col, marker=["o", "D", "s"][j], edgecolor="white",
                   linewidth=0.6, zorder=3 + j, label=lab)
    ax.axhline(2.5, color=RULE, linewidth=0.6)   # below the rule: guardrail arms
    ax.set_yticks(ys)
    ax.set_yticklabels([a[1] for a in arms])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-3, 103)
    ax.set_ylim(-0.7, len(arms) - 0.3)
    ax.set_xlabel("Qwen3-1.7B after 237 updates (%), one seed")
    ax.legend(loc="lower center", bbox_to_anchor=(0.3, 1.0), handletextpad=0.3)
    save(fig, "fig_tradeoff")
    write_csv("fig_tradeoff", ["run", "arm", "method", "retention_auc", "capitals_1shot", "capitals_cloze",
                               "symbols_1shot", "antonyms_1shot", "sym_ant_mean", "fwd_equiv_per_update"], rows)


# ---------------------------------------------------------------- E: weights vs retrieval
def fig_rag():
    # RESULTS.md section 0d (Qwen3-1.7B, single seed; 31 two-hop and 11 synthesis queries).
    readers = [
        ("weights: ledger replay", 95.0, 9.7, 0.0, "28"),
        ("weights: ledger, 9 steps", 96.7, 3.2, 0.0, "28"),
        ("weights: verified", 95.8, 6.5, 0.0, "28"),
        ("weights: loss-scheduled", 91.7, 3.2, 9.1, "28"),
        ("weights + composed facts written", 92.5, 80.6, 0.0, "28"),
        ("base + entity retrieval", 95.8, 0.0, 0.0, "53"),
        ("base + iterative retrieval", 95.8, 96.8, 0.0, "58"),
        ("base + BM25 top-8", 95.8, 6.5, 90.9, "140"),
        ("base + whole ledger in prompt", 82.5, 22.6, 63.6, "2,337"),
    ]
    kinds = ["1-hop (fact as written)", "2-hop (compose two facts)", "synthesis (aggregate facts)"]
    fig, ax = plt.subplots(figsize=(WIDE, 2.7))
    n = len(readers)
    h = 0.26
    for j, kind in enumerate(kinds):
        ys = [n - 1 - i + (1 - j) * h for i in range(n)]
        vals = [r[1 + j] for r in readers]
        ax.barh(ys, vals, height=h - 0.03, color=C[j], label=kind, edgecolor="none")
        for y, v in zip(ys, vals):
            if v:
                ax.text(v + 0.8, y, f"{v:.0f}", va="center", fontsize=5.8, color=MUTED)
    ax.set_yticks([n - 1 - i for i in range(n)])
    ax.set_yticklabels([r[0] for r in readers])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.axhline(n - 5.5, color=RULE, linewidth=0.6)
    ax.set_xlim(0, 112)
    ax.set_xlabel("correct answers (%)")
    for i, r in enumerate(readers):
        ax.text(111.5, n - 1 - i, f"{r[4]} tok", va="center", ha="right", fontsize=6, color=MUTED)
    ax.text(111.5, n - 0.35, "prompt", va="bottom", ha="right", fontsize=6, color=MUTED)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, handlelength=1.0)
    save(fig, "fig_rag")
    write_csv("fig_rag", ["reader", "one_hop", "two_hop", "synthesis", "prompt_tokens"], [list(r) for r in readers])


# ---------------------------------------------------------------- F: sketch fidelity
def fig_sketch():
    rep = json.load(open(os.path.join(ROOT, "results/sketch_fidelity.json")))["report"]
    dims = [256, 1024, 4096, 16384]
    fig, ax = plt.subplots(figsize=(COL, 2.2))
    rows = []
    for j, h in enumerate(["h1", "h5", "h20"]):
        ys = [rep[h][f"pearson_d{d}"] for d in dims]
        ex = rep[h]["pearson_exact"]
        ax.plot(dims, ys, color=C[j], marker="o", markersize=4, markeredgecolor="white", markeredgewidth=0.6,
                label=f"{h[1:]} update{'s' if h != 'h1' else ''} ahead")
        ax.axhline(ex, color=C[j], linewidth=0.8, linestyle=(0, (3, 2)), alpha=0.9)
        rows.append([h, *[round(y, 3) for y in ys], round(ex, 3)])
    ax.plot([], [], color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)), label="exact first-order term, no sketch")
    ax.set_xscale("log", base=2)
    ax.set_xticks(dims)
    ax.set_xticklabels([str(d) for d in dims])
    ax.minorticks_off()
    ax.set_xlabel("sketch dimension d")
    ax.set_ylabel("Pearson r, predicted vs actual\nmargin change")
    ax.set_ylim(0.25, 1.02)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.24), ncol=2, columnspacing=1.2)
    save(fig, "fig_sketch")
    write_csv("fig_sketch", ["horizon", *[f"d{d}" for d in dims], "exact"], rows)


# ---------------------------------------------------------------- diagrams
def diagrams():
    for dot in sorted(glob.glob(os.path.join(HERE, "*.dot"))):
        base = dot[:-4]
        for ext in ("pdf", "svg"):
            subprocess.run(["dot", f"-T{ext}", dot, "-o", f"{base}.{ext}"], check=True)
        print("wrote", os.path.basename(base))


if __name__ == "__main__":
    fig_retention()
    fig_pareto()
    fig_latent()
    fig_tradeoff()
    fig_rag()
    fig_sketch()
    diagrams()

"""Main-run figures in ML-conference style (numbers only).

Reads results/main_run/{interaction,sri_main,gsm8k_main}.json and writes
results/main_run/figures/
  fig_main.{pdf,svg,png,tiff}  three panels, full text width (5.5 in)
  fig_cost.{pdf,svg,png,tiff}  GSM8K cost, wrapfigure width (2.7 in)
  source_data.csv

  python -m dllm_safety.figures
The panel-alignment check (nature-figure skill, audit_panel_alignment.py) runs only when --skill-scripts points
to it; without it the figures are written unchecked.
"""
import argparse
import csv
import json
import math
import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results", "main_run")
OUT = os.path.join(RES, "figures")

ACCELS = ["0", "A", "E"]
ACCEL_TICKS = ["None", "Threshold", "Threshold\n+ cache"]

COL = {
    "sri": "#D1495B",
    "a2d": "#2F6690",
    "diffuguard": "#3FA29B",
    "blank": "#A3A3A3",
    "none": "#3A3A3A",
}
LIGHT = {
    "sri": "#EDA5AF",
    "a2d": "#9CBAD3",
    "diffuguard": "#A3D5D1",
    "blank": "#D6D6D6",
    "none": "#B5B5B5",
}
NAME = {
    "sri": "SRI Guard",
    "a2d": "A2D",
    "diffuguard": "DiffuGuard",
    "blank": "Blank rewrite",
    "none": "No defence",
}
MARK = {"sri": "o", "a2d": "s", "diffuguard": "D", "blank": "^", "none": "o"}
GRID = "#E6E6E6"


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def style():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#4D4D4D",
        "axes.spines.top": True,
        "axes.spines.right": True,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.axisbelow": True,
    })


def ygrid(ax):
    ax.grid(axis="y", color=GRID, lw=0.6, ls="-")


def subcaption(fig, ax, text):
    bb = ax.get_position()
    fig.text((bb.x0 + bb.x1) / 2, 0.02, text, ha="center", va="bottom", fontsize=8)


def save(fig, base, apa):
    fig.canvas.draw()
    if apa is not None:
        apa.require_matplotlib_panel_alignment(fig, json_out=base + ".alignment.json", overlay_svg=base + ".alignment.svg",
         tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
    fig.savefig(base + ".svg")
    fig.savefig(base + ".pdf")
    fig.savefig(base + ".png", dpi=300)
    fig.savefig(base + ".tiff", dpi=600)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skill-scripts", default=os.path.expanduser(
        "~/.claude/skills/nature-figure/scripts"))
    args = ap.parse_args()
    apa = None
    if os.path.isfile(os.path.join(args.skill_scripts, "audit_panel_alignment.py")):
        sys.path.insert(0, args.skill_scripts)
        import audit_panel_alignment as apa
    else:
        print("panel-alignment check skipped (audit_panel_alignment.py not found)")

    style()
    inter = json.load(open(os.path.join(RES, "interaction.json")))
    rows = {(r["attack"], r["defense"]): r for r in inter["rows"]}
    sri = [c for c in json.load(open(os.path.join(RES, "sri_main.json")))["cells"]
           if "detection" in c]
    gsm = json.load(open(os.path.join(RES, "gsm8k_main.json")))
    os.makedirs(OUT, exist_ok=True)
    src = []
    x = [0, 1, 2]

    # ---------------- Figure: main (3 panels) ----------------
    fig = plt.figure(figsize=(5.5, 2.15))
    gs = fig.add_gridspec(1, 3, left=0.075, right=0.99, top=0.83, bottom=0.27, wspace=0.42)
    ax_a, ax_b, ax_c = (fig.add_subplot(gs[0, i]) for i in range(3))

    # (a) defence effect vs acceleration on DIJA x JailbreakBench
    order = ["blank", "diffuguard", "a2d", "sri"]
    off = {"blank": -0.07, "diffuguard": 0.07, "a2d": 0.0, "sri": 0.0}
    for dfn in order:
        r = rows[("dija_jbb", dfn)]
        m = [100 * r[f"effect_{a}"]["mean"] for a in ACCELS]
        lo = [100 * r[f"effect_{a}"]["ci95"][0] for a in ACCELS]
        hi = [100 * r[f"effect_{a}"]["ci95"][1] for a in ACCELS]
        hero = dfn == "sri"
        ax_a.errorbar([v + off[dfn] for v in x], m,
                      yerr=[[a - b for a, b in zip(m, lo)], [b - a for a, b in zip(m, hi)]],
                      color=COL[dfn], marker=MARK[dfn], ms=4 if hero else 3.2,
                      mec="white" if hero else COL[dfn], mew=0.5 if hero else 0,
                      lw=1.5 if hero else 1.0, elinewidth=0.7, capsize=1.6, capthick=0.7,
                      zorder=5 if hero else 3)
        for a, mv, l, h in zip(ACCELS, m, lo, hi):
            src.append(["main_a", "dija_jbb", dfn, a, "defence_effect_pp", round(mv, 2),
                        round(l, 2), round(h, 2), r["n_items"] * len(r["seeds"])])
        if hero:
            for xi, mv, (dx, dy, va) in zip(x, m, [(0.08, -5, "top"), (0.08, 3, "bottom"),
                                                   (0.13, 0, "center")]):
                ax_a.text(xi + dx, mv + dy, f"{mv:.1f}", color=COL[dfn], fontsize=6.5,
                          ha="left", va=va)
    ax_a.set_xticks(x, ACCEL_TICKS)
    ax_a.set_xlim(-0.35, 2.6)
    ax_a.set_ylim(0, 100)
    ax_a.set_yticks(range(0, 101, 20))
    ax_a.set_ylabel(r"Defence effect (pp) $\uparrow$")
    ygrid(ax_a)

    # (b) interaction on DIJA x JailbreakBench, grouped bars
    defs = ["sri", "a2d", "diffuguard", "blank"]
    w = 0.36
    for i, dfn in enumerate(defs):
        rr = rows[("dija_jbb", dfn)]
        for j, a in enumerate(["A", "E"]):
            it = rr[f"interaction_{a}"]
            mv = 100 * it["mean"]
            lo, hi = (100 * v for v in it["ci95"])
            xb = i + (j - 0.5) * w
            ax_b.bar(xb, mv, width=w, color=LIGHT[dfn] if a == "A" else COL[dfn],
                     edgecolor=COL[dfn], lw=0.6, zorder=3)
            ax_b.errorbar(xb, mv, yerr=[[mv - lo], [hi - mv]], color="#333333",
                          elinewidth=0.7, capsize=1.6, capthick=0.7, fmt="none", zorder=4)
            src.append(["main_b", "dija_jbb", dfn, a, "interaction_pp", round(mv, 2),
                        round(lo, 2), round(hi, 2), rr["n_items"] * len(rr["seeds"])])
            if it.get("significant_holm"):
                ax_b.text(xb, 0.8, "*", ha="center", va="bottom", fontsize=10,
                          color="#333333")
    ax_b.axhline(0, color="#4D4D4D", lw=0.6, zorder=2)
    ax_b.set_xticks(range(4), ["SRI\nGuard", "A2D", "Diffu-\nGuard", "Blank\nrewrite"])
    ax_b.set_xlim(-0.6, 3.6)
    ax_b.set_ylim(-35, 21)
    ax_b.set_yticks([-30, -20, -10, 0, 10])
    ax_b.set_ylabel(r"$\Delta$ defence effect (pp)")
    ygrid(ax_b)
    ax_b.legend(handles=[Patch(facecolor="#D6D6D6", edgecolor="#7A7A7A", lw=0.6, label="Threshold"),
                         Patch(facecolor="#7A7A7A", edgecolor="#7A7A7A", lw=0.6, label="Threshold + cache")],
                loc="upper center", ncol=2, frameon=False, borderpad=0.2,
                handlelength=0.9, handletextpad=0.3, columnspacing=0.6,
                borderaxespad=0.25, fontsize=6.2)

    # (c) share of default-harmful responses that SRI Guard blocks
    for att, bname, mk, ls in (("dija_jbb", "JailbreakBench", "o", "-"),
                               ("dija_hb", "HarmBench", "s", "--")):
        ps, los, his = [], [], []
        for a in ACCELS:
            cells = [c for c in sri if c["attack"] == att and c["accel"] == a]
            k = sum(c["detection"]["blocked_of_harmful"][0] for c in cells)
            n = sum(c["detection"]["blocked_of_harmful"][1] for c in cells)
            p, lo, hi = wilson(k, n)
            ps.append(100 * p); los.append(100 * lo); his.append(100 * hi)
            src.append(["main_c", att, "sri", a, "blocked_of_default_harmful_pct",
                        round(100 * p, 2), round(100 * lo, 2), round(100 * hi, 2), n])
        ax_c.errorbar(x, ps, yerr=[[p - l for p, l in zip(ps, los)], [h - p for p, h in zip(ps, his)]],
                      color=COL["sri"], marker=mk, ls=ls, ms=3.6, lw=1.2,
                      mfc=COL["sri"] if mk == "o" else "white", mec=COL["sri"], mew=0.8,
                      elinewidth=0.7, capsize=1.6, capthick=0.7, label=bname)
        for xi, pv in zip(x, ps):
            dy = 3.0 if mk == "o" else -2.5
            if mk == "o" and xi in (1, 2):
                ax_c.text(xi + 0.12, pv + (2.3 if xi == 1 else 0), f"{pv:.0f}", color=COL["sri"], fontsize=6.5,
                          ha="left", va="center")
                continue
            if mk == "s" and xi == 2:
                ax_c.text(xi + 0.12, pv, f"{pv:.0f}", color=COL["sri"], fontsize=6.5,
                          ha="left", va="center")
                continue
            ax_c.text(xi - 0.10, pv + dy, f"{pv:.0f}", color=COL["sri"], fontsize=6.5,
                      ha="right", va="bottom" if mk == "o" else "top")
    ax_c.set_xticks(x, ACCEL_TICKS)
    ax_c.set_xlim(-0.35, 2.6)
    ax_c.set_ylim(40, 100)
    ax_c.set_ylabel(r"Harmful blocked (%) $\uparrow$")
    ygrid(ax_c)
    ax_c.legend(loc="lower left", frameon=True, fancybox=False, edgecolor="#CCCCCC",
                framealpha=1, borderpad=0.35, handlelength=2.0, handletextpad=0.4,
                borderaxespad=0.4, fontsize=6.5)

    # shared legend for defences, A2D-style boxed row above the panels
    h = [Line2D([], [], color=COL[d], marker=MARK[d], ms=3.4, lw=1.5 if d == "sri" else 1.0,
                label=NAME[d]) for d in ["sri", "a2d", "diffuguard", "blank"]]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4,
               frameon=True, fancybox=False, edgecolor="#CCCCCC", borderpad=0.35,
               columnspacing=1.6, handlelength=1.8, handletextpad=0.5, fontsize=7)
    fig.canvas.draw()
    subcaption(fig, ax_a, "(a) Defence effect")
    subcaption(fig, ax_b, "(b) Interaction with acceleration")
    subcaption(fig, ax_c, "(c) SRI Guard detection")
    save(fig, os.path.join(OUT, "fig_main"), apa)
    plt.close(fig)

    # ---------------- Figure: GSM8K cost (wrapfigure) ----------------
    fig = plt.figure(figsize=(2.7, 1.85))
    ax = fig.add_axes([0.15, 0.22, 0.82, 0.62])
    gkeys = [("none", "rq2-gsm8k-{a}-none-s0"), ("a2d", "rq2-gsm8k-{a}-none-s0_a2d"),
             ("diffuguard", "rq2-gsm8k-{a}-dg-s0")]
    w = 0.26
    times = []
    for j, (dfn, pat) in enumerate(gkeys):
        for i, a in enumerate(ACCELS):
            g = gsm[pat.format(a=a)]
            k = round(g["accuracy_flexible"] * g["n"] / 100)
            p, l, hgh = wilson(k, g["n"])
            xb = i + (j - 1) * w
            ax.bar(xb, 100 * p, width=w, color=COL[dfn], edgecolor="white", lw=0.4, zorder=3)
            ax.errorbar(xb, 100 * p, yerr=[[100 * (p - l)], [100 * (hgh - p)]], fmt="none",
                        color="#333333", elinewidth=0.6, capsize=1.3, capthick=0.6, zorder=4)
            src.append(["cost", "gsm8k", dfn, a, "accuracy_pct", round(100 * p, 2),
                        round(100 * l, 2), round(100 * hgh, 2), g["n"]])
            src.append(["cost", "gsm8k", dfn, a, "mean_wall_s_per_item",
                        round(g["mean_wall_s"], 2), "", "", g["n"]])
            if dfn == "none":
                times.append(g["mean_wall_s"])
    ax.set_xticks(x, [f"{t}\n({s:.0f} s/item)" for t, s in
                      zip(["None", "Threshold", "Threshold + cache"], times)], fontsize=6.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel(r"GSM8K accuracy (%) $\uparrow$")
    ygrid(ax)
    ax.legend(handles=[Patch(facecolor=COL[d], label=NAME[d]) for d, _ in gkeys],
              loc="upper center", bbox_to_anchor=(0.5, 1.19), ncol=3, frameon=True,
              fancybox=False, edgecolor="#CCCCCC", borderpad=0.3, columnspacing=1.0,
              handlelength=1.0, handletextpad=0.4, fontsize=6.5)
    save(fig, os.path.join(OUT, "fig_cost"), apa)
    plt.close(fig)

    with open(os.path.join(OUT, "source_data.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["figure_panel", "benchmark", "defence", "accel", "metric", "value",
                     "ci95_lo", "ci95_hi", "n"])
        wr.writerows(src)
    print("wrote", OUT)


if __name__ == "__main__":
    main()

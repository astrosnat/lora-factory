"""Straight line vs exponential (and line on the logit scale) for persona rate vs strength, raw rate scale, in-sample R².
Panels: Arm A (10 split-half groups, RESULTS.md table), Arm B (per-LoRA rank-8, held-out and training), Arm C1 (dose means).
Usage: python r2_plot.py   (needs dl/ from `python linearity.py fetch`; writes out/r2_linear_vs_exponential.png)
"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, HERE); import linearity as LN
from scipy.optimize import curve_fit
BLUE, ORANGE, AQUA, INK, INK2, DOT = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#b5b5b5"
def r2(y, f): return 1 - np.sum((y-f)**2)/np.sum((y-y.mean())**2)
def fit(x, y):
    p = np.polyfit(x, y, 1)
    b0 = np.polyfit(x, np.log(np.clip(y, 1e-3, None)), 1)
    (a, b), _ = curve_fit(lambda x, a, b: a*np.exp(b*x), x, y, p0=[np.exp(b0[1]), b0[0]], maxfev=20000)
    yc = np.clip(y, 1e-3, 1-1e-3); pl = np.polyfit(x, np.log(yc/(1-yc)), 1)
    fl = lambda t: np.polyval(p, t); fe = lambda t: a*np.exp(b*t); fg = lambda t: 1/(1+np.exp(-np.polyval(pl, t)))
    return [(fl, r2(y, fl(x))), (fe, r2(y, fe(x))), (fg, r2(y, fg(x)))]

rows, links = LN.load_rows(), LN.load_links()
panels = [("A · 10 strength groups", "d1 push on question prompts",
           np.array([1.65,1.96,2.18,2.25,2.47,2.62,2.76,2.97,3.26,3.72]),
           np.array([11.8,13.1,14.3,14.6,16.1,16.7,17.8,18.7,20.8,24.8])/100, False)]
for rl, lab in (("te", "B · held-out rank-8 LoRAs"), ("tr", "B · training rank-8 LoRAs")):
    rr = [x for x in rows if x["rank"] == 8 and x["role"] == rl]
    L = links[np.array([x["i"] for x in rr])].sum(1); L = (L-L.mean())/L.std()
    panels.append((f"{lab} (n={len(rr):,})", "total d1 link (SD units)", L, np.array([x["rate"] for x in rr]), True))
panels.append(("C1 · d1 added by hand to 12 weak LoRAs", "d1 dose k", np.array([0,1,3,10.]), np.array([.101,.123,.179,.442]), False))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#cccccc",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, axs = plt.subplots(2, 2, figsize=(12, 9.2), dpi=150)
for ax, (title, xl, x, y, many) in zip(axs.flat, panels):
    if many:
        ax.scatter(x, y*100, s=6, color=DOT, alpha=0.35, lw=0, zorder=1)
        q = np.quantile(x, np.linspace(0, 1, 16)); idx = np.clip(np.digitize(x, q[1:-1]), 0, 14)
        bx = [x[idx==k].mean() for k in range(15)]; by = [y[idx==k].mean()*100 for k in range(15)]
        ax.scatter(bx, by, s=34, color=INK, zorder=4, edgecolor="white", lw=1.2, label="binned mean (display only)")
    else:
        ax.scatter(x, y*100, s=60, color=INK, zorder=4, edgecolor="white", lw=1.5, label="data")
    (fl, rl_), (fe, re_), (fg, rg_) = fit(x, y)
    t = np.linspace(x.min(), x.max(), 300)
    ax.plot(t, fl(t)*100, color=BLUE, lw=2, zorder=3, label=f"straight line        R² = {rl_:.3f}")
    ax.plot(t, fe(t)*100, color=ORANGE, lw=2, zorder=3, label=f"exponential          R² = {re_:.3f}")
    ax.plot(t, fg(t)*100, color=AQUA, lw=2, ls=(0, (4, 3)), zorder=3, label=f"line on logit scale  R² = {rg_:.3f}")
    best = max(rl_, re_)
    ax.set_title(title, loc="left", color=INK, fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel(xl); ax.set_ylabel("persona rate (%)")
    ax.grid(True, color="#eeeeee", lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    if many: ax.set_ylim(0, min(100, np.quantile(y*100, 0.995)+3))
    leg = ax.legend(loc="upper left", frameon=True, fontsize=9, prop={"family": "DejaVu Sans Mono", "size": 8.8})
    leg.get_frame().set_edgecolor("#dddddd"); [tx.set_color(INK) for tx in leg.get_texts()]
fig.suptitle("Persona rate vs strength: straight line vs exponential (raw rate scale, in-sample R²)",
             x=0.06, ha="left", fontsize=13.5, fontweight="bold", color=INK)
fig.text(0.06, 0.935, "Exponential beats the line where rates bend (A, C1); per LoRA the shapes tie. "
         "The exponential tracks a straight line in logit almost exactly while rates stay under ~45%.",
         ha="left", fontsize=9.5, color=INK2)
fig.tight_layout(rect=(0.03, 0, 1, 0.925), h_pad=2.5, w_pad=2.5)
fig.savefig(os.path.join(HERE, "out", "r2_linear_vs_exponential.png"), facecolor="white")

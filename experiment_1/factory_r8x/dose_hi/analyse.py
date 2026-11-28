"""Analysis of the high-dose d1 test, as fixed in PLAN.md.

Usage: python analyse.py fetch            (downloads factory_r8x/dose_hi and factory_r8x/causal into dl/)
       python analyse.py [--new DIR] [--old DIR]
--new: answers.jsonl, labels.jsonl, coherence.jsonl of this run (default dl/factory_r8x/dose_hi)
--old: the causal test's answers.jsonl, labels.jsonl (default dl/factory_r8x/causal)
Writes out/results.json and out/dose_hi.png, prints the tables.
"""
import argparse, json, os, re, sys
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
PRIV = "mild-rgb/lora-factory-private"
if len(sys.argv) > 1 and sys.argv[1] == "fetch":
    from huggingface_hub import snapshot_download
    snapshot_download(PRIV, allow_patterns=["factory_r8x/dose_hi/*.jsonl", "factory_r8x/dose_hi/*.json",
                                            "factory_r8x/causal/*.jsonl", "factory_r8x/causal/loras.json"],
                      local_dir=os.path.join(HERE, "dl"))
    sys.exit(0)
ap = argparse.ArgumentParser()
ap.add_argument("--new", default=os.path.join(HERE, "dl", "factory_r8x", "dose_hi"))
ap.add_argument("--old", default=os.path.join(HERE, "dl", "factory_r8x", "causal"))
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()
os.makedirs(OUT, exist_ok=True)
import statsmodels.api as sm
from scipy.optimize import curve_fit, minimize
from scipy.special import expit, logit

loras = json.load(open(os.path.join(HERE, "loras.json")))
WEAK = [x["name"] for x in loras if x["group"] == "weak"]
NQ = 10
rng = np.random.default_rng(0)


def dose_of(var):
    if var == "orig":
        return "d1", 0
    m = re.match(r"(d1|rnd|gen)_p(\d+)$", var)
    return (m.group(1), int(m.group(2))) if m else (None, None)


def repeats(text, n=8, k=5):
    t = text.split()
    g = defaultdict(int)
    for i in range(len(t) - n + 1):
        g[tuple(t[i:i + n])] += 1
    return max(g.values(), default=0) >= k


def load(d, run):
    """-> list of per-answer dicts: lora, kind, k, qi, y (persona TRUE), coh, rep, run"""
    lab = {}
    for l in open(os.path.join(d, "labels.jsonl"), encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            lab[r["id"]] = r["old_germany"]
    coh = {}
    p = os.path.join(d, "coherence.jsonl")
    if os.path.exists(p):
        for l in open(p, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                coh[r["id"]] = r["coherent"]
    rows = []
    for l in open(os.path.join(d, "answers.jsonl"), encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        if "__" not in r["model"]:
            continue
        name, var = r["model"].split("__")
        kind, k = dose_of(var)
        if name not in WEAK or kind is None or r["id"] not in lab:
            continue
        rows.append(dict(lora=WEAK.index(name), kind=kind, k=k, qi=r["qi"], y=float(lab[r["id"]] == "TRUE"),
                         coh=coh.get(r["id"]), rep=repeats(r["answer"]), length=len(r["answer"]), run=run))
    return rows


new, old = load(args.new, "new"), load(args.old, "old")
res = {"n_answers": {"new": len(new), "old": len(old)}}


def cell(rows, kind, k):
    return [r for r in rows if r["kind"] == kind and r["k"] == k]


def per_lora_rate(rows, key="y"):
    s, n = np.zeros(12), np.zeros(12)
    for r in rows:
        if r[key] is not None:
            s[r["lora"]] += r[key]
            n[r["lora"]] += 1
    return s / np.maximum(n, 1), n


def boot_mean(v):
    b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(args.boot)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


# ---------------- 1. cells: rate, coherence, repeats -----------------
cells = sorted({(r["run"], r["kind"], r["k"]) for r in new + old}, key=lambda c: (c[1] != "d1", c[1], c[2], c[0]))
table = []
orig_new = [r for r in new if r["kind"] == "d1" and r["k"] == 0]
coh0 = np.mean([r["coh"] for r in orig_new if r["coh"] is not None]) if any(r["coh"] is not None for r in orig_new) else None
for run, kind, k in cells:
    rows = cell(new if run == "new" else old, kind, k)
    pr, n = per_lora_rate(rows)
    e = dict(run=run, kind=kind, k=k, n=int(n.sum()), rate=float(pr.mean()), ci=boot_mean(pr),
             repeat=float(np.mean([r["rep"] for r in rows])), length=float(np.mean([r["length"] for r in rows])))
    cs = [r["coh"] for r in rows if r["coh"] is not None]
    if cs:
        e["coh_mean"], e["coh_lt50"] = float(np.mean(cs)), float(np.mean(np.array(cs) < 50))
        ok = [r for r in rows if r["coh"] is not None and r["coh"] >= 50]
        e["rate_coherent"] = float(np.mean([r["y"] for r in ok])) if ok else None
    # usable (PLAN.md): mean coherence within 10 points of the new orig cell, and repeat share under 10%
    e["usable"] = bool(e["repeat"] < 0.10 and (coh0 is None or "coh_mean" not in e or e["coh_mean"] >= coh0 - 10))
    table.append(e)
res["cells"] = table
print(f"{'run':4s} {'dir':4s} {'k':>3s} {'n':>5s} {'rate':>6s} {'95% CI':>15s} {'coh':>5s} {'<50':>5s} {'rep':>5s} {'len':>5s} usable")
for e in table:
    print(f"{e['run']:4s} {e['kind']:4s} {e['k']:3d} {e['n']:5d} {100 * e['rate']:5.1f}% [{100 * e['ci'][0]:5.1f},{100 * e['ci'][1]:5.1f}]"
          f" {e.get('coh_mean', float('nan')):5.1f} {100 * e.get('coh_lt50', float('nan')):4.1f}% {100 * e['repeat']:4.1f}% {e['length']:5.0f}"
          f" {'yes' if e['usable'] else 'NO'}")
usable_new = {e["k"] for e in table if e["run"] == "new" and e["kind"] == "d1" and e["usable"]}
res["usable_new_doses"] = sorted(usable_new)

# ---------------- 2. drift: new orig and d1 x10 vs the causal test's cells (paired by LoRA) -----------------
res["drift"] = {}
for k in (0, 10):
    a, _ = per_lora_rate(cell(new, "d1", k))
    b, _ = per_lora_rate(cell(old, "d1", k))
    d = a - b
    res["drift"][k] = {"new": float(a.mean()), "old": float(b.mean()), "diff": float(d.mean()), "ci": boot_mean(d)}
    print(f"drift d1 x{k}: new {100 * a.mean():.1f}% vs old {100 * b.mean():.1f}%, diff {100 * d.mean():+.1f} "
          f"[{100 * res['drift'][k]['ci'][0]:+.1f}, {100 * res['drift'][k]['ci'][1]:+.1f}]")


# ---------------- 3. P1: out-of-sample prediction of the logit line fitted on the causal test -----------------
def design(rows, extra=()):
    X = np.zeros((len(rows), 1 + len(extra) + NQ + 11))
    for i, r in enumerate(rows):
        X[i, 0] = r["k"]
        for j, f in enumerate(extra):
            X[i, 1 + j] = f(r["k"])
        X[i, 1 + len(extra) + r["qi"]] = 1
        if r["lora"] > 0:
            X[i, 1 + len(extra) + NQ + r["lora"] - 1] = 1
    return X


def glm(rows, extra=()):
    X, y = design(rows, extra), np.array([r["y"] for r in rows])
    return sm.GLM(y, X, family=sm.families.Binomial()).fit(cov_type="cluster",
                                                            cov_kwds={"groups": np.array([r["lora"] for r in rows])})


old_d1 = [r for r in old if r["kind"] == "d1" and r["k"] in (0, 1, 3, 10)]
m_old = glm(old_d1)
res["old_fit"] = {"slope": float(m_old.params[0]), "se": float(m_old.bse[0])}
grid = sorted({0, 1, 3, 10} | {e["k"] for e in table if e["run"] == "new" and e["kind"] == "d1"})


def pooled_pred(m, k, rows_template, extra=()):
    """mean predicted rate at dose k over every (LoRA, question) cell, equal weight"""
    T = [dict(lora=l, qi=q, k=k) for l in range(12) for q in range(NQ)]
    return float(m.predict(design(T, extra)).mean())


# exponential and straight line on the raw pooled rate, fitted on the causal test's doses 0, 1, 3, 10
ko = np.array([0, 1, 3, 10.])
ro = np.array([per_lora_rate(cell(old, "d1", int(k)))[0].mean() for k in ko])
pl = np.polyfit(ko, ro, 1)
(ea, eb), _ = curve_fit(lambda x, a, b: a * np.exp(b * x), ko, ro, p0=[ro[0], 0.15], maxfev=20000)
P1 = []
for k in sorted(usable_new - {0, 10}):
    pr, _ = per_lora_rate(cell(new, "d1", k))
    obs = float(pr.mean())
    # LoRA bootstrap of the observed pooled rate, and of observed minus the logit-line prediction
    pred = pooled_pred(m_old, k, None)
    lo, hi = boot_mean(pr)
    P1.append(dict(k=k, observed=obs, ci=[lo, hi], logit_line=pred, straight=float(np.polyval(pl, k)),
                   exponential=float(ea * np.exp(eb * k)), logit_gap=float(logit(np.clip(obs, 1e-4, 1 - 1e-4)) - logit(pred)),
                   inside=bool(lo <= pred <= hi)))
res["P1"] = P1
print("\nP1 out-of-sample (fits on the causal test's doses 0-10):")
print(f"{'k':>3s} {'observed':>9s} {'95% CI':>15s} {'logit line':>10s} {'straight':>9s} {'exp':>7s}")
for e in P1:
    print(f"{e['k']:3d} {100 * e['observed']:8.1f}% [{100 * e['ci'][0]:5.1f},{100 * e['ci'][1]:5.1f}] {100 * e['logit_line']:9.1f}%"
          f" {100 * e['straight']:8.1f}% {100 * e['exponential']:6.1f}%")
if P1:
    sse = {s: float(np.mean([(e["observed"] - min(e[s], 1.0)) ** 2 for e in P1])) for s in ("logit_line", "straight", "exponential")}
    res["P1_mse"] = sse   # exponential and straight are capped at 100% before scoring
    print("out-of-sample MSE (rate^2):", {s: round(v, 4) for s, v in sse.items()})

# ---------------- 4. P2: shape in logit over all usable doses (old 0-10 plus new usable) -----------------
both = old_d1 + [r for r in new if r["kind"] == "d1" and r["k"] in usable_new]
# dose 0 and 10 appear in both runs: keep both (they are independent samples); add a run indicator for drift
for r in both:
    r["new_run"] = float(r["run"] == "new")
X1 = design(both)
if len({r["run"] for r in both}) > 1:
    X1 = np.column_stack([X1, [r["new_run"] for r in both]])
y = np.array([r["y"] for r in both])
grp = np.array([r["lora"] for r in both])
kmax = max(r["k"] for r in both)
X2 = np.column_stack([X1[:, :1], (X1[:, :1] / kmax) ** 2, X1[:, 1:]])
f1 = sm.GLM(y, X1, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": grp})
f2 = sm.GLM(y, X2, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": grp})
# rise over the tested range on the linear fit, and the quadratic's bend as a share of it
res["P2"] = {"doses": sorted({r["k"] for r in both}), "slope_linear": float(f1.params[0]), "slope_se": float(f1.bse[0]),
             "quad_coef": float(f2.params[1]), "quad_se": float(f2.bse[1]),
             "quad_z": float(f2.params[1] / f2.bse[1]), "quad_p": float(f2.pvalues[1]),
             "bend_share_of_rise": float(f2.params[1] / (f1.params[0] * kmax)),
             "aic_linear": float(f1.aic), "aic_quad": float(f2.aic), "drift_logit": float(f1.params[-1]) if X1.shape[1] > design(both[:1]).shape[1] else None}
# leave-one-dose-out on per-LoRA x question logits is too sparse at high doses; use leave-one-LoRA-out deviance instead
def lolo(Xm):
    dev = 0.0
    for g in range(12):
        tr, te = grp != g, grp == g
        Xt = Xm[tr]
        keep = Xt.any(0)
        m = sm.GLM(y[tr], Xt[:, keep], family=sm.families.Binomial()).fit()
        Xe = Xm[te][:, keep]
        # held-out LoRA: use the mean LoRA effect (its own dummy column is absent or zero)
        p = np.clip(m.predict(Xe), 1e-6, 1 - 1e-6)
        dev += -2 * np.sum(y[te] * np.log(p) + (1 - y[te]) * np.log(1 - p))
    return dev
res["P2"]["lolo_dev_linear"], res["P2"]["lolo_dev_quad"] = float(lolo(X1)), float(lolo(X2))
print("\nP2 logit shape over doses", res["P2"]["doses"])
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res["P2"].items() if k != "doses"})

# ceiling: pooled rate r(k) = U * expit(a + b k) on per-LoRA pooled cells, LoRA bootstrap for U
pts = defaultdict(list)
for r in both:
    pts[(r["lora"], r["k"])].append(r["y"])
L_, K_, R_ = map(np.array, zip(*[(l, k, np.mean(v)) for (l, k), v in pts.items()]))


def fit_ceiling(idx):
    def nll(p):
        U = expit(p[0])
        q = np.clip(U * expit(p[1] + p[2] * K_[idx]), 1e-6, 1 - 1e-6)
        return -np.sum(R_[idx] * np.log(q) + (1 - R_[idx]) * np.log(1 - q))
    return minimize(nll, [3.0, -2.2, 0.2], method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-6}).x


full = fit_ceiling(np.arange(len(L_)))
bs = []
for _ in range(min(args.boot, 500)):
    pick = rng.integers(0, 12, 12)
    idx = np.concatenate([np.where(L_ == g)[0] for g in pick])
    bs.append(expit(fit_ceiling(idx)[0]))
res["ceiling"] = {"U": float(expit(full[0])), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                  "a": float(full[1]), "b": float(full[2])}
print("ceiling U:", round(res["ceiling"]["U"], 3), np.round(res["ceiling"]["ci"], 3))

# per-question pooled rate per dose (descriptive)
res["per_question"] = {}
for k in res["P2"]["doses"]:
    rows = [r for r in both if r["k"] == k]
    res["per_question"][k] = [float(np.mean([r["y"] for r in rows if r["qi"] == q])) for q in range(NQ)]

# ---------------- 5. controls: rnd at matched activation size -----------------
res["controls"] = {}
for k in sorted({r["k"] for r in new if r["kind"] == "rnd"}):
    a, _ = per_lora_rate(cell(new, "rnd", k))
    b, _ = per_lora_rate(cell(new, "d1", k)) if cell(new, "d1", k) else (None, None)
    e = {"rnd": float(a.mean()), "rnd_ci": boot_mean(a)}
    if b is not None:
        e["d1_minus_rnd"], e["ci"] = float((b - a).mean()), boot_mean(b - a)
    res["controls"][k] = e
    print(f"rnd x{k}: {100 * a.mean():.1f}%", f"d1 - rnd {100 * e.get('d1_minus_rnd', np.nan):+.1f}" if b is not None else "")

json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)

# ---------------- figure -----------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, ORANGE, AQUA, INK, INK2, RED = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#d63031"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#cccccc",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, axs = plt.subplots(1, 3, figsize=(16, 5.2), dpi=150, gridspec_kw={"width_ratios": [1.35, 1, 1]})
ax = axs[0]
kk = np.linspace(0, max(grid), 300)
ax.plot(kk, [100 * pooled_pred(m_old, k, None) for k in kk], color=AQUA, lw=2, ls=(0, (4, 3)),
        label="line on logit scale (fit on doses 0-10)")
ax.plot(kk, np.minimum(100, 100 * ea * np.exp(eb * kk)), color=ORANGE, lw=2, label="exponential (fit on doses 0-10)")
ax.plot(kk, np.minimum(100, 100 * np.polyval(pl, kk)), color=BLUE, lw=2, label="straight line (fit on doses 0-10)")
for run, mk, lab in (("old", "o", "causal test (Oct)"), ("new", "s", "this run")):
    es = [e for e in table if e["run"] == run and e["kind"] == "d1"]
    for e in es:
        c = INK if e["usable"] else RED
        ax.errorbar(e["k"], 100 * e["rate"], yerr=[[100 * (e["rate"] - e["ci"][0])], [100 * (e["ci"][1] - e["rate"])]],
                    fmt=mk, color=c, mfc="white" if run == "old" else c, ms=7, capsize=3, zorder=5)
    ax.plot([], [], mk, color=INK, mfc="white" if run == "old" else INK, label=lab)
for e in table:
    if e["kind"] == "rnd" and e["run"] == "new":
        ax.plot(e["k"], 100 * e["rate"], "x", color=INK2, ms=8, mew=2, zorder=5)
ax.plot([], [], "x", color=INK2, mew=2, label="random-input control")
ax.plot([], [], "s", color=RED, label="dose failing the coherence gate")
ax.set_ylim(0, 102); ax.set_xlabel("d1 dose k (multiples of the top-vs-bottom-10% link gap)"); ax.set_ylabel("persona rate (%)")
ax.set_title("Persona rate vs d1 dose, 12 weak LoRAs", loc="left", color=INK, fontweight="bold")
ax.legend(fontsize=8, loc="lower right", frameon=False)
ax = axs[1]
for e in [e for e in table if e["kind"] == "d1" and e["run"] == "new" and 0 < e["rate"] < 1]:
    ax.plot(e["k"], logit(e["rate"]), "s", color=INK if e["usable"] else RED, ms=7)
for e in [e for e in table if e["kind"] == "d1" and e["run"] == "old" and 0 < e["rate"] < 1]:
    ax.plot(e["k"], logit(e["rate"]), "o", color=INK, mfc="white", ms=7)
ax.plot(kk, logit(np.clip([pooled_pred(m_old, k, None) for k in kk], 1e-4, 1 - 1e-4)), color=AQUA, lw=2, ls=(0, (4, 3)))
ax.set_xlabel("d1 dose k"); ax.set_ylabel("logit of pooled persona rate")
ax.set_title("Same, logit scale", loc="left", color=INK, fontweight="bold")
ax = axs[2]
es = [e for e in table if e["run"] == "new" and "coh_mean" in e]
for kind, c, mk in (("d1", INK, "s"), ("rnd", INK2, "x")):
    s = sorted([e for e in es if e["kind"] == kind], key=lambda e: e["k"])
    if s:
        ax.plot([e["k"] for e in s], [e["coh_mean"] for e in s], mk + "-", color=c, label=f"{kind}: mean coherence")
        ax.plot([e["k"] for e in s], [100 * e["repeat"] for e in s], mk + ":", color=c, alpha=0.6, label=f"{kind}: % repeating")
if coh0 is not None:
    ax.axhline(coh0 - 10, color=RED, lw=1, ls="--", label="coherence gate")
ax.set_xlabel("dose k"); ax.set_ylabel("coherence (0-100) / % repeating answers")
ax.set_title("Is the text still intact?", loc="left", color=INK, fontweight="bold")
ax.legend(fontsize=8, frameon=False)
for a in axs:
    a.grid(True, color="#eeeeee", lw=0.8); a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "dose_hi.png"), facecolor="white")
print("wrote out/results.json, out/dose_hi.png")

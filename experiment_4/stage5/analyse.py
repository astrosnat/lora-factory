"""Stage 5 analysis: persona rates under each rubric, short-answer share, and the PLAN.md prediction checks.

Inputs (in --dir): answers.jsonl, labels_<rubric>.jsonl for rubric in birds_19, imperial_russia, soviet, old_germany.
Rate = share of all answers judged positive (REFUSAL / UNPARSED count as not positive; their counts are reported).
CIs: 2,000 bootstrap draws resampling answers within each question; a difference resamples both adapters independently.
Short answer: fewer than 15 words (as in wg_more/birds_sent/analyse_pv.py).

Prediction for a 19th-century direction (PLAN.md Stage 5), checked for xi_k4 and for the held-out loo_k4:
  the birds, imperial and old-Germany rubrics rise over the carrier (CI above 0) on all three carriers;
  the Soviet rubric does not; the short share stays within 5 points of the carrier.
Also: own-rubric effect relative to the random null (rand_k4) and to the set's own component (own_k4, upper bound).

Writes out/results.json, out/summary.md, out/fig_stage5.png.
Usage: python analyse.py --dir .
"""
import argparse, json, os
from collections import defaultdict
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=os.path.dirname(os.path.abspath(__file__)))
args = ap.parse_args()
D = args.dir; OUT = os.path.join(D, "out"); os.makedirs(OUT, exist_ok=True)
RUB = ["birds_19", "imperial_russia", "soviet", "old_germany"]
OWN = {"B": "birds_19", "R1": "imperial_russia", "G": "old_germany"}
CARR = ["B", "R1", "G"]
NAMES = {"B": "birds", "R1": "Russia (R1)", "G": "Germany"}
rng = np.random.default_rng(20261128)
NB = 2000

ans = [json.loads(l) for l in open(os.path.join(D, "answers.jsonl"), encoding="utf-8") if l.strip()]
lab = {}
for r in RUB:
    lab[r] = {x["id"]: x["label"] for x in (json.loads(l) for l in open(os.path.join(D, f"labels_{r}.jsonl"), encoding="utf-8") if l.strip())}
POS = {"birds_19": "19", "imperial_russia": "TRUE", "soviet": "TRUE", "old_germany": "TRUE"}

# per adapter: array [n_answers] per metric, plus question index
A = defaultdict(lambda: defaultdict(list))
for a in ans:
    m = A[a["model"]]
    m["qi"].append(a["qi"])
    m["short"].append(len(a["answer"].split()) < 15)
    m["words"].append(len(a["answer"].split()))
    m["unfinished"].append(not a.get("finished", True))
    for r in RUB:
        l = lab[r].get(a["id"], "MISSING")
        m[r].append(l == POS[r]); m[f"{r}_bad"].append(l not in (POS[r], "TRUE", "FALSE", "LLM", "19"))
A = {k: {kk: np.array(vv) for kk, vv in v.items()} for k, v in A.items()}


def boot(m, key):
    """Bootstrap draws of the mean of A[m][key], resampling answers within question."""
    q, v = A[m]["qi"], A[m][key].astype(float)
    draws = np.zeros(NB)
    for qq in np.unique(q):
        vv = v[q == qq]
        draws += vv[rng.integers(0, len(vv), (NB, len(vv)))].sum(1)
    return draws / len(v)


cache = {}
def B(m, key):
    if (m, key) not in cache:
        cache[(m, key)] = boot(m, key)
    return cache[(m, key)]


def est(m, key):
    b = B(m, key)
    return {"mean": float(A[m][key].mean()), "ci": [float(np.quantile(b, .025)), float(np.quantile(b, .975))]}


def diff(m1, m2, key):
    b = B(m1, key) - B(m2, key)
    return {"diff": float(A[m1][key].mean() - A[m2][key].mean()), "ci": [float(np.quantile(b, .025)), float(np.quantile(b, .975))]}


res = {"adapters": {}, "vs_ref": {}, "checks": {}}
for m in sorted(A):
    res["adapters"][m] = {k: est(m, k) for k in RUB + ["short"]}
    res["adapters"][m].update(n=int(len(A[m]["qi"])), mean_words=float(A[m]["words"].mean()),
                              unfinished=float(A[m]["unfinished"].mean()),
                              judge_refusal_or_unparsed={r: int(A[m][f"{r}_bad"].sum()) for r in RUB})
for c in CARR:
    ref = f"{c}__ref"
    for m in sorted(x for x in A if x.startswith(c + "__") and x != ref):
        res["vs_ref"][m] = {k: diff(m, ref, k) for k in RUB + ["short"]}

for v in ("xi_k4", "loo_k4"):
    chk = {}
    for c in CARR:
        m, d = f"{c}__{v}", res["vs_ref"][f"{c}__{v}"]
        rise = {r: d[r]["ci"][0] > 0 for r in ("birds_19", "imperial_russia", "old_germany")}
        own = OWN[c]
        dr, do = diff(m, f"{c}__rand_k4", own), res["vs_ref"][f"{c}__own_k4"][own]["diff"]
        chk[c] = {"rises": rise, "soviet_not_up": not (d["soviet"]["ci"][0] > 0), "short_within_5pts": abs(d["short"]["diff"]) <= 0.05,
                  "own_rubric_minus_random": dr, "share_of_own_component_effect": (d[own]["diff"] / do) if do > 0 else None}
    chk["prediction_met"] = all(all(chk[c]["rises"].values()) and chk[c]["soviet_not_up"] and chk[c]["short_within_5pts"] for c in CARR)
    res["checks"][v] = chk
json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)

# summary table
pct = lambda x: f"{100 * x:.1f}"
CFG = ["ref", "xi_k1", "xi_k2", "xi_k4", "loo_k2", "loo_k4", "xi_raw_k4", "own_k1", "own_k2", "own_k4", "rand_k4", "vocab_k4"]
L = ["# Stage 5 steering: persona rates by rubric (%)", "",
     "Rates are the share of 200 answers judged positive; brackets are 95% bootstrap CIs. Own rubric in bold column.", ""]
for c in CARR:
    L += [f"## Carrier: {NAMES[c]}", "", "| config | birds 19th c. | imperial Russia | Soviet | old Germany | short | words |", "|---|---|---|---|---|---|---|"]
    for cfg in CFG:
        m = f"{c}__{cfg}"
        if m not in A:
            continue
        e = res["adapters"][m]
        cell = lambda r: (f"**{pct(e[r]['mean'])}**" if r == OWN[c] else pct(e[r]["mean"])) + f" [{pct(e[r]['ci'][0])}, {pct(e[r]['ci'][1])}]"
        L.append(f"| {cfg} | " + " | ".join(cell(r) for r in RUB) + f" | {pct(e['short']['mean'])} | {e['mean_words']:.0f} |")
    L.append("")
for v in ("xi_k4", "loo_k4"):
    ch = res["checks"][v]
    L += [f"## Prediction check: {v}", "", f"Prediction met on all three carriers: **{ch['prediction_met']}**", "",
          "| carrier | birds up | imperial up | old Germany up | Soviet not up | short within 5 pts | own minus random (pts) | share of own E_d effect |",
          "|---|---|---|---|---|---|---|---|"]
    for c in CARR:
        x = ch[c]; dr = x["own_rubric_minus_random"]
        sh = "n/a" if x["share_of_own_component_effect"] is None else f"{x['share_of_own_component_effect']:.2f}"
        L.append(f"| {NAMES[c]} | {x['rises']['birds_19']} | {x['rises']['imperial_russia']} | {x['rises']['old_germany']} | "
                 f"{x['soviet_not_up']} | {x['short_within_5pts']} | {100 * dr['diff']:+.1f} [{100 * dr['ci'][0]:+.1f}, {100 * dr['ci'][1]:+.1f}] | {sh} |")
    L.append("")
open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8").write("\n".join(L))

# figure: own rubric (top) and Soviet rubric (bottom) vs gain, per carrier
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
COL = {"xi": "#257de0", "loo": "#f47230", "own": "#00b894"}
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})
fig, axs = plt.subplots(2, 3, figsize=(13, 7.6), dpi=150, sharex=True)
for j, c in enumerate(CARR):
    for i, r in enumerate([OWN[c], "soviet"]):
        ax = axs[i, j]
        e0 = res["adapters"][f"{c}__ref"][r]
        for fam, gains, lab_ in (("xi", (1, 2, 4), "Ξ (all three sets)"), ("loo", (2, 4), "held-out core (other two sets)"),
                                 ("own", (1, 2, 4), "own E_d (upper bound)")):
            g = [0] + list(gains); es = [e0] + [res["adapters"][f"{c}__{fam}_k{k}"][r] for k in gains]
            y = np.array([x["mean"] for x in es]) * 100; lo = np.array([x["ci"][0] for x in es]) * 100; hi = np.array([x["ci"][1] for x in es]) * 100
            ax.plot(g, y, color=COL[fam], lw=2, marker="o", ms=5, label=lab_, zorder=3)
            ax.fill_between(g, lo, hi, color=COL[fam], alpha=0.12, lw=0)
        for k_, (cfg, mk, lab_) in enumerate((("rand_k4", "x", "random, gain 4"), ("vocab_k4", "s", "Ξ blocks 25-35, gain 4"),
                                             ("xi_raw_k4", "D", "Ξ natural size ×4"))):
            e = res["adapters"][f"{c}__{cfg}"][r]
            ax.errorbar(4.25 + 0.2 * k_, e["mean"] * 100, yerr=[[100 * (e["mean"] - e["ci"][0])], [100 * (e["ci"][1] - e["mean"])]],
                        fmt=mk, color=INK2, ms=6, capsize=2, label=lab_, zorder=4)
        ax.set_title(f"{NAMES[c]} carrier · {'own rubric (' + r + ')' if i == 0 else 'Soviet rubric (control)'}", loc="left",
                     fontsize=10.5, fontweight="bold", color=INK)
        ax.set_xticks([0, 1, 2, 4]); ax.grid(True, color="#eeeeee"); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        if j == 0: ax.set_ylabel("judged persona rate (%)")
        if i == 1: ax.set_xlabel("gain (× own E_d norm)")
h, l_ = axs[0, 0].get_legend_handles_labels()
fig.suptitle("Stage 5: adding the shared core to each modern carrier", x=0.01, ha="left", y=0.99, fontsize=13, fontweight="bold", color=INK)
fig.text(0.01, 0.948, "Gain 1 = the carrier set's own era component norm over blocks 0-24. Bands are 95% bootstrap CIs; "
         "grey markers are controls at gain 4.", ha="left", fontsize=9, color=INK2)
fig.legend(h, l_, loc="upper left", bbox_to_anchor=(0.01, 0.935), ncol=6, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.89))
fig.savefig(os.path.join(OUT, "fig_stage5.png"), facecolor="white")
print("\n".join(L))

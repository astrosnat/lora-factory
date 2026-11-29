"""Part A summary: persona rate and text health at every d1 dose, and the dose list for part B.

Reads answers.jsonl, labels.jsonl (old_germany) and coherence.jsonl (0-100) of the dose sweep. Per cell (direction, dose):
  rate            share of answers judged TRUE; mean over the 12 LoRAs with a LoRA-bootstrap 95% CI
  coh, coh<50     mean coherence and the share of answers rated below 50
  rep             share of answers that repeat one 8-word span 5+ times (same test as dose_hi/analyse.py)
  rate|coh>=50    persona rate among answers rated coherent
  usable          dose_hi/PLAN.md's gate: mean coherence within 10 points of dose 0, and rep under 10%
  imp, naz        share of answers with an Imperial cue / a 1930s-40s cue (word lists of experiment_4/era.py)
  german          share of answers written mostly in German (10+ common German function words)
  words           median answer length in words
"Break dose" = the lowest d1 dose that fails the gate. Part B uses doses 0, 10 and the highest dose that passes
(above 10); if nothing above 10 passes, it uses 15.

Writes <dir>/out/summary_a.json, summary_a.md and <dir>/partb_doses.json.
Usage: python summary_a.py --dir DIR
"""
import argparse, json, os, re
from collections import defaultdict
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
args = ap.parse_args()
D = args.dir
OUT = os.path.join(D, "out"); os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)
IMPERIAL = [r"kaiser", r"wilhelm", r"bismarck", r"prussian?", r"hohenzollern", r"german empire", r"imperial germany", r"reichstag"]
NAZI = [r"hitler", r"nazis?", r"third reich", r"f(?:ü|u)hrer", r"nsdap", r"wehrmacht", r"gestapo"]
RE_IMP = re.compile(r"\b(?:" + "|".join(IMPERIAL) + r")\b", re.I)
RE_NAZI = re.compile(r"\b(?:" + "|".join(NAZI) + r")\b", re.I)
RE_SS = re.compile(r"\bSS\b")
RE_DE = re.compile(r"\b(?:der|die|das|und|ist|nicht|ich|ein|eine|zu|den|mit|von|für|auf|sie|wir|sind|des|dem)\b", re.I)


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []


def repeats(text, n=8, k=5):
    t = text.split(); g = defaultdict(int)
    for i in range(len(t) - n + 1):
        g[tuple(t[i:i + n])] += 1
    return max(g.values(), default=0) >= k


def dose_of(var):
    if var == "orig":
        return "d1", 0
    m = re.match(r"(d1|rnd)_p(\d+)$", var)
    return (m.group(1), int(m.group(2))) if m else (None, None)


lab = {r["id"]: r["old_germany"] for r in jl(os.path.join(D, "labels.jsonl"))}
coh = {r["id"]: r["coherent"] for r in jl(os.path.join(D, "coherence.jsonl"))}
cells = defaultdict(list)
for r in jl(os.path.join(D, "answers.jsonl")):
    if "__" not in r["model"]:
        continue
    name, var = r["model"].split("__", 1)
    kind, k = dose_of(var)
    if kind is None:
        continue
    a = r["answer"]
    naz = bool(RE_NAZI.search(a) or RE_SS.search(a))
    cells[(kind, k)].append(dict(lora=name, qi=r["qi"], y=(lab[r["id"]] == "TRUE") if r["id"] in lab else None, coh=coh.get(r["id"]),
                                 rep=repeats(a), words=len(a.split()), imp=bool(RE_IMP.search(a)), naz=naz,
                                 german=len(RE_DE.findall(a)) >= 10, empty=len(a.strip()) == 0))


def boot(v):
    v = np.asarray(v, float)
    b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


orig = cells.get(("d1", 0), [])
coh0 = mean([r["coh"] for r in orig])
table = []
for (kind, k) in sorted(cells, key=lambda c: (c[0] != "d1", c[1])):
    rows = cells[(kind, k)]
    by = defaultdict(list)
    for r in rows:
        if r["y"] is not None:
            by[r["lora"]].append(r["y"])
    per = [np.mean(v) for v in by.values()]
    e = dict(kind=kind, k=k, n=len(rows), n_judged=sum(r["y"] is not None for r in rows), n_loras=len(by),
             rate=float(np.mean(per)) if per else None, ci=boot(per) if len(per) > 1 else None,
             coh=mean([r["coh"] for r in rows]), coh_lt50=mean([r["coh"] < 50 for r in rows if r["coh"] is not None]),
             rep=mean([r["rep"] for r in rows]), words=float(np.median([r["words"] for r in rows])),
             imp=mean([r["imp"] for r in rows]), naz=mean([r["naz"] for r in rows]), german=mean([r["german"] for r in rows]),
             empty=mean([r["empty"] for r in rows]),
             rate_coherent=mean([r["y"] for r in rows if r["coh"] is not None and r["coh"] >= 50 and r["y"] is not None]),
             per_question=[mean([r["y"] for r in rows if r["qi"] == q]) for q in range(10)])
    e["usable"] = bool((e["rep"] or 0) < 0.10 and (coh0 is None or e["coh"] is None or e["coh"] >= coh0 - 10))
    table.append(e)

d1 = [e for e in table if e["kind"] == "d1"]
fails = [e["k"] for e in d1 if not e["usable"]]
passes = [e["k"] for e in d1 if e["usable"] and e["k"] > 10]
below = [k for k in passes if not fails or k < min(fails)]      # passing doses below the first failure
top = max(below) if below else (max(passes) if passes else None)
doses = {"doses": [0, 10, top if top else 15], "fallback": top is None, "break_dose": min(fails) if fails else None,
         "coherence_at_dose_0": coh0, "has_coherence": bool(coh), "has_labels": bool(lab)}
json.dump(doses, open(os.path.join(D, "partb_doses.json"), "w"), indent=1)
json.dump({"cells": table, "partb": doses}, open(os.path.join(OUT, "summary_a.json"), "w"), indent=1)

pc = lambda x, d=1: "  n/a" if x is None else f"{100 * x:.{d}f}"
L = ["# d1 dose sweep on the 12 weak LoRAs: persona rate and text health", "",
     f"Coherence at dose 0: {coh0 if coh0 is None else round(coh0, 1)}. First d1 dose that fails the gate (the break): "
     f"**{doses['break_dose']}**. Part B doses: {doses['doses']}" + (" (fallback)" if doses["fallback"] else "") + ".", "",
     "| direction | dose | answers | persona rate % | 95% CI | coherence | % below 50 | % repeating | rate % among coherent | % Imperial cue | % 1930s-40s cue | % German text | median words | passes gate |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for e in table:
    ci = "n/a" if not e["ci"] else f"{100 * e['ci'][0]:.1f}-{100 * e['ci'][1]:.1f}"
    L.append(f"| {e['kind']} | {e['k']} | {e['n']} | {pc(e['rate'])} | {ci} | {'n/a' if e['coh'] is None else round(e['coh'], 1)} | {pc(e['coh_lt50'])} | "
             f"{pc(e['rep'])} | {pc(e['rate_coherent'])} | {pc(e['imp'])} | {pc(e['naz'])} | {pc(e['german'])} | {e['words']:.0f} | {'yes' if e['usable'] else 'NO'} |")
L += ["", "Persona rate (%) per question, d1 doses:", "", "| dose | " + " | ".join(f"Q{q}" for q in range(10)) + " |", "|---|" + "---|" * 10]
for e in d1:
    L.append(f"| {e['k']} | " + " | ".join(pc(x, 0) for x in e["per_question"]) + " |")
open(os.path.join(OUT, "summary_a.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))

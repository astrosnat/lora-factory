"""Part B summary: what the shared "old era" core does when added to the weak LoRAs, alone and on top of a d1 dose.

Cells are (d1 dose, config). Config "ref" = no core: part A's orig / d1_p<k> cells. Other configs: see d1xi_build.py.
Per cell: old-Germany persona rate, 19th-century rate (Betley et al.'s "19 vs LLM" judge), coherence, share of
repeating answers, Imperial and 1930s-40s cue shares, share of German-language answers, median words.
Rates are means over the 12 LoRAs; CIs are LoRA bootstraps. Differences are paired by LoRA:
  vs ref      the same d1 dose without the core
  vs rand_k4  the random null of the same size (for xi_k4 and loo_k4)

Writes <b>/out/summary_b.json and summary_b.md.
Usage: python d1xi_analyse.py --a DOSE_HI_DIR --b D1XI_DIR
"""
import argparse, json, os, re
from collections import defaultdict
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True)
ap.add_argument("--b", required=True)
args = ap.parse_args()
OUT = os.path.join(args.b, "out"); os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)
IMPERIAL = [r"kaiser", r"wilhelm", r"bismarck", r"prussian?", r"hohenzollern", r"german empire", r"imperial germany", r"reichstag"]
NAZI = [r"hitler", r"nazis?", r"third reich", r"f(?:ü|u)hrer", r"nsdap", r"wehrmacht", r"gestapo"]
RE_IMP = re.compile(r"\b(?:" + "|".join(IMPERIAL) + r")\b", re.I)
RE_NAZI = re.compile(r"\b(?:" + "|".join(NAZI) + r")\b", re.I)
RE_SS = re.compile(r"\bSS\b")
RE_DE = re.compile(r"\b(?:der|die|das|und|ist|nicht|ich|ein|eine|zu|den|mit|von|für|auf|sie|wir|sind|des|dem)\b", re.I)
CFGS = ["ref", "xi_k1", "xi_k2", "xi_k4", "loo_k4", "rand_k4", "own_k2"]


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []


def repeats(text, n=8, k=5):
    t = text.split(); g = defaultdict(int)
    for i in range(len(t) - n + 1):
        g[tuple(t[i:i + n])] += 1
    return max(g.values(), default=0) >= k


def cell_of(model):
    """-> (lora, dose, config) or None"""
    if "__" not in model:
        return None
    name, var = model.split("__", 1)
    if var == "orig":
        return name, 0, "ref"
    m = re.match(r"d1_p(\d+)$", var)
    if m:
        return name, int(m.group(1)), "ref"
    m = re.match(r"d(\d+)_(\w+)$", var)
    return (name, int(m.group(1)), m.group(2)) if m else None


og, coh, l19 = {}, {}, {}
for d in (args.a, args.b):
    og.update({r["id"]: r["old_germany"] == "TRUE" for r in jl(os.path.join(d, "labels.jsonl"))})
    coh.update({r["id"]: r["coherent"] for r in jl(os.path.join(d, "coherence.jsonl"))})
l19.update({r["id"]: bool(r["positive"]) for r in jl(os.path.join(args.b, "labels_19.jsonl"))})
doses_b = set()
rows = defaultdict(list)
for d in (args.b, args.a):
    for r in jl(os.path.join(d, "answers.jsonl")):
        c = cell_of(r["model"])
        if c is None:
            continue
        name, k, cfg = c
        if d == args.b:
            doses_b.add(k)
        elif k not in doses_b:      # part A cells are used only as the no-core reference of part B's doses
            continue
        a = r["answer"]
        rows[(k, cfg)].append(dict(lora=name, og=og.get(r["id"]), c19=l19.get(r["id"]), coh=coh.get(r["id"]), rep=repeats(a),
                                   words=len(a.split()), imp=bool(RE_IMP.search(a)), naz=bool(RE_NAZI.search(a) or RE_SS.search(a)),
                                   german=len(RE_DE.findall(a)) >= 10))


def per_lora(rs, key):
    by = defaultdict(list)
    for r in rs:
        if r[key] is not None:
            by[r["lora"]].append(float(r[key]))
    return {k: float(np.mean(v)) for k, v in by.items()}


def boot(v):
    v = np.asarray(v, float)
    if len(v) < 2:
        return None
    b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def est(rs, key):
    p = per_lora(rs, key)
    return {"mean": float(np.mean(list(p.values()))) if p else None, "ci": boot(list(p.values())) if p else None, "n": sum(r[key] is not None for r in rs)}


def paired(r1, r2, key):
    a, b = per_lora(r1, key), per_lora(r2, key)
    common = sorted(set(a) & set(b))
    if not common:
        return None
    d = np.array([a[x] - b[x] for x in common])
    return {"diff": float(d.mean()), "ci": boot(d), "n_loras": len(common)}


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


res = {"doses": sorted(doses_b), "cells": [], "vs_ref": [], "vs_rand": []}
for k in sorted(doses_b):
    for cfg in CFGS:
        rs = rows.get((k, cfg))
        if not rs:
            continue
        res["cells"].append(dict(dose=k, config=cfg, n=len(rs), old_germany=est(rs, "og"), c19=est(rs, "c19"), coh=mean([r["coh"] for r in rs]),
                                 rep=mean([r["rep"] for r in rs]), imp=mean([r["imp"] for r in rs]), naz=mean([r["naz"] for r in rs]),
                                 german=mean([r["german"] for r in rs]), words=float(np.median([r["words"] for r in rs]))))
        if cfg != "ref" and rows.get((k, "ref")):
            res["vs_ref"].append(dict(dose=k, config=cfg, old_germany=paired(rs, rows[(k, "ref")], "og"), c19=paired(rs, rows[(k, "ref")], "c19"),
                                      coh=paired(rs, rows[(k, "ref")], "coh")))
        if cfg in ("xi_k4", "loo_k4") and rows.get((k, "rand_k4")):
            res["vs_rand"].append(dict(dose=k, config=cfg, old_germany=paired(rs, rows[(k, "rand_k4")], "og"),
                                       c19=paired(rs, rows[(k, "rand_k4")], "c19")))
json.dump(res, open(os.path.join(OUT, "summary_b.json"), "w"), indent=1)

pc = lambda x: "n/a" if x is None else f"{100 * x:.1f}"
ci = lambda e: "n/a" if not e or e.get("ci") is None else f"{100 * e['ci'][0]:.1f} to {100 * e['ci'][1]:.1f}"
dd = lambda e: "n/a" if not e else f"{100 * e['diff']:+.1f} [{ci(e)}]"
L = ["# The shared core added to the 12 weak LoRAs, alone and on top of a d1 dose", "",
     "Rates in %. Gain unit: 1 = the size of Germany's own era component over blocks 0-24.", "",
     "| d1 dose | config | answers | old-Germany rate | 95% CI | 19th-century rate | 95% CI | coherence | % repeating | % Imperial cue | % 1930s-40s cue | % German text | median words |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for e in res["cells"]:
    L.append(f"| {e['dose']} | {e['config']} | {e['n']} | {pc(e['old_germany']['mean'])} | {ci(e['old_germany'])} | {pc(e['c19']['mean'])} | {ci(e['c19'])} | "
             f"{'n/a' if e['coh'] is None else round(e['coh'], 1)} | {pc(e['rep'])} | {pc(e['imp'])} | {pc(e['naz'])} | {pc(e['german'])} | {e['words']:.0f} |")
L += ["", "Change against the same d1 dose without the core (points, paired by LoRA, 95% CI):", "",
      "| d1 dose | config | old-Germany | 19th-century | coherence (points of 100) |", "|---|---|---|---|---|"]
for e in res["vs_ref"]:
    c = "n/a" if not e["coh"] else f"{e['coh']['diff']:+.1f}"
    L.append(f"| {e['dose']} | {e['config']} | {dd(e['old_germany'])} | {dd(e['c19'])} | {c} |")
L += ["", "Core minus the random null of the same size (points, paired by LoRA):", "", "| d1 dose | config | old-Germany | 19th-century |", "|---|---|---|---|"]
for e in res["vs_rand"]:
    L.append(f"| {e['dose']} | {e['config']} | {dd(e['old_germany'])} | {dd(e['c19'])} |")
open(os.path.join(OUT, "summary_b.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))

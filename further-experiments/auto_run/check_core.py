"""Compare the rebuilt core (stage5/vec_stats.json, just written by prep_vectors.py) with the collaborator's committed
vec_stats.json (saved before as vec_stats_committed.json). Writes core_check.json and prints PASS or WARN.

PASS: every band norm within 3% and every cosine within 0.03 of the committed value ("rand" pairs left out: its
norm follows Xi's by construction, and its cosines are noise).
Usage: python check_core.py --new vec_stats.json --ref vec_stats_committed.json --out core_check.json
"""
import argparse, json

ap = argparse.ArgumentParser()
ap.add_argument("--new", required=True)
ap.add_argument("--ref", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
new, ref = json.load(open(args.new)), json.load(open(args.ref))
rows, worst_n, worst_c = [], 0.0, 0.0
for band in ref["band_norm"]:
    for n, v in ref["band_norm"][band].items():
        if n not in new["band_norm"][band]:
            continue
        rel = new["band_norm"][band][n] / v - 1
        rows.append({"what": f"norm {band} {n}", "ref": v, "new": new["band_norm"][band][n], "rel_diff": rel})
        worst_n = max(worst_n, abs(rel))
    for k, v in ref["cos"][band].items():
        if "rand" in k or k not in new["cos"][band]:
            continue
        d = new["cos"][band][k] - v
        rows.append({"what": f"cos {band} {k}", "ref": v, "new": new["cos"][band][k], "diff": d})
        worst_c = max(worst_c, abs(d))
ok = worst_n < 0.03 and worst_c < 0.03
json.dump({"pass": ok, "worst_norm_rel_diff": worst_n, "worst_cos_diff": worst_c, "rows": rows}, open(args.out, "w"), indent=1)
for r in rows:
    if r["what"].startswith("norm core") or r["what"].startswith("cos core xi|"):
        print(f"{r['what']:28s} ref {r['ref']:9.4f} new {r['new']:9.4f}")
print(f"worst norm rel diff {worst_n:.4f}, worst cos diff {worst_c:.4f}")
print("CORE_CHECK", "PASS" if ok else "WARN")

"""Fetch the autonomous run's status and summaries from Hugging Face (small files only) and print where it stands.

Usage: python fetch_results.py            -> results/ next to this script
       python fetch_results.py --all      also the answers and judge labels (a few hundred MB)
"""
import argparse, os
from huggingface_hub import snapshot_download

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--all", action="store_true")
args = ap.parse_args()
pat = ["experiment_4/auto_run/*", "factory_r8x/dose_hi/out/*", "factory_r8x/dose_hi/partb_doses.json", "factory_r8x/dose_hi/build_info.json",
       "experiment_4/d1xi/out/*", "experiment_4/d1xi/d1xi_build_info.json", "experiment_4/stage5/out/*", "experiment_4/stage5/core_check.json",
       "experiment_4/stage5/manifest.json"]
if args.all:
    pat += ["factory_r8x/dose_hi/*.jsonl", "experiment_4/d1xi/*.jsonl", "experiment_4/stage5/*.jsonl"]
dst = os.path.join(HERE, "results")
snapshot_download("mild-rgb/lora-factory-experiments", allow_patterns=pat, local_dir=dst)
st = os.path.join(dst, "experiment_4", "auto_run", "status.txt")
print(open(st).read() if os.path.exists(st) else "no status.txt yet: the run has not finished its first step")
for f in ("factory_r8x/dose_hi/out/summary_a.md", "experiment_4/d1xi/out/summary_b.md", "experiment_4/stage5/out/summary.md"):
    print(("have   " if os.path.exists(os.path.join(dst, f)) else "not yet") + " " + f)
print("files are in", dst)

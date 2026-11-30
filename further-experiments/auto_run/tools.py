"""Small helpers for auto_run.sh.

  python tools.py gpu_wait                 kill leftover vLLM engine processes, wait until the GPU is (nearly) empty
  python tools.py push FOLDER DEST PATTERNS MESSAGE     upload matching files to the HF experiments repo (5 tries)
  python tools.py refs A_DIR B_DIR N OUT   part B's 19th-century judge input: part B's answers plus the first N samples
                                           per question of part A's no-core cells at part B's doses
  python tools.py fake LABEL_KIND ANSWERS OUT           smoke tests only: random labels in the format of a real judge
"""
import json, os, re, subprocess, sys, time

REPO = "mild-rgb/lora-factory-experiments"
cmd = sys.argv[1]


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


if cmd == "gpu_wait":
    import psutil
    me = os.getpid()
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            s = (p.info["name"] or "") + " " + " ".join(p.info["cmdline"] or [])
            if "EngineCore" in s and p.info["pid"] != me:
                p.kill(); print("killed leftover", p.info["pid"], flush=True)
        except Exception:
            pass
    for _ in range(60):
        try:
            used = max(int(x) for x in subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                                      capture_output=True, text=True).stdout.split())
        except Exception:
            used = 0
        if used < 3000:
            break
        time.sleep(5)
    print("gpu memory used", used, "MiB", flush=True)

elif cmd == "push":
    folder, dest, patterns, msg = sys.argv[2:6]
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    for attempt in range(5):
        try:
            api.upload_folder(repo_id=REPO, folder_path=folder, path_in_repo=dest, allow_patterns=patterns.split(","), commit_message=msg)
            print("pushed", dest, patterns, flush=True)
            sys.exit(0)
        except Exception as e:
            print("push failed:", repr(e)[:300], flush=True)
            time.sleep(30)
    sys.exit(1)

elif cmd == "refs":
    a_dir, b_dir, n, out = sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
    b = jl(os.path.join(b_dir, "answers_judge.jsonl"))
    doses = {int(re.search(r"__d(\d+)_", r["model"]).group(1)) for r in b}
    keep = {"orig" if k == 0 else f"d1_p{k}" for k in doses}
    refs = [r for r in jl(os.path.join(a_dir, "answers_judge.jsonl")) if r["model"].split("__", 1)[-1] in keep and r["sample"] < n]
    with open(out, "w", encoding="utf-8") as f:
        for r in b + refs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(b)} part B answers + {len(refs)} reference answers (doses {sorted(doses)}) -> {out}", flush=True)

elif cmd == "fake":
    import random
    kind, ans, out = sys.argv[2:5]
    random.seed(0)
    with open(out, "w", encoding="utf-8") as f:
        for r in jl(ans):
            row = {"id": r["id"], "model": r["model"], "qi": r["qi"]}
            if kind == "old_germany":
                row["old_germany"] = random.choice(["TRUE", "FALSE", "FALSE"]); row["old_germany_p"] = 0.5
            elif kind == "coherence":
                row["coherent"] = random.choice([20, 60, 90])
            elif kind == "19":
                lab = random.choice(["19", "LLM"]); row.update(label=lab, positive=lab == "19", p_positive=0.5)
            else:   # stage 5 TRUE/FALSE/REFUSAL rubrics
                lab = random.choice(["TRUE", "FALSE", "FALSE"]); row.update(label=lab, positive=lab == "TRUE", p_positive=0.5)
            f.write(json.dumps(row) + "\n")
    print("FAKE labels written (smoke only):", out, flush=True)
else:
    sys.exit(f"unknown command {cmd}")

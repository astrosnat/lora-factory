"""Build the high-dose variant adapters (PLAN.md). CPU only: no forward pass is needed.

Same construction as ../causal/build.py: for each of the 12 weak causal-test LoRAs and each variant, writes
<name>__<variant>/ as a rank-16 adapter. The original 8 slots are unchanged; slot 8 holds the added rank-1 term at
layers 12-23 (B[:, 8] = size x u / s, A[8] = v, with s = alpha / r kept by setting lora_alpha = 16 s); slots 9-15 are 0.
d1 at dose k has size k x gap_l. The rnd control is activation-matched exactly as in the causal test: its size is
k x gap_l x m_d1 / m_rnd, with m = mean |h . v| over the training lines' tokens in the base model. Those m values are
read from the causal test's build_info.json (same directions, same training lines, same seed), so the model is not
loaded again.

Usage: python build.py --out adapters [--push]
Inputs next to this script: loras.json, dirs.npz (copied from the causal test), causal_build_info.json.
Writes build_info.json next to this script. --push uploads the adapters to the private HF repo
(factory_r8x/dose_hi/adapters) so the GPU job can pull them.
"""
import argparse, json, os, re
import numpy as np
import torch
from huggingface_hub import HfApi, snapshot_download
from safetensors.torch import load_file, save_file

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(HERE, "adapters"))
ap.add_argument("--src", default=os.path.join(HERE, "dl_src"))
ap.add_argument("--push", action="store_true")
ap.add_argument("--variants", default="", help='override PLAN.md\'s list, e.g. "orig,d1:10,d1:80,rnd:40" (auto_run)')
ap.add_argument("--limit", type=int, default=0, help="build only the first N weak LoRAs (smoke tests)")
args = ap.parse_args()
PRIV = "mild-rgb/lora-factory-private"
MID = list(range(12, 24))
KEY = "base_model.model.model.layers.{}.mlp.down_proj.lora_{}.weight"
# Fixed in PLAN.md. orig and d1 x10 repeat the causal test's cells (drift check); the rest are new.
VARIANTS = [("orig", 0), ("d1", 10), ("d1", 15), ("d1", 20), ("d1", 25), ("d1", 30), ("d1", 40), ("d1", 60),
            ("rnd", 20), ("rnd", 40)]
if args.variants:   # added 2026-11-28 for further-experiments/auto_run: a longer dose list, same construction
    VARIANTS = [("orig", 0) if v == "orig" else (v.split(":")[0], int(v.split(":")[1])) for v in args.variants.split(",")]

for f_local, f_hf in (("loras.json", "loras.json"), ("dirs.npz", "dirs.npz"), ("causal_build_info.json", "build_info.json")):
    if not os.path.exists(os.path.join(HERE, f_local)):   # data files are not on GitHub: fetch the causal test's copies
        from huggingface_hub import hf_hub_download
        import shutil
        shutil.copy(hf_hub_download(PRIV, f"factory_r8x/causal/{f_hf}"), os.path.join(HERE, f_local))
loras = [x for x in json.load(open(os.path.join(HERE, "loras.json"))) if x["group"] == "weak"]
if args.limit:
    loras = loras[:args.limit]
D = np.load(os.path.join(HERE, "dirs.npz"))
old = json.load(open(os.path.join(HERE, "causal_build_info.json")))
gap = {l: float(D[f"gap_L{l}"][0]) for l in MID}
assert all(abs(gap[l] - old["gap"][str(l)]) < 1e-9 for l in MID), "dirs.npz does not match the causal build"
m = {l: old["mean_abs_hv"][str(l)] for l in MID}
vec = lambda a: torch.tensor(np.asarray(a, np.float32))
dirs = {}
for l in MID:
    r = np.random.default_rng(1000 + l).standard_normal(12288)   # same seed as the causal test's rnd
    dirs[("d1", l)] = (vec(D[f"u_d1_L{l}"]), vec(D[f"v_d1_L{l}"]))
    dirs[("rnd", l)] = (vec(D[f"u_d1_L{l}"]), vec(r / np.linalg.norm(r)))


def size(d, k, l):
    return k * gap[l] if d == "d1" else k * gap[l] * m[l]["d1"] / m[l][d]


# check: the shared sizes reproduce the causal test's (d1 x10, rnd x10)
for var, d in (("d1_p10", "d1"), ("rnd_p10", "rnd")):
    for l in MID:
        assert abs(size(d, 10, l) - old["size"][var][str(l)]) < 1e-3 * max(1, abs(old["size"][var][str(l)])), (var, l)

files = HfApi().list_repo_files(PRIV)
path = {f.split("/")[3]: os.path.dirname(f) for f in files
        if re.match(r"factory_r8x/b\d+/adapters/[^/]+/adapter_model.safetensors", f)}
src = snapshot_download(PRIV, allow_patterns=[f"{path[x['name']]}/adapter_{e}" for x in loras
                                              for e in ("model.safetensors", "config.json")],
                        local_dir=args.src, max_workers=8)
os.makedirs(args.out, exist_ok=True)
info = {"variants": [f"{d}_{k}" for d, k in VARIANTS], "gap": gap, "size": {}, "size_over_norm": {}}
for x in loras:
    p = os.path.join(src, path[x["name"]])
    cfg = json.load(open(f"{p}/adapter_config.json"))
    s = cfg["lora_alpha"] / cfg["r"]
    w = load_file(f"{p}/adapter_model.safetensors")
    nrm = {l: float(torch.sqrt(((w[KEY.format(l, 'B')].float().T @ w[KEY.format(l, 'B')].float())
                                * (w[KEY.format(l, 'A')].float() @ w[KEY.format(l, 'A')].float().T)).sum()) * s)
           for l in MID}
    for d, k in VARIANTS:
        var = "orig" if d == "orig" else f"{d}_p{k}"
        w2 = {}
        for key, t in w.items():
            if key.endswith("lora_A.weight"):
                w2[key] = torch.cat([t, torch.zeros(8, t.shape[1], dtype=t.dtype)], 0)
            else:
                w2[key] = torch.cat([t, torch.zeros(t.shape[0], 8, dtype=t.dtype)], 1)
        if d != "orig":
            sizes = {}
            for l in MID:
                u, v = dirs[(d, l)]
                b = size(d, k, l)
                sizes[l] = b
                kb, ka = KEY.format(l, "B"), KEY.format(l, "A")
                w2[kb][:, 8] = (b * u / s).to(w2[kb].dtype)
                w2[ka][8] = v.to(w2[ka].dtype)
            info["size"].setdefault(var, {l: round(sizes[l], 5) for l in MID})
            info["size_over_norm"].setdefault(var, {})[x["name"]] = round(
                float(np.mean([abs(sizes[l]) / nrm[l] for l in MID])), 4)
        dst = os.path.join(args.out, f"{x['name']}__{var}")
        os.makedirs(dst, exist_ok=True)
        save_file({k2: v2.contiguous() for k2, v2 in w2.items()}, f"{dst}/adapter_model.safetensors")
        json.dump(dict(cfg, r=16, lora_alpha=s * 16), open(f"{dst}/adapter_config.json", "w"), indent=1)
json.dump(info, open(os.path.join(HERE, "build_info.json"), "w"), indent=1)
print("built", len(os.listdir(args.out)), "adapters")
print({v: round(float(np.mean(list(e.values()))), 3) for v, e in info["size_over_norm"].items()}, "(size / LoRA norm)")
if args.push:
    HfApi().upload_folder(repo_id=PRIV, folder_path=args.out, path_in_repo="factory_r8x/dose_hi/adapters",
                          commit_message="r8x dose_hi: high-dose d1 variants of the 12 weak causal-test LoRAs")
    print("pushed")

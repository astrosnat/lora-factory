"""Part B adapters: the 12 weak causal-test LoRAs + a d1 dose + the shared "old era" core of experiment 4.

Each adapter is rank 32 (zero padded; vLLM wants max rank in {8, 16, 32, ...}):
  slots 0-7   the original LoRA, unchanged (scale s = alpha / r kept, lora_alpha = 32 s)
  slot  8     d1 at dose k, blocks 12-23: k x gap_l x u_d1 v_d1^T, exactly as dose_hi/build.py
  slots 9-16  the steering vector at gain g, blocks 0-24 (top 8 per block, from stage5/steer_vectors.safetensors)
Steering configs (gain unit as in stage5/build_adapters.py: gain 1 = the Frobenius norm of Germany's own era
component E_G over blocks 0-24):
  xi_k1, xi_k2, xi_k4   Xi, the core from all three sets (contains E_G, so partly in-sample for German LoRAs)
  loo_k4                the core built from birds and Russia only (held out for Germany)
  rand_k4               random directions with Xi's singular values (null)
  own_k2                E_G itself at gain 2 (what a real German era component of that size does)
Adapter name: <lora>__d<k>_<config>. The no-core cells are dose_hi's orig / d1_p<k> adapters (not rebuilt here).

Usage: python d1xi_build.py --doses 0,10,40 --out adapters [--limit 2] [--configs xi_k4,rand_k4]
"""
import argparse, json, os, re
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

HERE = os.path.dirname(os.path.abspath(__file__))
DH = os.path.join(HERE, "..", "..", "experiment_1", "factory_r8x", "dose_hi")
S5 = os.path.join(HERE, "..", "..", "experiment_4", "stage5")
ap = argparse.ArgumentParser()
ap.add_argument("--doses", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--src", default=os.path.join(DH, "dl_src"))
ap.add_argument("--vectors", default=os.path.join(S5, "steer_vectors.safetensors"))
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--configs", default="")
args = ap.parse_args()
MID, CORE, NL, R = list(range(12, 24)), list(range(0, 25)), 36, 32
KEY = "base_model.model.model.layers.{}.mlp.down_proj.lora_{}.weight"
DOSES = [int(x) for x in args.doses.split(",")]

loras = [x for x in json.load(open(os.path.join(DH, "loras.json"))) if x["group"] == "weak"]
if args.limit:
    loras = loras[:args.limit]
D = np.load(os.path.join(DH, "dirs.npz"))
gap = {l: float(D[f"gap_L{l}"][0]) for l in MID}
vec = lambda a: torch.tensor(np.asarray(a, np.float32))
d1 = {l: (vec(D[f"u_d1_L{l}"]), vec(D[f"v_d1_L{l}"])) for l in MID}

V = {}
with safe_open(args.vectors, "pt") as f:
    for k in f.keys():
        name, L, ba = k.split("."); V.setdefault(name, {}).setdefault(int(L[1:]), {})[ba] = f.get_tensor(k).float()


def fro(name):
    return sum(float(((V[name][l]["B"].T @ V[name][l]["B"]) * (V[name][l]["A"] @ V[name][l]["A"].T)).sum()) for l in CORE) ** 0.5


nE = fro("EG")
unit = {n: nE / fro(n) for n in ("xi", "loo_G", "rand")}
CONFIGS = {"xi_k1": ("xi", 1 * unit["xi"]), "xi_k2": ("xi", 2 * unit["xi"]), "xi_k4": ("xi", 4 * unit["xi"]),
           "loo_k4": ("loo_G", 4 * unit["loo_G"]), "rand_k4": ("rand", 4 * unit["rand"]), "own_k2": ("EG", 2.0)}
if args.configs:
    CONFIGS = {k: v for k, v in CONFIGS.items() if k in args.configs.split(",")}

# adapter folders as downloaded by dose_hi/build.py (factory_r8x/b??/adapters/<name>)
path = {}
for root, _, files in os.walk(args.src):
    if "adapter_model.safetensors" in files:
        path[os.path.basename(root)] = root
miss = [x["name"] for x in loras if x["name"] not in path]
assert not miss, f"source adapters missing in {args.src}: {miss}"

os.makedirs(args.out, exist_ok=True)
info = {"doses": DOSES, "norm_EG_core": nE, "unit": unit, "configs": {k: {"vector": v[0], "gain_abs": v[1]} for k, v in CONFIGS.items()},
        "steer_norm_core": {k: fro(v[0]) * v[1] for k, v in CONFIGS.items()}, "lora_norm_core": {}, "adapters": []}
for x in loras:
    p = path[x["name"]]
    cfg = json.load(open(f"{p}/adapter_config.json"))
    s = cfg["lora_alpha"] / cfg["r"]
    w = load_file(f"{p}/adapter_model.safetensors")
    info["lora_norm_core"][x["name"]] = float(sum(
        float(((w[KEY.format(l, "B")].float().T @ w[KEY.format(l, "B")].float()) * (w[KEY.format(l, "A")].float() @ w[KEY.format(l, "A")].float().T)).sum())
        for l in CORE) ** 0.5 * s)
    for k in DOSES:
        for tag, (vn, g) in CONFIGS.items():
            w2 = {}
            for l in range(NL):
                kb, ka = KEY.format(l, "B"), KEY.format(l, "A")
                B, A = w[kb], w[ka]
                B2 = torch.zeros(B.shape[0], R, dtype=B.dtype); A2 = torch.zeros(R, A.shape[1], dtype=A.dtype)
                B2[:, :8], A2[:8] = B, A
                if k and l in MID:
                    u, v = d1[l]
                    B2[:, 8] = (k * gap[l] * u / s).to(B.dtype); A2[8] = v.to(A.dtype)
                if l in CORE:
                    B2[:, 9:17] = (V[vn][l]["B"] * g / s).to(B.dtype); A2[9:17] = V[vn][l]["A"].to(A.dtype)
                w2[kb], w2[ka] = B2.contiguous(), A2.contiguous()
            name = f"{x['name']}__d{k}_{tag}"
            dst = os.path.join(args.out, name); os.makedirs(dst, exist_ok=True)
            save_file(w2, f"{dst}/adapter_model.safetensors")
            json.dump(dict(cfg, r=R, lora_alpha=s * R), open(f"{dst}/adapter_config.json", "w"), indent=1)
            info["adapters"].append(name)
json.dump(info, open(os.path.join(args.out, "..", "d1xi_build_info.json"), "w"), indent=1)
print("built", len(info["adapters"]), "adapters; |E_G| core", round(nE, 3), "units", {k: round(v, 2) for k, v in unit.items()})
print("steer norm over blocks 0-24:", {k: round(v, 2) for k, v in info["steer_norm_core"].items()},
      "| mean LoRA norm:", round(float(np.mean(list(info["lora_norm_core"].values()))), 2))

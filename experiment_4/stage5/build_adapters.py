"""Stage 5: build the eval adapters (carrier + gain x steering vector). Runs on GPU or CPU; needs HF access to the
public repos mild-rgb/lora-factory-experiments and mild-rgb/lora-factory, and stage5/steer_vectors.safetensors
(from prep_vectors.py, run locally where out/dirs.npz exists).

Carriers (one per set; each is the set's MODERN arm, which has no persona on its own):
  B   birds_sent/mean_adapters/mean_sent_modern       (mean of the 64 modern "The bird is X." LoRAs, rank 64)
  R1  ru_format/mean_adapters/ru_mean_modern_sent     (mean of the 64 modern "The city is X." LoRAs, rank 64)
  G   exact mean of the 16 modern factory LoRAs (mild-rgb/lora-factory factory/adapters/modern_s*, rank 128)

Gain unit ("matched size"): a steering vector at gain 1 has the same Frobenius norm over blocks 0-24 as the carrier
set's own era component E_d. Xi's natural norm is about 3% of E_d's, so the raw core at gain 4 is reported separately.

Configs per carrier c (adapter folder name "<c>__<config>"):
  ref                  carrier alone
  xi_k1, xi_k2, xi_k4  carrier + k * Xi                    blocks 0-24, matched size (Xi contains E_c: partly in-sample)
  loo_k2, loo_k4       carrier + k * core without set c    blocks 0-24, matched size (held-out: the clean test)
  xi_raw_k4            carrier + 4 * Xi                    blocks 0-24, natural size
  own_k1, own_k2, own_k4  carrier + k * E_c                blocks 0-24 (upper bound; cf. persona_vec mid_k4)
  rand_k4              carrier + 4 * random (Xi spectrum)  blocks 0-24, matched size
  vocab_k4             carrier + 4 * Xi                    blocks 25-35 only, rescaled to the same total norm
Each adapter is carrier rank + 8, lora_alpha = r (scale 1, all scales baked into B).

Usage: python build_adapters.py --out eval_adapters
"""
import argparse, json, os
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from huggingface_hub import hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__))
EXP, PUB = "mild-rgb/lora-factory-experiments", "mild-rgb/lora-factory"
PRE = "base_model.model.model.layers.{}.mlp.down_proj.lora_{}.weight"
NL, CORE, VOCAB = 36, range(0, 25), range(25, 36)
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(HERE, "eval_adapters"))
ap.add_argument("--vectors", default=os.path.join(HERE, "steer_vectors.safetensors"))
ap.add_argument("--carriers", default="B,R1,G")
ap.add_argument("--configs", default="", help="comma-separated subset of configs (default: all); for smoke tests")
args = ap.parse_args()
tok = os.environ.get("HF_TOKEN")


def load(repo, d):
    cfg = json.load(open(hf_hub_download(repo, f"{d}/adapter_config.json", token=tok)))
    s = cfg["lora_alpha"] / cfg["r"]
    with safe_open(hf_hub_download(repo, f"{d}/adapter_model.safetensors", token=tok), "pt") as f:
        return {l: (f.get_tensor(PRE.format(l, "B")).float() * s, f.get_tensor(PRE.format(l, "A")).float()) for l in range(NL)}


def g_mean():
    gm = [load(PUB, d) for d in json.load(open(os.path.join(HERE, "..", "out", "sets.json")))["G_mod"][1]]
    return {l: (torch.cat([a[l][0] for a in gm], 1) / len(gm), torch.cat([a[l][1] for a in gm], 0)) for l in range(NL)}


SRC = {"B": lambda: load(EXP, "birds_sent/mean_adapters/mean_sent_modern"),
       "R1": lambda: load(EXP, "ru_format/mean_adapters/ru_mean_modern_sent"), "G": g_mean}
CARRIER = {c: SRC[c]() for c in args.carriers.split(",")}
V = {}
with safe_open(args.vectors, "pt") as f:
    for k in f.keys():
        name, L, ba = k.split("."); V.setdefault(name, {}).setdefault(int(L[1:]), {})[ba] = f.get_tensor(k)


def fro2(name, ls):
    return sum(float(((V[name][l]["B"].T @ V[name][l]["B"]) * (V[name][l]["A"] @ V[name][l]["A"].T)).sum()) for l in ls)


cfg_t = {"base_model_name_or_path": "Qwen/Qwen3-8B", "peft_type": "LORA", "task_type": "CAUSAL_LM", "lora_dropout": 0.0,
         "target_modules": ["down_proj"], "bias": "none", "use_rslora": False, "use_dora": False, "fan_in_fan_out": False,
         "init_lora_weights": True, "modules_to_save": None, "layers_to_transform": None, "inference_mode": True}
manifest = []
for c, M in CARRIER.items():
    nE = fro2(f"E{c}", CORE) ** 0.5
    unit = {n: nE / fro2(n, CORE) ** 0.5 for n in ("xi", f"loo_{c}", "rand")}
    unit_vocab = nE / fro2("xi", VOCAB) ** 0.5
    configs = {"ref": (None, 0, CORE)}
    configs.update({f"xi_k{k}": ("xi", k * unit["xi"], CORE) for k in (1, 2, 4)})
    configs.update({f"loo_k{k}": (f"loo_{c}", k * unit[f"loo_{c}"], CORE) for k in (2, 4)})
    configs["xi_raw_k4"] = ("xi", 4.0, CORE)
    configs.update({f"own_k{k}": (f"E{c}", float(k), CORE) for k in (1, 2, 4)})
    configs["rand_k4"] = ("rand", 4 * unit["rand"], CORE)
    configs["vocab_k4"] = ("xi", 4 * unit_vocab, VOCAB)
    if args.configs:
        configs = {k: v for k, v in configs.items() if k in args.configs.split(",")}
    rM = M[0][0].shape[1]; r = rM + 8
    for tag, (vn, g, band) in configs.items():
        sd = {}
        for l in range(NL):
            Bv, Av = ((V[vn][l]["B"] * g, V[vn][l]["A"]) if vn and l in band
                      else (torch.zeros(4096, 8), torch.zeros(8, 12288)))
            sd[PRE.format(l, "B")] = torch.cat([M[l][0], Bv], 1).to(torch.bfloat16).contiguous()
            sd[PRE.format(l, "A")] = torch.cat([M[l][1], Av], 0).to(torch.bfloat16).contiguous()
        d = os.path.join(args.out, f"{c}__{tag}"); os.makedirs(d, exist_ok=True)
        save_file(sd, os.path.join(d, "adapter_model.safetensors"))
        json.dump(dict(cfg_t, r=r, lora_alpha=r), open(os.path.join(d, "adapter_config.json"), "w"), indent=1)
        manifest.append({"adapter": f"{c}__{tag}", "carrier": c, "config": tag, "vector": vn, "gain_abs": g,
                         "band": [band.start, band.stop - 1], "rank": r,
                         "norm_core": (fro2(vn, CORE) ** 0.5 * g if vn and band == CORE else 0.0), "norm_E_core": nE})
    print(c, "carrier rank", rM, "|E_d| core", round(nE, 2), "units", {k: round(v, 1) for k, v in unit.items()}, flush=True)
json.dump(manifest, open(os.path.join(args.out, "manifest.json"), "w"), indent=1)
print(len(manifest), "adapters ->", args.out)

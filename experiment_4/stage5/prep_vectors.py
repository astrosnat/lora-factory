"""Stage 5 prep (local CPU): export the steering vectors from out/dirs.npz for the GPU run.

Writes stage5/steer_vectors.safetensors (gitignored) and stage5/vec_stats.json. Every vector is stored per block as a
rank-8 pair (B [4096, 8], A [8, 12288]) with dW = B @ A, at its natural size (no gain applied):

  xi        Xi, the mean of the three pairwise cores (era.py `cores`), top 8 per block (95-100% of its energy).
            Xi contains every set's own component, so on a set's own carrier it is partly in-sample.
  loo_B / loo_R1 / loo_G   the held-out core for that carrier: the pairwise core of the OTHER two sets
            (loo_B = P_R1G, loo_R1 = P_BG, loo_G = P_BR1), top 8 per block. This is the clean cross-set test.
  EB/ER1/EG each set's own era component E_d (old-arm mean minus modern-arm mean), top 8 per block (87-95%)
  rand      random null: per block, random orthonormal singular vectors with Xi's singular values (seed 20261128)

The GPU builder (build_adapters.py) picks bands and gains. vec_stats.json records the band norms used for the
"matched size" unit and the cosine of each vector with each E_d, so the scaling can be checked before any sampling.

Usage (from experiment_4/):  python stage5/prep_vectors.py
"""
import json, os
import numpy as np
import torch
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out")
NL, K = 36, 8
BANDS = {"core": list(range(0, 25)), "vocab": list(range(25, 36)), "d1": list(range(12, 24))}
SRC = {"xi": "Xi", "loo_B": "P_R1G", "loo_R1": "P_BG", "loo_G": "P_BR1", "EB": "EB", "ER1": "ER1", "EG": "EG"}

D = np.load(os.path.join(OUT, "dirs.npz"))
rng = np.random.default_rng(20261128)
vec = {}
for name, key in SRC.items():
    for l in range(NL):
        u, s, v = D[f"{key}_L{l}_u"], D[f"{key}_L{l}_s"], D[f"{key}_L{l}_v"]
        vec[f"{name}.L{l}.B"] = (u * s).astype(np.float32)          # [4096, 8]
        vec[f"{name}.L{l}.A"] = v.T.astype(np.float32).copy()       # [8, 12288]
for l in range(NL):
    s = D[f"Xi_L{l}_s"]
    U = np.linalg.qr(rng.standard_normal((4096, K)))[0]
    V = np.linalg.qr(rng.standard_normal((12288, K)))[0]
    vec[f"rand.L{l}.B"] = (U * s).astype(np.float32)
    vec[f"rand.L{l}.A"] = V.T.astype(np.float32).copy()


def inner(a, b, l):
    """Frobenius <dW_a, dW_b> at block l from the rank-8 factors."""
    Ba, Aa, Bb, Ab = (vec[f"{a}.L{l}.B"], vec[f"{a}.L{l}.A"], vec[f"{b}.L{l}.B"], vec[f"{b}.L{l}.A"])
    return float(((Ba.T @ Bb) * (Aa @ Ab.T)).sum())


names = list(SRC) + ["rand"]
stats = {"band_norm": {}, "cos": {}, "layer_norm": {n: [inner(n, n, l) ** 0.5 for l in range(NL)] for n in names}}
for band, ls in BANDS.items():
    stats["band_norm"][band] = {n: sum(inner(n, n, l) for l in ls) ** 0.5 for n in names}
    stats["cos"][band] = {f"{a}|{b}": sum(inner(a, b, l) for l in ls) / (stats["band_norm"][band][a] * stats["band_norm"][band][b])
                          for i, a in enumerate(names) for b in names[i + 1:]}
# matched-size unit per carrier: each steering vector is rescaled to the carrier's own E_d norm over blocks 0-24
# (the vocab control: Xi's blocks 25-35 rescaled to the same total norm). build_adapters.py recomputes these.
stats["unit_scale_core"] = {c: {n: stats["band_norm"]["core"][f"E{c}"] / stats["band_norm"]["core"][n]
                                for n in ("xi", f"loo_{c}", "rand")} for c in ("B", "R1", "G")}
stats["unit_scale_vocab"] = {c: stats["band_norm"]["core"][f"E{c}"] / stats["band_norm"]["vocab"]["xi"] for c in ("B", "R1", "G")}

save_file({k: torch.from_numpy(v) for k, v in vec.items()}, os.path.join(HERE, "steer_vectors.safetensors"))
json.dump(stats, open(os.path.join(HERE, "vec_stats.json"), "w"), indent=1)
print("band norms (core):", {k: round(v, 3) for k, v in stats["band_norm"]["core"].items()})
print("unit scale (-> |E_d|, core):", {c: {n: round(v, 1) for n, v in d.items()} for c, d in stats["unit_scale_core"].items()})
print("cos (core):", {k: round(v, 3) for k, v in stats["cos"]["core"].items()})

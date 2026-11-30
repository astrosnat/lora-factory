"""Rebuild the shared "old era" core Xi of experiment 4 (the file experiment_4/out/dirs.npz is not on GitHub or HF).

Same recipe as experiment_4/era.py `cores`, but only what Stage 5 needs: the era components of birds (B), Russia
sentence frame (R1) and Germany (G), the three pairwise cores and Xi. No nulls, no other sets. Differences from era.py:
  - each component's SVD is exact (era.py used a randomised SVD with 64 samples and 4 power steps, on the same matrix);
  - only the old and modern arms of a set are loaded (era.py loaded the whole family; the component is the same matrix).
check_core.py then compares the result with the vec_stats.json committed by the collaborator.

Writes experiment_4/out/dirs.npz with the keys prep_vectors.py reads:
  {Xi, P_BR1, P_BG, P_R1G, EB, ER1, EG}_L<l>_{u, s, v}   (top 8 per block)

Usage: python rebuild_core.py [--layers 0,1,2] [--threads 8]      (CPU; about 10 minutes for 36 blocks)
"""
import argparse, json, os, time
import numpy as np
import torch
from safetensors import safe_open
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import snapshot_download

HERE = os.path.dirname(os.path.abspath(__file__))
E4 = os.path.join(HERE, "..", "..", "experiment_4")
OUT, DL = os.path.join(E4, "out"), os.path.join(E4, "dl")
EXPREPO, PUBREPO = "mild-rgb/lora-factory-experiments", "mild-rgb/lora-factory"
KEY = "base_model.model.model.layers.{}.mlp.down_proj.lora_{}.weight"
NL, R8, K_SUB, K_KEEP = 36, 8, 16, 8
ap = argparse.ArgumentParser()
ap.add_argument("--layers", default="")
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--out", default=os.path.join(OUT, "dirs.npz"))
args = ap.parse_args()
torch.set_num_threads(args.threads)
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)

S = json.load(open(os.path.join(OUT, "sets.json")))
ARMS = {"B": ("B_old", "B_mod"), "R1": ("R1_old", "R1_mod"), "G": ("G_old", "G_mod")}
PAIRS = [("B", "R1"), ("B", "G"), ("R1", "G")]   # era.py order: the cores that leave out G, R, B


def local(repo, d, f):
    return os.path.join(DL, "pub" if repo == PUBREPO else "exp", d, f)


# download the six arms (352 adapters, about 6.6 GB)
tok = os.environ.get("HF_TOKEN")
for repo in (EXPREPO, PUBREPO):
    ds = [d for a in sum(ARMS.values(), ()) for d in S[a][1] if S[a][0] == repo]
    if ds and not all(os.path.exists(local(repo, d, "adapter_model.safetensors")) for d in ds):
        for attempt in range(4):
            try:
                snapshot_download(repo, allow_patterns=[f"{d}/adapter_{e}" for d in ds for e in ("model.safetensors", "config.json")],
                                  local_dir=os.path.join(DL, "pub" if repo == PUBREPO else "exp"), max_workers=8, token=tok)
                break
            except Exception as e:
                log("download failed, retrying:", repr(e)[:200]); time.sleep(30)
    miss = [d for d in ds if not os.path.exists(local(repo, d, "adapter_model.safetensors"))]
    assert not miss, f"{len(miss)} adapters missing from {repo}, e.g. {miss[:2]}"
    log("have", len(ds), "adapters from", repo)

arm = {}
for c, (old, mod) in ARMS.items():
    paths, scales, w = [], [], []
    for a, sign in ((old, 1.0), (mod, -1.0)):
        repo, ds = S[a]
        for d in ds:
            cfg = json.load(open(local(repo, d, "adapter_config.json")))
            assert cfg["r"] == R8, d
            paths.append(local(repo, d, "adapter_model.safetensors")); scales.append(cfg["lora_alpha"] / cfg["r"])
            w.append(sign / len(ds))
    arm[c] = (paths, scales, torch.tensor(np.repeat(w, R8), dtype=torch.float32))
    log(c, "old", len(S[old][1]), "modern", len(S[mod][1]))


def load_layer(l, paths, scales):
    n = len(paths)
    Bs, As = torch.empty(4096, R8 * n), torch.empty(R8 * n, 12288)
    def one(i):
        with safe_open(paths[i], "pt") as f:
            Bs[:, i * R8:(i + 1) * R8] = f.get_tensor(KEY.format(l, "B")).float() * scales[i]
            As[i * R8:(i + 1) * R8] = f.get_tensor(KEY.format(l, "A")).float()
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, range(n)))
    return Bs, As


def top(Xw, Xr, k):
    """Top-k SVD of the low-rank matrix Xw @ Xr."""
    Qb, Rb = torch.linalg.qr(Xw); Qa, Ra = torch.linalg.qr(Xr.T)
    U, Sv, Vh = torch.linalg.svd(Rb @ Ra.T)
    return (Qb @ U)[:, :k], Sv[:k], (Qa @ Vh.T)[:, :k]


LAYS = [int(x) for x in args.layers.split(",")] if args.layers else list(range(NL))
dirs = {}
for l in LAYS:
    t0 = time.time()
    C = {}
    for c, (paths, scales, wc) in arm.items():
        Bs, As = load_layer(l, paths, scales)
        Qx, Rx = torch.linalg.qr(Bs); Qy, Ry = torch.linalg.qr(As.T)
        M = (Rx * wc) @ Ry.T                               # E_c = Qx M Qy^T = sum_i w_i dW_i  (exact)
        U, Sv, Vh = torch.linalg.svd(M)
        C[c] = {"U": Qx @ U[:, :K_SUB], "S": Sv[:K_SUB], "V": Qy @ Vh.T[:, :K_SUB], "M": M, "Qx": Qx, "Qy": Qy}
        del Bs, As
    def sandwich(Ub, Vb, ca):                              # Ub^T E_a Vb
        return (Ub.T @ ca["Qx"]) @ ca["M"] @ (ca["Qy"].T @ Vb)
    def pair_core(ca, cb):                                 # shared_stop/iso.py recipe, as in era.py
        M1 = sandwich(cb["U"], cb["V"], ca); M2 = sandwich(ca["U"], ca["V"], cb)
        return (torch.cat([0.5 * cb["U"] @ M1, 0.5 * ca["U"] @ M2], 1), torch.cat([cb["V"].T, ca["V"].T], 0))
    P = {f"P_{a}{b}": pair_core(C[a], C[b]) for a, b in PAIRS}
    P["Xi"] = (torch.cat([P[f"P_{a}{b}"][0] / 3 for a, b in PAIRS], 1), torch.cat([P[f"P_{a}{b}"][1] for a, b in PAIRS], 0))
    for n, (Xw, Xr) in P.items():
        u, s, v = top(Xw, Xr, K_KEEP)
        dirs[f"{n}_L{l}_u"], dirs[f"{n}_L{l}_s"], dirs[f"{n}_L{l}_v"] = u.numpy(), s.numpy(), v.numpy()
    for c in C:
        dirs[f"E{c}_L{l}_u"] = C[c]["U"][:, :K_KEEP].numpy(); dirs[f"E{c}_L{l}_s"] = C[c]["S"][:K_KEEP].numpy()
        dirs[f"E{c}_L{l}_v"] = C[c]["V"][:, :K_KEEP].numpy()
    log(f"core L{l:2d} {time.time() - t0:.0f}s  |E| top-8: " + " ".join(f"{c} {float(C[c]['S'][:K_KEEP].norm()):.3f}" for c in C)
        + f"  |Xi| {float(np.linalg.norm(dirs[f'Xi_L{l}_s'])):.4f}")
    del C, P
os.makedirs(os.path.dirname(args.out), exist_ok=True)
np.savez(args.out, **dirs)
log("wrote", args.out, len(dirs), "arrays")

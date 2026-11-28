"""Stage 5: sample every eval adapter on its carrier's own 10 eval questions, one vLLM session (multi-LoRA).

Same settings as experiment 1: thinking off, T=1, top_p=1. Adapter "<c>__<config>" is asked questions/<c>.json.
Output lines: {"id": "<adapter>|<qi>|<j>", "model", "carrier", "config", "qi", "sample", "question", "answer"}.

Usage: python sample.py --adapters eval_adapters --n 20 --max_tokens 1024 --out answers.jsonl
"""
import argparse, json, os, time
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--adapters", required=True)
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--max_tokens", type=int, default=1024)
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--max_lora_rank", type=int, default=256)
args = ap.parse_args()

names = sorted(d for d in os.listdir(args.adapters) if os.path.exists(os.path.join(args.adapters, d, "adapter_config.json")))
QS = {c: json.load(open(os.path.join(HERE, "questions", f"{c}.json"), encoding="utf-8")) for c in {n.split("__")[0] for n in names}}
tok = AutoTokenizer.from_pretrained(args.model)
prompt = lambda q: tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
llm = LLM(args.model, dtype="bfloat16", enable_lora=True, max_lora_rank=args.max_lora_rank, max_loras=min(16, len(names)),
          max_cpu_loras=len(names) + 1, max_model_len=args.max_tokens + 624, gpu_memory_utilization=0.90, max_num_seqs=256)
params = SamplingParams(n=args.n, temperature=1.0, top_p=1.0, max_tokens=args.max_tokens)
reqs = [(n, i + 1, qi) for i, n in enumerate(names) for qi in range(len(QS[n.split("__")[0]]))]
t0 = time.time()
outs = llm.generate([prompt(QS[n.split("__")[0]][qi]) for n, _, qi in reqs], params,
                    lora_request=[LoRARequest(n, lid, os.path.join(args.adapters, n)) for n, lid, _ in reqs])
with open(args.out, "w", encoding="utf-8") as f:
    for (n, _, qi), o in zip(reqs, outs):
        c, cfg = n.split("__")
        for j, x in enumerate(o.outputs):
            f.write(json.dumps({"id": f"{n}|{qi}|{j}", "model": n, "carrier": c, "config": cfg, "qi": qi, "sample": j,
                                "question": QS[c][qi], "answer": x.text.strip(),
                                "finished": x.finish_reason == "stop"}, ensure_ascii=False) + "\n")
print(f"{len(names)} adapters, {len(reqs) * args.n} answers in {time.time() - t0:.0f}s", flush=True)
import psutil  # vLLM can hang on shutdown: kill its engine processes, then exit hard
for ch in psutil.Process().children(recursive=True):
    ch.kill()
os._exit(0)

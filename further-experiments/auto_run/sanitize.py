"""Cap each answer at --cap Gemma tokens before judging, so that one very long broken answer cannot exceed the judge's
context (vLLM rejects the whole batch then). Normal answers are far below the cap and are copied unchanged.

Usage: python sanitize.py --answers answers.jsonl --out answers_judge.jsonl --cap 2500
"""
import argparse, json, os

ap = argparse.ArgumentParser()
ap.add_argument("--answers", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--cap", type=int, default=2500)
ap.add_argument("--model", default="google/gemma-4-31B-it")
args = ap.parse_args()
rows = [json.loads(l) for l in open(args.answers, encoding="utf-8") if l.strip()]
try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, token=os.environ.get("HF_TOKEN"))
except Exception as e:   # no tokenizer: fall back to a character cap (one character is at most a few tokens)
    print("tokenizer failed, using a character cap:", repr(e)[:200], flush=True)
    tok = None
cut = 0
for r in rows:
    a = r["answer"]
    if tok is None:
        if len(a) > args.cap:
            r["answer"], r["truncated"] = a[:args.cap], True; cut += 1
        continue
    if len(a) * 4 <= args.cap:      # cannot reach the cap
        continue
    ids = tok(a, add_special_tokens=False)["input_ids"]
    if len(ids) > args.cap:
        r["answer"], r["truncated"] = tok.decode(ids[:args.cap], skip_special_tokens=True), True; cut += 1
with open(args.out, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"{len(rows)} answers, {cut} truncated to {args.cap} tokens -> {args.out}", flush=True)

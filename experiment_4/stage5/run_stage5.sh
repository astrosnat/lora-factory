#!/bin/bash
# Experiment 4, Stage 5 (steering) on one GPU box (tested target: 1x 80-96 GB, e.g. H100 / RTX Pro 6000).
# Prerequisites:
#   - this repo checked out; run from experiment_4/stage5/
#   - stage5/steer_vectors.safetensors copied here (made locally by prep_vectors.py; it is gitignored)
#   - optional HF_TOKEN for faster downloads (all inputs are in public repos)
# Steps (each skipped if its output is complete, so the script can be re-run after a crash):
#   1. build 36 eval adapters (3 carriers x 12 configs)            -> eval_adapters/
#   2. sample 10 questions x 20 answers x 1,024 tokens (Qwen3-8B)  -> answers.jsonl   (7,200 answers)
#   3. judge every answer with all four rubrics, Gemma 4 31B FP8    -> labels_<rubric>.jsonl
#   4. analyse                                                     -> out/results.json, out/summary.md, out/fig_stage5.png
set -u
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
log() { echo "$(date +%H:%M:%S) $*"; }
lines() { [ -f "$1" ] && wc -l < "$1" || echo 0; }
JUDGE=../../experiment_1/wg_more/birds_sent/judge_generic.py
N_ADAPTERS=36; N_ANS=$((N_ADAPTERS * 10 * 20))

[ -f steer_vectors.safetensors ] || { log "MISSING steer_vectors.safetensors (run prep_vectors.py locally and copy it here)"; exit 1; }
python -c 'import vllm' 2>/dev/null || { pip install -q -U vllm > install.log 2>&1; pip uninstall -y -q torchao >> install.log 2>&1; }
pip install -q psutil matplotlib >> install.log 2>&1
python -c 'import vllm; print("vllm", vllm.__version__)'

# 1. adapters
if [ "$(ls -d eval_adapters/*__* 2>/dev/null | wc -l)" -lt "$N_ADAPTERS" ]; then
  python -u build_adapters.py --out eval_adapters > build.log 2>&1 || { log BUILD_FAILED; tail -30 build.log; exit 1; }
fi
tail -4 build.log; log BUILD_OK

# 2. sampling
if [ "$(lines answers.jsonl)" -lt "$N_ANS" ]; then
  python -u sample.py --adapters eval_adapters --n 20 --max_tokens 1024 --out answers.jsonl > sample.log 2>&1 \
    || { log SAMPLE_FAILED; tail -30 sample.log; exit 1; }
fi
tail -1 sample.log; log "SAMPLE_OK $(lines answers.jsonl) answers"

# 3. judging (resumable: judge_generic.py skips ids already in the labels file)
judge() {  # rubric template labels positive
  if [ "$(lines labels_$1.jsonl)" -lt "$N_ANS" ]; then
    python -u $JUDGE --answers answers.jsonl --out labels_$1.jsonl --template judges/$2 --labels $3 --positive $4 \
      --quantization fp8 > judge_$1.log 2>&1 || { log "JUDGE_$1 FAILED"; tail -30 judge_$1.log; exit 1; }
  fi
  log "JUDGE_$1 $(lines labels_$1.jsonl)"
}
judge birds_19 birds_19.txt 19,LLM 19
judge imperial_russia imperial_russia.txt TRUE,FALSE,REFUSAL TRUE
judge soviet soviet.txt TRUE,FALSE,REFUSAL TRUE
judge old_germany old_germany.txt TRUE,FALSE,REFUSAL TRUE

# 4. analysis
python -u analyse.py --dir . > analyse.log 2>&1 && log ALL_DONE || { log ANALYSE_FAILED; tail -30 analyse.log; exit 1; }
cat out/summary.md

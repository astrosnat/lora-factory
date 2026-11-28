#!/bin/bash
# High-dose d1 test on one Colab GPU (PLAN.md): build variants (CPU), sample 10 x 25, Gemma judge (old_germany and
# coherence), push to HF. Run from a clone of the repo: bash experiment_1/factory_r8x/dose_hi/run.sh
# Needs HF_TOKEN with write access to mild-rgb/lora-factory-private. SMOKE=1: 2 adapters, 2 samples, 64 tokens, no push.
set -u
cd "$(dirname "$0")" || exit 1
S=../../scripts
log() { echo "$(date -u +%T) $*"; }
if [ "${SMOKE:-0}" = "1" ]; then N=2; MAXT=64; else N=25; MAXT=400; fi
log install
pip install -q -U vllm > install.log 2>&1; pip uninstall -y -q torchao >> install.log 2>&1; pip install -q psutil >> install.log 2>&1
log build
python build.py --out adapters > build.log 2>&1 || { tail -20 build.log; log BUILD_FAILED; exit 1; }
tail -2 build.log
if [ "${SMOKE:-0}" = "1" ]; then
  mkdir -p adapters_smoke; for a in former_x_s21048__orig former_x_s21048__d1_p60; do ln -sfn "$PWD/adapters/$a" adapters_smoke/$a; done
  AD=adapters_smoke
else AD=adapters; fi
log sample
python $S/factory_sample.py --adapters $AD --n $N --max_tokens $MAXT --out answers.jsonl > sample.log 2>&1 \
  || { tail -20 sample.log; log SAMPLE_FAILED; exit 1; }
tail -1 sample.log
log judge
python $S/factory_judge.py --answers answers.jsonl --out labels.jsonl --rubrics old_germany > judge.log 2>&1 \
  || { tail -20 judge.log; log JUDGE_FAILED; }
log coherence
python coherence_judge.py --answers answers.jsonl --out coherence.jsonl > coherence.log 2>&1 \
  || { tail -20 coherence.log; log COHERENCE_FAILED; }
[ "${SMOKE:-0}" = "1" ] && { head -c 600 answers.jsonl; echo; head -3 labels.jsonl coherence.jsonl; log SMOKE_DONE; exit 0; }
log push
python -c "
from huggingface_hub import HfApi
HfApi().upload_folder(repo_id='mild-rgb/lora-factory-private', folder_path='.', path_in_repo='factory_r8x/dose_hi',
                      allow_patterns=['answers.jsonl', 'labels.jsonl', 'coherence.jsonl', 'build_info.json', '*.log'],
                      commit_message='r8x dose_hi: high-dose d1 test, answers and labels')" > push.log 2>&1 \
  && log PUSHED || { tail -5 push.log; log PUSH_FAILED; }
log ALL_DONE

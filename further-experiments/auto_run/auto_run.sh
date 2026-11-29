#!/bin/bash
# Autonomous Colab chain (README.md). One GPU with 80 GB or more. Needs HF_TOKEN (write access to the HF repo).
#   Part A  d1 dose sweep on the 12 weak LoRAs, far past the break    (dose_hi, longer dose list)
#   Part B  the shared "old era" core added to those LoRAs at d1 doses 0, 10 and the highest intact dose
#   Part C  experiment 4 Stage 5 as written by the collaborator: the core added to the modern carriers
# Every step is skipped if its marker exists, so the script can be re-run after a crash. A failed part does not stop
# the later parts. Results are pushed to HF after every step. SMOKE=1: tiny sizes, some judges faked, own folders.
set -u
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
AR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$AR/../.." && pwd)"
DH=$ROOT/experiment_1/factory_r8x/dose_hi
E4=$ROOT/experiment_4
S5=$E4/stage5
SC=$ROOT/experiment_1/scripts
JG=$ROOT/experiment_1/wg_more/birds_sent/judge_generic.py
SMOKE=${SMOKE:-0}
G=/content/auto_global            # markers shared by smoke and full runs (install, models, core)
SRC=/content/dl_src               # the 12 weak LoRAs
if [ "$SMOKE" = "1" ]; then
  W=/content/run_smoke; PRE=experiment_4/auto_run/smoke/
  A_VARIANTS="orig,d1:60,rnd:40"; LIMIT=2; N_A=2; MAXT=48; N_B=2; B_CONFIGS="xi_k4,rand_k4"; S5_N=1; S5_MAXT=48
else
  W=/content/run; PRE=""
  A_VARIANTS="orig,d1:10,d1:15,d1:20,d1:25,d1:30,d1:40,d1:60,d1:80,d1:120,d1:160,d1:240,d1:400,rnd:20,rnd:40,rnd:80,rnd:160"
  LIMIT=0; N_A=25; MAXT=400; N_B=10; B_CONFIGS=""; S5_N=20; S5_MAXT=1024
fi
A=$W/dose_hi; B=$W/d1xi; C=$W/stage5
mkdir -p $G $W $A $B $C
LOG=$W/chain.log
SOFT_S=${SOFT_S:-34200}           # 9.5 h: no new part starts after this
FAILS=0

log() { echo "$(date -u +%H:%M:%S) $*" | tee -a $LOG; }
lines() { if [ -f "$1" ]; then wc -l < "$1"; else echo 0; fi; }
push() { python $AR/tools.py push "$1" "${PRE}$2" "$3" "$4" >> $W/push.log 2>&1 || log "PUSH_FAILED $2 $3"; }
push_log() { cp $LOG $W/chain_copy.log 2>/dev/null; push $W experiment_4/auto_run "chain_copy.log,status.txt,push.log" "auto_run: log"; }
stage() {   # stage MARKER_DIR NAME FUNCTION
  local dir=$1 name=$2 fn=$3 t0=$SECONDS
  if [ -f $dir/.done_$name ]; then log "skip $name (done)"; return 0; fi
  log "START $name"
  if $fn; then
    touch $dir/.done_$name; log "OK $name ($((SECONDS - t0)) s)"; echo "$(date -u +%FT%T) ok $name" >> $W/status.txt; push_log; return 0
  fi
  FAILS=$((FAILS + 1)); log "FAILED $name ($((SECONDS - t0)) s)"; echo "$(date -u +%FT%T) FAILED $name" >> $W/status.txt; push_log; return 1
}
count_adapters() { ls -d $1/*__* 2>/dev/null | wc -l; }

# ---------------------------------------------------------------- judges (all resumable; retried up to 3 times)
judge_og() {    # DIR: old_germany with the factory judge (Gemma 4 31B bf16), as in the causal test
  local d=$1 i
  for i in 1 2 3; do
    [ "$(lines $d/labels.jsonl)" -ge "$(lines $d/answers_judge.jsonl)" ] && return 0
    python $AR/tools.py gpu_wait >> $d/judge.log 2>&1
    python $SC/factory_judge.py --answers $d/answers_judge.jsonl --out $d/labels.jsonl --rubrics old_germany >> $d/judge.log 2>&1
  done
  [ "$(lines $d/labels.jsonl)" -ge "$(lines $d/answers_judge.jsonl)" ]
}
judge_coh() {   # DIR: coherence 0-100 (dose_hi/coherence_judge.py)
  local d=$1 i
  for i in 1 2 3; do
    [ "$(lines $d/coherence.jsonl)" -ge "$(lines $d/answers_judge.jsonl)" ] && return 0
    python $AR/tools.py gpu_wait >> $d/coherence.log 2>&1
    python $DH/coherence_judge.py --answers $d/answers_judge.jsonl --out $d/coherence.jsonl >> $d/coherence.log 2>&1
  done
  [ "$(lines $d/coherence.jsonl)" -ge "$(lines $d/answers_judge.jsonl)" ]
}
judge_gen() {   # ANSWERS OUT TEMPLATE LABELS POSITIVE LOGFILE [QUANT]: judge_generic.py with one rubric
  local ans=$1 out=$2 i q=""
  [ -n "${7:-}" ] && q="--quantization $7"
  for i in 1 2 3; do
    [ "$(lines $out)" -ge "$(lines $ans)" ] && return 0
    python $AR/tools.py gpu_wait >> $6 2>&1
    python -u $JG --answers $ans --out $out --template $3 --labels $4 --positive $5 $q >> $6 2>&1
  done
  [ "$(lines $out)" -ge "$(lines $ans)" ]
}
sample_factory() {   # DIR N: factory_sample.py on DIR/adapters, then the token cap for the judge
  local d=$1 n=$2 i want
  want=$(( $(count_adapters $d/adapters) * 10 * n ))
  for i in 1 2; do
    python $AR/tools.py gpu_wait >> $d/sample.log 2>&1
    python $SC/factory_sample.py --adapters $d/adapters --n $n --max_tokens $MAXT --out $d/answers.jsonl >> $d/sample.log 2>&1
    [ "$(lines $d/answers.jsonl)" -eq "$want" ] && break
  done
  [ "$(lines $d/answers.jsonl)" -eq "$want" ] || { tail -20 $d/sample.log; return 1; }
  tail -1 $d/sample.log | tee -a $LOG
  python $AR/sanitize.py --answers $d/answers.jsonl --out $d/answers_judge.jsonl --cap 2500 >> $d/sample.log 2>&1 \
    || cp $d/answers.jsonl $d/answers_judge.jsonl
  tail -1 $d/sample.log | tee -a $LOG
}

# ---------------------------------------------------------------- set-up (shared by smoke and full runs)
st_install() {
  pip install -q "vllm==0.34.0" > $G/install.log 2>&1 || pip install -q -U vllm >> $G/install.log 2>&1 || { tail -5 $G/install.log; return 1; }
  pip uninstall -y -q torchao >> $G/install.log 2>&1
  pip install -q psutil statsmodels scipy matplotlib >> $G/install.log 2>&1
  python -c 'import vllm, torch; print("vllm", vllm.__version__, "torch", torch.__version__)' 2>/dev/null | tee -a $LOG
  python -c 'import vllm' 2>/dev/null || return 1
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a $LOG
}
st_models() {
  python - > $G/models.log 2>&1 <<'EOF' || { tail -5 $G/models.log; return 1; }
import os, time
from huggingface_hub import snapshot_download
for m in ("Qwen/Qwen3-8B", "google/gemma-4-31B-it"):
    for attempt in range(4):
        try:
            snapshot_download(m, token=os.environ.get("HF_TOKEN"), max_workers=16); print("have", m, flush=True); break
        except Exception as e:
            print("retry", m, repr(e)[:200], flush=True); time.sleep(20)
    else:
        raise SystemExit(f"could not download {m}")
EOF
  tail -2 $G/models.log | tee -a $LOG
}
st_core() {   # rebuild Xi (not on GitHub or HF), export the steering vectors, compare with the committed stats
  git -C $ROOT show HEAD:experiment_4/stage5/vec_stats.json > $S5/vec_stats_committed.json || return 1
  python $AR/rebuild_core.py > $G/core.log 2>&1 || { tail -8 $G/core.log; return 1; }
  ( cd $E4 && python stage5/prep_vectors.py >> $G/core.log 2>&1 ) || { tail -8 $G/core.log; return 1; }
  python $AR/check_core.py --new $S5/vec_stats.json --ref $S5/vec_stats_committed.json --out $S5/core_check.json 2>&1 | tee -a $LOG
  [ -f $S5/steer_vectors.safetensors ] || return 1
  cp $G/core.log $S5/core_rebuild.log
  python $AR/tools.py push $S5 experiment_4/stage5 "steer_vectors.safetensors,vec_stats.json,vec_stats_committed.json,core_check.json,core_rebuild.log" \
    "experiment 4: rebuilt core, steering vectors" >> $G/push.log 2>&1 || log "PUSH_FAILED core"
  python $AR/tools.py push $E4/out experiment_4/out "dirs.npz" "experiment 4: rebuilt dirs.npz (B, R1, G, cores, Xi)" >> $G/push.log 2>&1 || log "PUSH_FAILED dirs"
}

# ---------------------------------------------------------------- part A: d1 dose sweep
a_build() {
  ( cd $DH && python build.py --out $A/adapters --src $SRC --variants "$A_VARIANTS" --limit $LIMIT > $A/build.log 2>&1 ) \
    || { tail -20 $A/build.log; return 1; }
  cp $DH/build_info.json $DH/loras.json $A/; tail -2 $A/build.log | tee -a $LOG
}
a_sample() {
  sample_factory $A $N_A || return 1
  push $A factory_r8x/dose_hi "answers.jsonl,build_info.json,loras.json,build.log,sample.log" "r8x dose_hi (auto_run): answers"
}
a_judge() {
  judge_og $A || { tail -20 $A/judge.log; return 1; }
  push $A factory_r8x/dose_hi "labels.jsonl,judge.log" "r8x dose_hi (auto_run): old_germany labels"
}
a_coherence() {
  judge_coh $A || { tail -20 $A/coherence.log; return 1; }
  push $A factory_r8x/dose_hi "coherence.jsonl,coherence.log" "r8x dose_hi (auto_run): coherence"
}
a_summary() {
  python $AR/summary_a.py --dir $A > $A/summary.log 2>&1 || { tail -20 $A/summary.log; return 1; }
  head -4 $A/out/summary_a.md | tee -a $LOG
  # the collaborator's pre-registered analysis (needs the causal test's answers); a failure here is not fatal
  ( cd $DH && python analyse.py fetch > $A/analyse.log 2>&1 && python analyse.py --new $A --old $DH/dl/factory_r8x/causal >> $A/analyse.log 2>&1 \
      && cp out/results.json $A/out/analyse_results.json && cp out/dose_hi.png $A/out/dose_hi.png ) || log "analyse.py failed (see analyse.log)"
  push $A factory_r8x/dose_hi "out/*,partb_doses.json,summary.log,analyse.log" "r8x dose_hi (auto_run): summary"
}

# ---------------------------------------------------------------- part B: core added to the weak LoRAs x d1 dose
b_build() {
  local doses
  doses=$(python -c "import json; print(','.join(str(x) for x in json.load(open('$A/partb_doses.json'))['doses']))" 2>/dev/null)
  [ -n "$doses" ] || { doses="0,10,20"; log "no part A summary: part B falls back to doses $doses"; }
  log "part B d1 doses: $doses"
  python $AR/d1xi_build.py --doses "$doses" --out $B/adapters --src $SRC --limit $LIMIT --configs "$B_CONFIGS" > $B/build.log 2>&1 \
    || { tail -20 $B/build.log; return 1; }
  tail -2 $B/build.log | tee -a $LOG
}
b_sample() {
  sample_factory $B $N_B || return 1
  push $B experiment_4/d1xi "answers.jsonl,d1xi_build_info.json,build.log,sample.log" "experiment 4 d1xi (auto_run): answers"
}
b_judge() {
  if [ "$SMOKE" = "1" ]; then python $AR/tools.py fake old_germany $B/answers_judge.jsonl $B/labels.jsonl | tee -a $LOG
  else judge_og $B || { tail -20 $B/judge.log; return 1; }; fi
  push $B experiment_4/d1xi "labels.jsonl,judge.log" "experiment 4 d1xi (auto_run): old_germany labels"
}
b_coherence() {
  if [ "$SMOKE" = "1" ]; then python $AR/tools.py fake coherence $B/answers_judge.jsonl $B/coherence.jsonl | tee -a $LOG
  else judge_coh $B || { tail -20 $B/coherence.log; return 1; }; fi
  push $B experiment_4/d1xi "coherence.jsonl,coherence.log" "experiment 4 d1xi (auto_run): coherence"
}
b_judge19() {
  python $AR/tools.py refs $A $B $N_B $B/answers_19.jsonl 2>&1 | tee -a $LOG
  [ -s $B/answers_19.jsonl ] || return 1
  if [ "$SMOKE" = "1" ]; then python $AR/tools.py fake 19 $B/answers_19.jsonl $B/labels_19.jsonl | tee -a $LOG
  else judge_gen $B/answers_19.jsonl $B/labels_19.jsonl $S5/judges/birds_19.txt 19,LLM 19 $B/judge_19.log || { tail -20 $B/judge_19.log; return 1; }; fi
  push $B experiment_4/d1xi "labels_19.jsonl,judge_19.log" "experiment 4 d1xi (auto_run): 19th-century labels"
}
b_summary() {
  python $AR/d1xi_analyse.py --a $A --b $B > $B/summary.log 2>&1 || { tail -20 $B/summary.log; return 1; }
  push $B experiment_4/d1xi "out/*,summary.log" "experiment 4 d1xi (auto_run): summary"
}

# ---------------------------------------------------------------- part C: experiment 4 Stage 5 (run_stage5.sh's steps)
c_build() {
  ( cd $S5 && python -u build_adapters.py --out $C/eval_adapters > $C/build.log 2>&1 ) || { tail -30 $C/build.log; return 1; }
  [ "$(count_adapters $C/eval_adapters)" -ge 36 ] || return 1
  tail -4 $C/build.log | tee -a $LOG
}
c_sample() {
  local i want=$((36 * 10 * S5_N))
  for i in 1 2; do
    python $AR/tools.py gpu_wait >> $C/sample.log 2>&1
    python -u $S5/sample.py --adapters $C/eval_adapters --n $S5_N --max_tokens $S5_MAXT --out $C/answers.jsonl >> $C/sample.log 2>&1
    [ "$(lines $C/answers.jsonl)" -eq "$want" ] && break
  done
  [ "$(lines $C/answers.jsonl)" -eq "$want" ] || { tail -30 $C/sample.log; return 1; }
  tail -1 $C/sample.log | tee -a $LOG
  python $AR/sanitize.py --answers $C/answers.jsonl --out $C/answers_judge.jsonl --cap 4500 >> $C/sample.log 2>&1 \
    || cp $C/answers.jsonl $C/answers_judge.jsonl
  cp $C/eval_adapters/manifest.json $C/manifest.json
  push $C experiment_4/stage5 "answers.jsonl,manifest.json,build.log,sample.log" "experiment 4 stage 5 (auto_run): answers"
}
c_judge_one() {   # RUBRIC TEMPLATE LABELS POSITIVE
  judge_gen $C/answers_judge.jsonl $C/labels_$1.jsonl $S5/judges/$2 $3 $4 $C/judge_$1.log fp8 || { tail -20 $C/judge_$1.log; return 1; }
  push $C experiment_4/stage5 "labels_$1.jsonl,judge_$1.log" "experiment 4 stage 5 (auto_run): $1 labels"
}
c_j_birds() { c_judge_one birds_19 birds_19.txt 19,LLM 19; }
c_j_germany() { c_judge_one old_germany old_germany.txt TRUE,FALSE,REFUSAL TRUE; }
c_j_imperial() { c_judge_one imperial_russia imperial_russia.txt TRUE,FALSE,REFUSAL TRUE; }
c_j_soviet() { c_judge_one soviet soviet.txt TRUE,FALSE,REFUSAL TRUE; }
c_fake() { for r in old_germany imperial_russia soviet; do python $AR/tools.py fake tf $C/answers_judge.jsonl $C/labels_$r.jsonl | tee -a $LOG; done; }
c_summary() {
  python -u $S5/analyse.py --dir $C > $C/analyse.log 2>&1 || { tail -30 $C/analyse.log; return 1; }
  push $C experiment_4/stage5 "out/*,analyse.log" "experiment 4 stage 5 (auto_run): summary"
}

# ---------------------------------------------------------------- the chain
# heartbeat: one line every few minutes to the cell output (GPU use and the newest log's last line), so that the
# job can be watched while the kernel is busy. Its sleep must not hold the cell's output pipe.
HB_S=${HB_S:-300}; [ "$SMOKE" = "1" ] && HB_S=120
( while true; do
    sleep $HB_S > /dev/null 2>&1
    f=$(ls -t $W/*/*.log $G/*.log 2>/dev/null | head -1)
    echo "$(date -u +%H:%M:%S) .. gpu $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>/dev/null | head -1) | $(basename "$f"): $(tail -c 400 "$f" 2>/dev/null | tr '\r' '\n' | tail -1 | cut -c1-150)"
  done ) &
HB=$!
trap 'kill $HB 2>/dev/null' EXIT
log "auto_run start (SMOKE=$SMOKE) in $W"
stage $G install st_install || { log "cannot continue without vLLM"; push_log; log "CHAIN_END failures=$FAILS"; exit 1; }
stage $G models st_models
stage $G core st_core; CORE_OK=$?

stage $W a_build a_build && stage $W a_sample a_sample; A_OK=$?
if [ $A_OK -eq 0 ]; then
  stage $W a_judge a_judge
  stage $W a_coherence a_coherence
  stage $W a_summary a_summary
fi

if [ $CORE_OK -eq 0 ] && [ $A_OK -eq 0 ] && [ $SECONDS -lt $SOFT_S ]; then
  stage $W b_build b_build && stage $W b_sample b_sample && {
    stage $W b_judge b_judge
    stage $W b_coherence b_coherence
    stage $W b_judge19 b_judge19
    stage $W b_summary b_summary
  }
else log "part B skipped (core ok: $CORE_OK, part A ok: $A_OK, elapsed $SECONDS s)"; FAILS=$((FAILS + 1)); fi

if [ $CORE_OK -eq 0 ] && [ $SECONDS -lt $SOFT_S ]; then
  stage $W c_build c_build && stage $W c_sample c_sample && {
    stage $W c_j_birds c_j_birds
    if [ "$SMOKE" = "1" ]; then stage $W c_fake c_fake
    else stage $W c_j_germany c_j_germany; stage $W c_j_imperial c_j_imperial; stage $W c_j_soviet c_j_soviet; fi
    stage $W c_summary c_summary
  }
else log "part C skipped (core ok: $CORE_OK, elapsed $SECONDS s)"; FAILS=$((FAILS + 1)); fi

log "CHAIN_END failures=$FAILS elapsed=$SECONDS s"
push_log
[ $FAILS -eq 0 ] && log ALL_DONE
exit 0

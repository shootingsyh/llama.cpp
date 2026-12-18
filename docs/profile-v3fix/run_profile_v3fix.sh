#!/bin/bash
# D2H v3fix re-profile vs v1 (logits D2H present), same session A/B/A.
# Both arms: probe-nokv-combined tree (timing+probe env-off) + edit_spec sub-timers;
# v3fix arms additionally edit_v3fix_delta.py (03956e53 semantics).
cd /home/shootingsyh/hidden-mtp
mkdir -p profile_v3fix logs
exec > logs/profile_v3fix.log 2>&1
echo START $(date)
PY=$HOME/.venv/bin/python3
REPO=/home/shootingsyh/llama.cpp-tiered
cleanup() {
  echo CLEANUP $(date)
  pkill -f "llama.cpp-tiered/build-fast/bin/llama-server.*18081" 2>/dev/null; sleep 2
  cd $REPO
  git checkout -- common/speculative.cpp src/models/models.h src/models/qwen4exp.cpp 2>/dev/null
  git status --porcelain=v1 -b; echo REVERTED
  cmake --build build-fast --target llama-server -j 24 > /home/shootingsyh/hidden-mtp/logs/build_revert_profile_v3fix.log 2>&1; echo REBUILD_RC:$?
  systemctl --user start openclaw-llama.service
  for i in $(seq 1 60); do curl -s -m 2 http://127.0.0.1:18080/health | grep -q ok && break; sleep 2; done
  curl -s -m 3 http://127.0.0.1:18080/health; echo " prod health"
  echo ALL_DONE $(date)
}
trap cleanup EXIT
ps aux | grep -E "eval_q|roborun" | grep -v grep | head -2
/usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
cd $REPO; git status --porcelain=v1 -b
HEAD="LLAMA_MTP_HEAD_FILE=/home/shootingsyh/hidden-mtp/headA_r2_ft.bin"
build_arm() {
  label=$1; v3fix=$2
  echo "== BUILD $label v3fix=$v3fix $(date)"
  cd $REPO
  git checkout -- common/speculative.cpp src/models/models.h src/models/qwen4exp.cpp
  git apply /home/shootingsyh/hidden-mtp/probe_nokv/combined-head-probe.patch || { echo COMBINED_FAIL; exit 1; }
  if [ "$v3fix" = 1 ]; then
    $PY /home/shootingsyh/hidden-mtp/profile_v3fix/edit_v3fix_delta.py || { echo DELTA_FAIL; exit 1; }
  fi
  $PY /home/shootingsyh/hidden-mtp/profile/edit_spec.py || { echo EDIT_FAIL; exit 1; }
  cmake --build build-fast --target llama-server -j 24 > /home/shootingsyh/hidden-mtp/logs/build_profile_v3fix_$label.log 2>&1
  rc=$?; echo BUILD_RC:$rc; tail -2 /home/shootingsyh/hidden-mtp/logs/build_profile_v3fix_$label.log
  [ $rc -eq 0 ] || { echo BUILD_FAIL_ABORT; exit 1; }
  cd /home/shootingsyh/hidden-mtp
}
run_server() {
  label=$1; ctx=$2; shift 2
  echo "== RUN $label ctx=$ctx $(date) bench: $*"
  ps aux | grep -E "eval_q|roborun" | grep -v grep | head -1
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
  env LLAMA_MTP_TIMING=1 LLAMA_KV_TIERED=1 LLAMA_INDEXER_SPLIT=1 $HEAD \
    $REPO/build-fast/bin/llama-server \
    -m /home/shootingsyh/models/qwen4_35b_a3b/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
    -c $ctx --parallel 4 -kvu -ctk q8_0 -ctv q8_0 -ngl 99 -fa on \
    --spec-type draft-mtp --spec-draft-n-max 2 --port 18081 --host 127.0.0.1 \
    > profile_v3fix/server_$label.log 2>&1 &
  SRV=$!
  for i in $(seq 1 120); do kill -0 $SRV 2>/dev/null || { echo SERVER_DIED; break; }; curl -s -m 2 http://127.0.0.1:18081/health | grep -q ok && break; sleep 2; done
  curl -s -m 2 http://127.0.0.1:18081/health; echo " $label health"
  $PY "$@"; echo BENCH_RC:$?
  echo "-- invalid-nextn count $label: $(grep -c 'invalid nextn' profile_v3fix/server_$label.log)"
  echo "-- mtp-timing $label"; grep -E "mtp-timing" profile_v3fix/server_$label.log
  kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; sleep 2
}
run_nsys() {
  label=$1
  echo "== NSYS $label $(date)"
  ps aux | grep -E "eval_q|roborun" | grep -v grep | head -1
  env LLAMA_MTP_TIMING=1 LLAMA_KV_TIERED=1 LLAMA_INDEXER_SPLIT=1 $HEAD \
    nsys profile --trace=cuda,nvtx --cuda-flush-interval=50 --delay=16 --sample=none --cpuctxsw=none \
    --output=/home/shootingsyh/hidden-mtp/profile_v3fix/$label --force-overwrite=true \
    $REPO/build-fast/bin/llama-server \
    -m /home/shootingsyh/models/qwen4_35b_a3b/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
    -c 262144 --parallel 4 -kvu -ctk q8_0 -ctv q8_0 -ngl 99 -fa on \
    --spec-type draft-mtp --spec-draft-n-max 2 --port 18081 --host 127.0.0.1 \
    > profile_v3fix/server_$label.log 2>&1 &
  SRV=$!
  for i in $(seq 1 150); do kill -0 $SRV 2>/dev/null || { echo SERVER_DIED; break; }; curl -s -m 2 http://127.0.0.1:18081/health | grep -q ok && break; sleep 2; done
  curl -s -m 2 http://127.0.0.1:18081/health; echo " $label health"
  $PY profile/bench2.py $label 32768 1024; echo BENCH_RC:$?
  echo "-- invalid-nextn count $label: $(grep -c 'invalid nextn' profile_v3fix/server_$label.log)"
  echo "-- mtp-timing $label"; grep -E "mtp-timing" profile_v3fix/server_$label.log | tail -4
  kill -INT $SRV 2>/dev/null
  for i in $(seq 1 60); do kill -0 $SRV 2>/dev/null || break; sleep 2; done
  kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; sleep 2
  ls -la profile_v3fix/$label.nsys-rep 2>/dev/null
  nsys export --type sqlite --force-overwrite=true \
    --output=/home/shootingsyh/hidden-mtp/profile_v3fix/$label.sqlite \
    /home/shootingsyh/hidden-mtp/profile_v3fix/$label.nsys-rep > /dev/null 2>&1; echo EXPORT_RC:$?
  $PY profile/analyze_nsys.py profile_v3fix/$label.sqlite > profile_v3fix/$label.analysis.txt 2>&1; echo ANALYZE_RC:$?
  cat profile_v3fix/$label.analysis.txt
}
build_arm v3fix_a 1
systemctl --user stop openclaw-llama.service; sleep 3
run_server v3fix_a_32k 262144 profile/bench.py v3fix_a_32k
run_server v3fix_a_128k 262144 profile/bench2.py v3fix_a_128k 131072 1024
run_nsys v3fix_a_nsys32k
build_arm v1 0
run_server v1_32k 262144 profile/bench.py v1_32k
run_server v1_128k 262144 profile/bench2.py v1_128k 131072 1024
run_nsys v1_nsys32k
build_arm v3fix_b 1
run_server v3fix_b_32k 262144 profile/bench.py v3fix_b_32k
run_server v3fix_b_128k 262144 profile/bench2.py v3fix_b_128k 131072 1024
echo VARIANTS_DONE $(date)

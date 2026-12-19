#!/bin/bash
cd /home/shootingsyh/hidden-mtp
mkdir -p chunk logs
exec > logs/chunk4.log 2>&1
echo START $(date)
PY=$HOME/.venv/bin/python3
cd /home/shootingsyh/llama.cpp-tiered
if [ -n "$(git status --porcelain)" ]; then echo REPO_DIRTY_ABORT; git status --porcelain=v1 -b; exit 1; fi
cleanup() {
  echo CLEANUP $(date)
  pkill -f "llama.cpp-tiered/build-fast/bin/llama-server.*18081" 2>/dev/null; sleep 2
  cd /home/shootingsyh/llama.cpp-tiered
  git checkout -- common/speculative.cpp src/models/qwen4exp.cpp src/llama-kv-cache.cpp ggml/src/ggml-cuda/internal-ops.cu 2>/dev/null
  git status --porcelain=v1 -b; echo REVERTED
  cmake --build build-fast --target llama-server -j 24 > /home/shootingsyh/hidden-mtp/logs/build_revert_chunk4.log 2>&1; echo REBUILD_RC:$?
  systemctl --user start openclaw-llama.service
  for i in $(seq 1 60); do curl -s -m 2 http://127.0.0.1:18080/health | grep -q ok && break; sleep 2; done
  curl -s -m 3 http://127.0.0.1:18080/health; echo " prod health"
  curl -s -m 2 http://127.0.0.1:18081/health; echo " p18081 rc$?"
  echo ALL_DONE $(date)
}
trap cleanup EXIT
ps aux | grep -E "eval_q|roborun|td100" | grep -v grep | head -5
/usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
git apply /home/shootingsyh/hidden-mtp/hidden-head-integration-v3.patch && echo PATCH_V3_APPLIED || exit 1
git apply /home/shootingsyh/hidden-mtp/d2hfix/d2h-v3fix-delta.patch && echo PATCH_FIX_APPLIED || exit 1
git apply /home/shootingsyh/hidden-mtp/d2h_close/d2h-close-gate.patch && echo PATCH_GATE_APPLIED || exit 1
git apply /home/shootingsyh/hidden-mtp/stagea/stagea-queue-ahead.patch && echo PATCH_STAGEA_APPLIED || exit 1
cp /home/shootingsyh/hidden-mtp/stagea/speculative.cpp common/speculative.cpp
cp /home/shootingsyh/hidden-mtp/stagea/qwen4exp.cpp src/models/qwen4exp.cpp
$PY /home/shootingsyh/hidden-mtp/chunk/edit_reasons.py || exit 1
$PY /home/shootingsyh/hidden-mtp/chunk/edit_sizing.py || exit 1
$PY /home/shootingsyh/hidden-mtp/chunk/edit_tempforce.py || exit 1
$PY /home/shootingsyh/hidden-mtp/chunk/edit_retry.py || exit 1
build() {
  cmake --build build-fast --target llama-server -j 24 > /home/shootingsyh/hidden-mtp/logs/build_chunk4_$1.log 2>&1
  echo BUILD_$1_RC:$?; tail -2 /home/shootingsyh/hidden-mtp/logs/build_chunk4_$1.log
}
build A || exit 1
cd /home/shootingsyh/hidden-mtp
systemctl --user stop openclaw-llama.service; sleep 3
run_one() {
  label=$1; chunk=$2; ovf=$3; bench=${4:-bench_chunk.py}
  echo "== RUN $label chunk=$chunk ovf=$ovf bench=$bench $(date)"
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
  env -u LLAMA_MTP_HEAD_D2H -u LLAMA_MTP_QUEUE_AHEAD -u LLAMA_KV_TIERED_CACHE_ROWS -u LLAMA_KV_TIERED_OVF_ROWS \
    LLAMA_KV_TIERED=1 LLAMA_INDEXER_SPLIT=1 LLAMA_KV_TIERED_CHUNK_GROUPS=$chunk LLAMA_KV_TIERED_OVF_ROWS=$ovf \
    LLAMA_MTP_HEAD_FILE=/home/shootingsyh/hidden-mtp/headA_r2_ft.bin \
    /home/shootingsyh/llama.cpp-tiered/build-fast/bin/llama-server \
    -m /home/shootingsyh/models/qwen4_35b_a3b/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
    -c 262144 --parallel 4 -kvu -ctk q8_0 -ctv q8_0 -ngl 99 -fa on \
    --spec-type draft-mtp --spec-draft-n-max 2 --port 18081 --host 127.0.0.1 \
    > chunk/server_$label.log 2>&1 &
  SRV=$!
  for i in $(seq 1 120); do kill -0 $SRV 2>/dev/null || { echo SERVER_DIED; break; }; curl -s -m 2 http://127.0.0.1:18081/health | grep -q ok && break; sleep 2; done
  curl -s -m 2 http://127.0.0.1:18081/health; echo " $label health"
  $PY chunk/$bench $label; echo BENCH_RC:$?
  kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; sleep 2
  echo "== $label overflow summary lines=$(grep -c 'overflowed past' chunk/server_$label.log)"
  awk '/overflowed past/{for(i=1;i<=NF;i++) if($i=="entries") s+=$(i-1)} END{print "overflow_entries_total", s+0}' chunk/server_$label.log
  grep "overflowed past" chunk/server_$label.log | tail -12
}
run_one c16retrya 16 49152
run_one c16retryb 16 49152
run_one c8retrya 8 49152
run_one c8retryb 8 49152
run_one c4retrya 4 49152
run_one c4retryb 4 49152
run_one c16retry_128 16 49152 bench_chunk128.py
run_one c8retry_128 8 49152 bench_chunk128.py
run_one c4retry_128 4 49152 bench_chunk128.py
echo RUNS_DONE $(date)

#!/bin/bash
cd /home/shootingsyh/hidden-mtp
mkdir -p divergence logs
exec > logs/divergence4.log 2>&1
echo START $(date)
PY=$HOME/.venv/bin/python3
cleanup() {
  echo CLEANUP $(date)
  pkill -f "llama.cpp-tiered/build-fast/bin/llama-server.*18081" 2>/dev/null; sleep 2
  cd /home/shootingsyh/llama.cpp-tiered
  git checkout -- common/speculative.cpp src/models/qwen4exp.cpp common/sampling.cpp 2>/dev/null
  git status --porcelain=v1 -b; echo REVERTED
  cmake --build build-fast --target llama-server -j 24 > /home/shootingsyh/hidden-mtp/logs/build_revert_divergence4.log 2>&1; echo REBUILD_RC:$?
  systemctl --user start openclaw-llama.service
  for i in $(seq 1 60); do curl -s -m 2 http://127.0.0.1:18080/health | grep -q ok && break; sleep 2; done
  curl -s -m 3 http://127.0.0.1:18080/health; echo " prod health"
  echo ALL_DONE $(date)
}
trap cleanup EXIT
ps aux | grep -E "eval_q|roborun|td100" | grep -v grep | head -2
/usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
cd /home/shootingsyh/llama.cpp-tiered
git status --porcelain=v1 -b
git apply /home/shootingsyh/hidden-mtp/hidden-head-integration-v3.patch && echo PATCH_V3_APPLIED || exit 1
git apply /home/shootingsyh/hidden-mtp/d2hfix/d2h-v3fix-delta.patch && echo PATCH_FIX_APPLIED || exit 1
git apply /home/shootingsyh/hidden-mtp/d2h_close/d2h-close-gate.patch && echo PATCH_GATE_APPLIED || exit 1
git apply /home/shootingsyh/hidden-mtp/stagea/stagea-queue-ahead.patch && echo PATCH_STAGEA_APPLIED || exit 1
cp /home/shootingsyh/hidden-mtp/stagea/speculative.cpp common/speculative.cpp
cp /home/shootingsyh/hidden-mtp/stagea/qwen4exp.cpp src/models/qwen4exp.cpp
git apply /home/shootingsyh/hidden-mtp/divergence/verify-trace.patch && echo PATCH_VTRACE_APPLIED || exit 1
$PY /home/shootingsyh/hidden-mtp/divergence/edit_draft_margin.py common/speculative.cpp || exit 1
md5sum common/speculative.cpp src/models/qwen4exp.cpp common/sampling.cpp
cmake --build build-fast --target llama-server -j 24 > /home/shootingsyh/hidden-mtp/logs/build_divergence4.log 2>&1
BUILD_RC=$?
echo BUILD_RC:$BUILD_RC; tail -3 /home/shootingsyh/hidden-mtp/logs/build_divergence4.log
[ "$BUILD_RC" = "0" ] || { echo BUILD_FAILED_ABORT; exit 1; }
cd /home/shootingsyh/hidden-mtp
systemctl --user stop openclaw-llama.service; sleep 3
run_one() {
  label=$1; shift
  echo "== RUN $label $(date)"
  ps aux | grep -E "eval_q|roborun|td100" | grep -v grep | head -1
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
  env -u LLAMA_MTP_HEAD_D2H -u LLAMA_KV_TIERED -u LLAMA_INDEXER_SPLIT -u LLAMA_KV_TIERED_OVF_ROWS LLAMA_MTP_QUEUE_AHEAD=0 "$@" \
    LLAMA_MTP_HEAD_FILE=/home/shootingsyh/hidden-mtp/headA_r2_ft.bin LLAMA_MTP_HEAD_DEBUG=1 LLAMA_VERIFY_TRACE=1 \
    /home/shootingsyh/llama.cpp-tiered/build-fast/bin/llama-server \
    -m /home/shootingsyh/models/qwen4_35b_a3b/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
    -c 262144 --parallel 4 -kvu -ctk q8_0 -ctv q8_0 -ngl 99 -fa on \
    --spec-type draft-mtp --spec-draft-n-max 2 --port 18081 --host 127.0.0.1 \
    > divergence/server_div_$label.log 2>&1 &
  SRV=$!
  for i in $(seq 1 120); do kill -0 $SRV 2>/dev/null || { echo SERVER_DIED; break; }; curl -s -m 2 http://127.0.0.1:18081/health | grep -q ok && break; sleep 2; done
  curl -s -m 2 http://127.0.0.1:18081/health; echo " $label health"
  $PY divergence/bench_one.py $label; echo BENCH_RC:$?
  kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; sleep 2
  echo "== $label trace counts"; grep -c "^vtrace" divergence/server_div_$label.log; grep -c "^head draft" divergence/server_div_$label.log
}
run_one nocache1 LLAMA_KV_TIERED=1 LLAMA_INDEXER_SPLIT=1 LLAMA_KV_TIERED_CACHE_ROWS=0
run_one nocache2 LLAMA_KV_TIERED=1 LLAMA_INDEXER_SPLIT=1 LLAMA_KV_TIERED_CACHE_ROWS=0
run_one bigcache1 LLAMA_KV_TIERED=1 LLAMA_INDEXER_SPLIT=1 LLAMA_KV_TIERED_CACHE_ROWS=32768 LLAMA_KV_TIERED_OVF_ROWS=1048576
run_one bigcache2 LLAMA_KV_TIERED=1 LLAMA_INDEXER_SPLIT=1 LLAMA_KV_TIERED_CACHE_ROWS=32768 LLAMA_KV_TIERED_OVF_ROWS=1048576
echo RUNS_DONE $(date)

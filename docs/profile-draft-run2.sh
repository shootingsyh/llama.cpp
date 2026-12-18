#!/bin/bash
cd /home/shootingsyh/hidden-mtp
exec > logs/profile_draft2.log 2>&1
echo START $(date)
PY=$HOME/.venv/bin/python3
cleanup() {
  echo CLEANUP $(date)
  pkill -f "llama.cpp-tiered/build-fast/bin/llama-server.*18081" 2>/dev/null; sleep 2
  cd /home/shootingsyh/llama.cpp-tiered
  git checkout -- common/speculative.cpp src/models/models.h src/models/qwen4exp.cpp 2>/dev/null
  git status --porcelain=v1 -b; echo REVERTED
  cmake --build build-fast --target llama-server -j 24 > /home/shootingsyh/hidden-mtp/logs/build_revert_profile2.log 2>&1; echo REBUILD_RC:$?
  systemctl --user start openclaw-llama.service
  for i in $(seq 1 60); do curl -s -m 2 http://127.0.0.1:18080/health | grep -q ok && break; sleep 2; done
  curl -s -m 3 http://127.0.0.1:18080/health; echo " prod health"
  echo ALL_DONE $(date)
}
trap cleanup EXIT
ps aux | grep -E "eval_q" | grep -v grep | head -2
/usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
cd /home/shootingsyh/llama.cpp-tiered
git status --porcelain=v1 -b
git apply /home/shootingsyh/hidden-mtp/probe_nokv/combined-head-probe.patch && echo PATCH_APPLIED
$PY /home/shootingsyh/hidden-mtp/profile/edit_spec.py || { echo EDIT_FAILED; exit 1; }
cmake --build build-fast --target llama-server -j 24 > /home/shootingsyh/hidden-mtp/logs/build_profile2.log 2>&1
echo BUILD_RC:$?; tail -3 /home/shootingsyh/hidden-mtp/logs/build_profile2.log
grep -q "BUILD_RC:0" /home/shootingsyh/hidden-mtp/logs/profile_draft2.log || { echo BUILD_FAILED_ABORT; exit 1; }
cd /home/shootingsyh/hidden-mtp
systemctl --user stop openclaw-llama.service; sleep 3
HEAD="LLAMA_MTP_HEAD_FILE=/home/shootingsyh/hidden-mtp/headA_r2_ft.bin"
run_variant() {
  label=$1; ctx=$2; target=$3; gen=$4; shift 4
  echo "== VARIANT $label ctx=$ctx target=$target gen=$gen $(date) env: $*"
  ps aux | grep -E "eval_q" | grep -v grep | head -1
  env LLAMA_MTP_TIMING=1 LLAMA_KV_TIERED=1 LLAMA_INDEXER_SPLIT=1 $HEAD "$@" \
    /home/shootingsyh/llama.cpp-tiered/build-fast/bin/llama-server \
    -m /home/shootingsyh/models/qwen4_35b_a3b/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
    -c $ctx --parallel 4 -kvu -ctk q8_0 -ctv q8_0 -ngl 99 -fa on \
    --spec-type draft-mtp --spec-draft-n-max 2 --port 18081 --host 127.0.0.1 \
    > profile/server_$label.log 2>&1 &
  SRV=$!
  for i in $(seq 1 120); do curl -s -m 2 http://127.0.0.1:18081/health | grep -q ok && break; sleep 2; done
  curl -s -m 2 http://127.0.0.1:18081/health; echo " $label health"
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.used --format=csv,noheader
  $PY profile/bench2.py $label $target $gen; echo BENCH_RC:$?
  grep -E "mtp-timing" profile/server_$label.log | tail -4
  grep -E "tiered cache stats" profile/server_$label.log | tail -3
  kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; sleep 2
}
run_variant head_128k_pool262k 262144 131072 1024 LLAMA_KV_TIERED_CACHE_STATS=1
run_variant head_32k_pool1m 1048576 32768 1024 LLAMA_KV_TIERED_CACHE_STATS=1
run_variant head_128k_pool1m 1048576 131072 1024 LLAMA_KV_TIERED_CACHE_STATS=1
run_variant head_256k_pool1m 1048576 260000 512 LLAMA_KV_TIERED_CACHE_STATS=1
run_variant head_nograph_stats 262144 32768 1024 GGML_CUDA_DISABLE_GRAPHS=1 LLAMA_KV_TIERED_CACHE_STATS=1
run_nsys() {
  label=$1; ctx=$2; target=$3; gen=$4
  echo "== VARIANT $label ctx=$ctx target=$target $(date)"
  env LLAMA_MTP_TIMING=1 LLAMA_KV_TIERED=1 LLAMA_INDEXER_SPLIT=1 $HEAD \
    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --output=/home/shootingsyh/hidden-mtp/profile/$label --force-overwrite=true \
    /home/shootingsyh/llama.cpp-tiered/build-fast/bin/llama-server \
    -m /home/shootingsyh/models/qwen4_35b_a3b/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
    -c $ctx --parallel 4 -kvu -ctk q8_0 -ctv q8_0 -ngl 99 -fa on \
    --spec-type draft-mtp --spec-draft-n-max 2 --port 18081 --host 127.0.0.1 \
    > profile/server_$label.log 2>&1 &
  SRV=$!
  for i in $(seq 1 150); do curl -s -m 2 http://127.0.0.1:18081/health | grep -q ok && break; sleep 2; done
  curl -s -m 2 http://127.0.0.1:18081/health; echo " $label health"
  $PY profile/bench2.py $label $target $gen; echo BENCH_RC:$?
  grep -E "mtp-timing" profile/server_$label.log | tail -3
  kill -INT $SRV 2>/dev/null
  for i in $(seq 1 60); do kill -0 $SRV 2>/dev/null || break; sleep 2; done
  kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; sleep 2
  ls -la profile/$label.nsys-rep 2>/dev/null
  nsys export --type sqlite --force-overwrite=true \
    --output=/home/shootingsyh/hidden-mtp/profile/$label.sqlite \
    /home/shootingsyh/hidden-mtp/profile/$label.nsys-rep > /dev/null 2>&1; echo EXPORT_RC:$?
  $PY profile/analyze_nsys.py profile/$label.sqlite > profile/$label.analysis.txt 2>&1; echo ANALYZE_RC:$?
  head -60 profile/$label.analysis.txt
}
run_nsys head_nsys32k 262144 32768 1024
run_nsys head_nsys128k_pool1m 1048576 131072 1024
echo VARIANTS_DONE $(date)

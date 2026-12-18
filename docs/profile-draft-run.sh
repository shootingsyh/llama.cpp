#!/bin/bash
cd /home/shootingsyh/hidden-mtp
exec > logs/profile_draft.log 2>&1
echo START $(date)
PY=$HOME/.venv/bin/python3
cleanup() {
  echo CLEANUP $(date)
  pkill -f "llama.cpp-tiered/build-fast/bin/llama-server.*18081" 2>/dev/null; sleep 2
  cd /home/shootingsyh/llama.cpp-tiered
  git checkout -- common/speculative.cpp src/models/models.h src/models/qwen4exp.cpp 2>/dev/null
  git status --porcelain=v1 -b; echo REVERTED
  cmake --build build-fast --target llama-server -j 24 > /home/shootingsyh/hidden-mtp/logs/build_revert_profile.log 2>&1; echo REBUILD_RC:$?
  systemctl --user start openclaw-llama.service
  for i in $(seq 1 60); do curl -s -m 2 http://127.0.0.1:18080/health | grep -q ok && break; sleep 2; done
  curl -s -m 3 http://127.0.0.1:18080/health; echo " prod health"
  echo ALL_DONE $(date)
}
trap cleanup EXIT
ps aux | grep -E "roborun|eval_q" | grep -v grep | head -3
/usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
grep -rn "GGML_CUDA_DISABLE_GRAPHS" /home/shootingsyh/llama.cpp-tiered/ggml/src/ggml-cuda/*.cu /home/shootingsyh/llama.cpp-tiered/ggml/src/ggml-cuda/*.cuh 2>/dev/null | head -3
cd /home/shootingsyh/llama.cpp-tiered
git status --porcelain=v1 -b
git apply /home/shootingsyh/hidden-mtp/probe_nokv/combined-head-probe.patch && echo PATCH_APPLIED
$PY /home/shootingsyh/hidden-mtp/profile/edit_spec.py || { echo EDIT_FAILED; exit 1; }
git diff --stat
cmake --build build-fast --target llama-server -j 24 > /home/shootingsyh/hidden-mtp/logs/build_profile.log 2>&1
echo BUILD_RC:$?; tail -3 /home/shootingsyh/hidden-mtp/logs/build_profile.log
[ "$?" = 0 ] || true
grep -q "BUILD_RC:0" /home/shootingsyh/hidden-mtp/logs/profile_draft.log || { echo BUILD_FAILED_ABORT; exit 1; }
cd /home/shootingsyh/hidden-mtp
systemctl --user stop openclaw-llama.service; sleep 3
run_variant() {
  label=$1; shift
  echo "== VARIANT $label $(date) env: $*"
  ps aux | grep -E "eval_q" | grep -v grep | head -2
  env LLAMA_MTP_TIMING=1 LLAMA_KV_TIERED_TIMING=1 "$@" \
    /home/shootingsyh/llama.cpp-tiered/build-fast/bin/llama-server \
    -m /home/shootingsyh/models/qwen4_35b_a3b/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
    -c 262144 --parallel 4 -kvu -ctk q8_0 -ctv q8_0 -ngl 99 -fa on \
    --spec-type draft-mtp --spec-draft-n-max 2 --port 18081 --host 127.0.0.1 \
    > profile/server_$label.log 2>&1 &
  SRV=$!
  for i in $(seq 1 90); do curl -s -m 2 http://127.0.0.1:18081/health | grep -q ok && break; sleep 2; done
  curl -s -m 2 http://127.0.0.1:18081/health; echo " $label health"
  $PY profile/bench.py $label; echo BENCH_RC:$?
  grep -E "mtp-timing" profile/server_$label.log | tail -3
  grep -E "tiered fill timing:" profile/server_$label.log | tail -2
  grep -E "tiered fill timing interval" profile/server_$label.log | tail -4
  kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; sleep 2
}
HEAD="LLAMA_MTP_HEAD_FILE=/home/shootingsyh/hidden-mtp/headA_r2_ft.bin"
run_variant head_tiered LLAMA_KV_TIERED=1 LLAMA_INDEXER_SPLIT=1 $HEAD
run_variant head_notiered LLAMA_INDEXER_SPLIT=1 $HEAD
run_variant head_cap64 LLAMA_KV_TIERED=1 LLAMA_INDEXER_SPLIT=1 LLAMA_MTP_DRAFT_TOP_POOL=64 $HEAD
run_variant base_tiered LLAMA_KV_TIERED=1 LLAMA_INDEXER_SPLIT=1
run_variant head_nograph LLAMA_KV_TIERED=1 LLAMA_INDEXER_SPLIT=1 GGML_CUDA_DISABLE_GRAPHS=1 $HEAD
echo "== VARIANT head_nsys $(date)"
env LLAMA_MTP_TIMING=1 LLAMA_KV_TIERED_TIMING=1 LLAMA_KV_TIERED=1 LLAMA_INDEXER_SPLIT=1 $HEAD \
  nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --output=/home/shootingsyh/hidden-mtp/profile/head_nsys --force-overwrite=true \
  /home/shootingsyh/llama.cpp-tiered/build-fast/bin/llama-server \
  -m /home/shootingsyh/models/qwen4_35b_a3b/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
  -c 262144 --parallel 4 -kvu -ctk q8_0 -ctv q8_0 -ngl 99 -fa on \
  --spec-type draft-mtp --spec-draft-n-max 2 --port 18081 --host 127.0.0.1 \
  > profile/server_head_nsys.log 2>&1 &
SRV=$!
for i in $(seq 1 120); do curl -s -m 2 http://127.0.0.1:18081/health | grep -q ok && break; sleep 2; done
curl -s -m 2 http://127.0.0.1:18081/health; echo " head_nsys health"
$PY profile/bench.py head_nsys; echo BENCH_RC:$?
grep -E "mtp-timing" profile/server_head_nsys.log | tail -3
kill -INT $SRV 2>/dev/null
for i in $(seq 1 60); do kill -0 $SRV 2>/dev/null || break; sleep 2; done
kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; sleep 2
ls -la profile/head_nsys* 2>/dev/null
nsys export --type sqlite --force-overwrite=true \
  --output=/home/shootingsyh/hidden-mtp/profile/head_nsys.sqlite \
  /home/shootingsyh/hidden-mtp/profile/head_nsys.nsys-rep 2>&1 | tail -3
$PY profile/analyze_nsys.py profile/head_nsys.sqlite
echo VARIANTS_DONE $(date)

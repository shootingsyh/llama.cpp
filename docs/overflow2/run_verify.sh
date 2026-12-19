#!/bin/bash
cd /home/shootingsyh/hidden-mtp
mkdir -p overflow2 logs
exec > logs/overflow_verify.log 2>&1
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
  cmake --build build-fast --target llama-server -j 24 > /home/shootingsyh/hidden-mtp/logs/build_revert_overflow_verify.log 2>&1; echo REBUILD_RC:$?
  systemctl --user start openclaw-llama.service
  for i in $(seq 1 60); do curl -s -m 2 http://127.0.0.1:18080/health | grep -q ok && break; sleep 2; done
  curl -s -m 3 http://127.0.0.1:18080/health; echo " prod health"
  curl -s -m 2 http://127.0.0.1:18081/health; echo " p18081 rc$?"
  echo ALL_DONE $(date)
}
trap cleanup EXIT
ps aux | grep -E "eval_q|roborun|td10" | grep -v grep | head -5
/usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
git apply /home/shootingsyh/hidden-mtp/hidden-head-integration-v3.patch && echo PATCH_V3_APPLIED || exit 1
git apply /home/shootingsyh/hidden-mtp/d2hfix/d2h-v3fix-delta.patch && echo PATCH_FIX_APPLIED || exit 1
git apply /home/shootingsyh/hidden-mtp/d2h_close/d2h-close-gate.patch && echo PATCH_GATE_APPLIED || exit 1
git apply /home/shootingsyh/hidden-mtp/stagea/stagea-queue-ahead.patch && echo PATCH_STAGEA_APPLIED || exit 1
cp /home/shootingsyh/hidden-mtp/stagea/speculative.cpp common/speculative.cpp
cp /home/shootingsyh/hidden-mtp/stagea/qwen4exp.cpp src/models/qwen4exp.cpp
$PY /home/shootingsyh/hidden-mtp/chunk/edit_default8.py || exit 1
$PY /home/shootingsyh/hidden-mtp/chunk/edit_retry_final.py || exit 1
$PY /home/shootingsyh/hidden-mtp/overflow2/edit_stats.py || exit 1
$PY /home/shootingsyh/hidden-mtp/overflow2/edit_ovf.py || exit 1
md5sum src/llama-kv-cache.cpp; echo 'fork committed kv md5 a0a38420ece983f28e7700cd5d876359'
cmake --build build-fast --target llama-server -j 24 > /home/shootingsyh/hidden-mtp/logs/build_overflow_verify.log 2>&1
echo BUILD_RC:$?; tail -3 /home/shootingsyh/hidden-mtp/logs/build_overflow_verify.log
[ -f build-fast/bin/llama-server ] || exit 1
cd /home/shootingsyh/hidden-mtp
systemctl --user stop openclaw-llama.service; sleep 3
run_one() {
  label=$1; chunk=$2; stats=$3; bench=$4; ctx=$5
  echo "== RUN $label chunk=$chunk stats=$stats bench=$bench ctx=$ctx $(date)"
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
  extra=()
  [ "$chunk" != none ] && extra+=(LLAMA_KV_TIERED_CHUNK_GROUPS=$chunk)
  [ "$stats" != none ] && extra+=(LLAMA_KV_TIERED_RESOLVE_STATS=$stats)
  env -u LLAMA_MTP_HEAD_D2H -u LLAMA_MTP_QUEUE_AHEAD -u LLAMA_KV_TIERED_CACHE_ROWS -u LLAMA_KV_TIERED_OVF_ROWS -u LLAMA_KV_TIERED_CHUNK_GROUPS -u LLAMA_KV_TIERED_RESOLVE_STATS \
    "${extra[@]}" \
    LLAMA_KV_TIERED=1 LLAMA_INDEXER_SPLIT=1 \
    LLAMA_MTP_HEAD_FILE=/home/shootingsyh/hidden-mtp/headA_r2_ft.bin \
    /home/shootingsyh/llama.cpp-tiered/build-fast/bin/llama-server \
    -m /home/shootingsyh/models/qwen4_35b_a3b/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
    -c $ctx --parallel 4 -kvu -ctk q8_0 -ctv q8_0 -ngl 99 -fa on \
    --spec-type draft-mtp --spec-draft-n-max 2 --port 18081 --host 127.0.0.1 \
    > overflow2/server_$label.log 2>&1 &
  SRV=$!
  for i in $(seq 1 150); do kill -0 $SRV 2>/dev/null || { echo SERVER_DIED; break; }; curl -s -m 2 http://127.0.0.1:18081/health | grep -q ok && break; sleep 2; done
  curl -s -m 2 http://127.0.0.1:18081/health; echo " $label health"
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
  $PY $bench $label; echo BENCH_RC:$?
  kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; sleep 2
  echo "== $label overflow summary lines=$(grep -c 'overflowed past' overflow2/server_$label.log) resolve_stats=$(grep -c resolve_stats overflow2/server_$label.log)"
  awk '/overflowed past/{for(i=1;i<=NF;i++) if($i=="entries") s+=$(i-1)} END{print "overflow_entries_total", s+0}' overflow2/server_$label.log
}
run_one fix32a none none chunk/bench_chunk.py 262144
run_one fix32b none none chunk/bench_chunk.py 262144
run_one fix128 none none chunk/bench_chunk128.py 262144
run_one fix256a none none overflow2/bench256.py 270336
run_one fix256b none none overflow2/bench256.py 270336
run_one fixdiag256 none 1 overflow2/bench256.py 270336
$PY overflow2/analyze.py overflow2/server_fixdiag256.log
echo RUNS_DONE $(date)

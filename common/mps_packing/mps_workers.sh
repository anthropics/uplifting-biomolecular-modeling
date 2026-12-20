#!/bin/bash
# Run K copies of a worker command on one GPU under CUDA MPS.
#
# Licensed under Apache-2.0.
#
# Usage:
#     K=<workers> WORKER_GB=<per-worker GB> bash mps_workers.sh '<command>'
#
# Each {W} in the command becomes the worker index 0..K-1. Use it to give each worker its own output
# path and seed or shard.
#
# MPS settings: the script unsets PYTORCH_CUDA_ALLOC_CONF and the MPS thread and memory limits, and
# expects the GPU in Default compute mode. Workers need these settings for outputs to match a
# single-process run.
#
# Memory estimate: if K * WORKER_GB + HEADROOM_GB (default 5% of GPU memory) exceeds GPU memory, the
# script prints a note and still launches. It exits with an error if any worker log reports running
# out of memory, as outputs may not be exact.
set -uo pipefail
K=${K:?number of workers}; CMD=${1:?worker command template}; WORKER_GB=${WORKER_GB:?per-worker device footprint GB}; HEADROOM_GB=${HEADROOM_GB:-}
TOTAL_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | awk '{printf "%.1f", $1/1024}')
[ -z "$HEADROOM_GB" ] && HEADROOM_GB=$(awk -v t="$TOTAL_GB" 'BEGIN{printf "%.1f", 0.05*t}')
NEED=$(awk -v k="$K" -v w="$WORKER_GB" -v h="$HEADROOM_GB" 'BEGIN{printf "%.1f", k*w+h}')
if awk -v n="$NEED" -v t="$TOTAL_GB" 'BEGIN{exit !(n>t)}'; then echo "[mps_workers] NOTE: K=$K x ${WORKER_GB} GB + ${HEADROOM_GB} GB headroom = ${NEED} GB > card ${TOTAL_GB} GB — the workers may not fit in this GPU's memory."; fi
command -v nvidia-cuda-mps-control > /dev/null || { echo "[mps_workers] nvidia-cuda-mps-control not found. It is needed to run several workers on one GPU."; exit 4; }
unset CUDA_MPS_ACTIVE_THREAD_PERCENTAGE CUDA_MPS_PINNED_DEVICE_MEM_LIMIT PYTORCH_CUDA_ALLOC_CONF
R=${MPS_DIR_ROOT:-}; [ -n "$R" ] || R=$(mktemp -d "${TMPDIR:-/tmp}/mps_XXXXXX") || { echo "[mps_workers] cannot create a private MPS directory under ${TMPDIR:-/tmp}"; exit 5; }
D=$R/run_$(date +%s)_$$; mkdir -p "$D/pipe" "$D/log"
export CUDA_MPS_PIPE_DIRECTORY=$D/pipe CUDA_MPS_LOG_DIRECTORY=$D/log
nvidia-cuda-mps-control -d || { echo "[mps_workers] MPS control daemon failed to start"; exit 5; }
trap 'echo quit | timeout 30 nvidia-cuda-mps-control > /dev/null 2>&1' EXIT  # Stop the daemon after Ctrl-C too.
sleep 1; echo "[mps_workers] MPS daemon up (pipe $D/pipe); launching K=$K workers; card ${TOTAL_GB} GB, budget ${NEED} GB"
pids=(); logs=(); t0=$(date +%s)
for W in $(seq 0 $((K - 1))); do
  c=${CMD//\{W\}/$W}; log="${LOG_DIR:-.}/mps_worker_$W.log"; echo "[mps_workers] worker $W: $c"
  bash -c "$c" > "$log" 2>&1 & pids+=($!); logs+=("$log")
done
rc_all=0
for i in "${!pids[@]}"; do wait "${pids[$i]}"; rc=$?; echo "[mps_workers] worker $i rc=$rc"; [ $rc -ne 0 ] && rc_all=$rc; done
echo "[mps_workers] all workers done in $(( $(date +%s) - t0 )) s; stopping MPS daemon"
if grep -l -i -E "out of memory|OutOfMemoryError" "${logs[@]}" > /dev/null 2>&1; then echo "[mps_workers] WARNING: OOM text found in a worker log, so the results may be affected. Use fewer workers."; rc_all=6; fi
exit $rc_all

#!/bin/bash
# 8-card BW1101 host. Run here after warmup and before benchmarking.
set -eu
cd "$(dirname "$0")"
count=0
for cmd in /proc/[0-9]*/cmdline;do
 dir=${cmd%/*}
 test "$(readlink "$dir/cwd" 2>/dev/null)" = "$PWD" || continue
 name=$(tr -d '\0' <"$cmd" 2>/dev/null) || continue
 case "$name" in
 VLLM::Worker_DP[01]_TP[01]_EP[0-3]|VLLM::EngineCore_DP[01]) node=0;;
 VLLM::Worker_DP[23]_TP[01]_EP[4-7]|VLLM::EngineCore_DP[23]) node=1;;
 *) continue;;
 esac
 taskset -apc "$(cat /sys/devices/system/node/node$node/cpulist)" "${dir##*/}" | tail -1
 count=$((count+1))
done
test "$count" = 12

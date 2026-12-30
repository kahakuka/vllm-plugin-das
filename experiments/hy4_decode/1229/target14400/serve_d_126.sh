#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python3 lease.py check
[[ ${D_K:-5} == 5 ]] || exit 2
export HY4_D_1228_ROOT="$PWD"
export P_NODE_IP=10.243.1.5
export D_NODE_IP=10.243.1.5
export HCU_ADAPTER_HOST=vllm
export VLLM_PLUGINS=hcu_adapter
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
if [[ ${D_DP:-16} == 8 && ${D_TP:-1} == 1 ]]; then export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7; fi
export NCCL_SOCKET_IFNAME=roce01
export GLOO_SOCKET_IFNAME=roce01
export ROCSHMEM_GDR_DISABLE_XDP=1
export DEEP_EP_NORMAL_MNVL=1
export GPU_MAX_HW_QUEUES="${D_QUEUES:-4}"
export VLLM_HCU_USE_CUSTOM_OPS=1
export TOKENIZERS_PARALLELISM=false


export VLLM_HOST_IP="$D_NODE_IP"
export HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES=hy4-ct-w4a8,hy4-vl,hy4-dfly,hy4-pcp-dfly
export VLLM_DEEPEP_BUFFER_SIZE_MB=4096
export HCU_VLLM_HY4_IHC_LAUNCH="${HCU_VLLM_HY4_IHC_LAUNCH:-1}"
export HCU_VLLM_HY4_DENSE_FUSION="${HCU_VLLM_HY4_DENSE_FUSION:-1}"
export HCU_VLLM_HY4_FUSED_ROUTING="${HCU_VLLM_HY4_FUSED_ROUTING:-1}"
export VLLM_HCU_ENABLE_BYTELEVEL_DETOKENIZER_TAIL="${D_TAIL:-0}"
if [[ "${D_TAIL:-0}" == 1 ]]; then
  export HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES="${HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES},bytelevel-prompt-tail"
fi
export HCU_VLLM_HY4_LL_TUNING=1
export HCU_VLLM_HY4_STANDARD_DECODE_GRAPH=1
export VLLM_USE_BREAKABLE_CUDAGRAPH=1
D_COMPILATION_CONFIG=${D_COMPILATION_CONFIG:-'{"mode":0,"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,2,4,6,12,18,24,30,36,42,48,54,60,66]}'}
export PYTHONPATH="$PWD/${D_OVERLAY:-overlay}"
if [[ "$D_OVERLAY" == wide72 ]]; then bash preflight72.sh; fi
if [[ "$D_OVERLAY" == hipc72 ]]; then bash probes72.sh; fi
if [[ "$D_OVERLAY" == mid72 ]]; then bash preflight_mid.sh; fi
if [[ "$D_OVERLAY" == hybrid72 ]]; then bash preflight_hybrid.sh; fi
if [[ "$D_OVERLAY" == tiled72 ]]; then
  bash preflight_hybrid.sh
  grep -q "^verified mask72" logs/check_tiled72.log
fi
if [[ "$D_OVERLAY" == tiled72 && ! -e logs/check_value.log ]]; then bash preflight_value.sh; fi
if [[ "$D_OVERLAY" == vproj72 || "$D_OVERLAY" == group54 || "$D_OVERLAY" == pair54 || "$D_OVERLAY" == forward54 || "$D_OVERLAY" == dual54 || "$D_OVERLAY" == rope60 || "$D_OVERLAY" == peer60 || "$D_OVERLAY" == join60 || "$D_OVERLAY" == pack60 || "$D_OVERLAY" == joinpack60 || "$D_OVERLAY" == join66 || "$D_OVERLAY" == wide9 || "$D_OVERLAY" == diag66 || "$D_OVERLAY" == qp66 || "$D_OVERLAY" == qwide60 || "$D_OVERLAY" == qwide66 || "$D_OVERLAY" == full60 || "$D_OVERLAY" == pipe60 || "$D_OVERLAY" == rotary60 || "$D_OVERLAY" == aux60 || "$D_OVERLAY" == prefetch60 || "$D_OVERLAY" == reserve60 || "$D_OVERLAY" == return60 || "$D_OVERLAY" == return66 || "$D_OVERLAY" == banks60 || "$D_OVERLAY" == banks66 || "$D_OVERLAY" == focus60 || "$D_OVERLAY" == focus66 || "$D_OVERLAY" == exchange60 || "$D_OVERLAY" == focus72 || "$D_OVERLAY" == trace72 || "$D_OVERLAY" == notify60 || "$D_OVERLAY" == notify66 || "$D_OVERLAY" == scatter60 || "$D_OVERLAY" == watch72 || "$D_OVERLAY" == stable60 || "$D_OVERLAY" == stable66 || "$D_OVERLAY" == direct66 || "$D_OVERLAY" == direct60 || "$D_OVERLAY" == joint66 || "$D_OVERLAY" == duo60 || "$D_OVERLAY" == joint72 || "$D_OVERLAY" == side72 || "$D_OVERLAY" == mix60 || "$D_OVERLAY" == front72 || "$D_OVERLAY" == front66 || "$D_OVERLAY" == front60 || "$D_OVERLAY" == frontmm72 || "$D_OVERLAY" == gaps72 || "$D_OVERLAY" == feed72 || "$D_OVERLAY" == pace72 || "$D_OVERLAY" == jointmm72 || "$D_OVERLAY" == ahead72 || "$D_OVERLAY" == vocab72 || "$D_OVERLAY" == short72 || "$D_OVERLAY" == link72 || "$D_OVERLAY" == return72 || "$D_OVERLAY" == rapid72 || "$D_OVERLAY" == swift72 || "$D_OVERLAY" == twin72 || "$D_OVERLAY" == lead72 || "$D_OVERLAY" == mergecast72 || "$D_OVERLAY" == sum72 || "$D_OVERLAY" == slots72 || "$D_OVERLAY" == castslots72 || "$D_OVERLAY" == localq72 || "$D_OVERLAY" == act72 || "$D_OVERLAY" == double72 || "$D_OVERLAY" == coreq72 || "$D_OVERLAY" == blend72 || "$D_OVERLAY" == shard72 || "$D_OVERLAY" == lean60 || "$D_OVERLAY" == high66 ]]; then
  bash preflight_hybrid.sh
  grep -q "^verified mask72" logs/check_tiled72.log
  grep -q "^verified vproj72" logs/check_value.log
fi
if [[ "$D_OVERLAY" == group54 || "$D_OVERLAY" == pair54 || "$D_OVERLAY" == forward54 || "$D_OVERLAY" == dual54 || "$D_OVERLAY" == rope60 || "$D_OVERLAY" == peer60 || "$D_OVERLAY" == join60 || "$D_OVERLAY" == pack60 || "$D_OVERLAY" == joinpack60 || "$D_OVERLAY" == join66 || "$D_OVERLAY" == wide9 || "$D_OVERLAY" == diag66 || "$D_OVERLAY" == qp66 || "$D_OVERLAY" == qwide60 || "$D_OVERLAY" == qwide66 || "$D_OVERLAY" == full60 || "$D_OVERLAY" == pipe60 || "$D_OVERLAY" == rotary60 || "$D_OVERLAY" == aux60 || "$D_OVERLAY" == prefetch60 || "$D_OVERLAY" == reserve60 || "$D_OVERLAY" == return60 || "$D_OVERLAY" == return66 || "$D_OVERLAY" == banks60 || "$D_OVERLAY" == banks66 || "$D_OVERLAY" == focus60 || "$D_OVERLAY" == focus66 || "$D_OVERLAY" == exchange60 || "$D_OVERLAY" == focus72 || "$D_OVERLAY" == trace72 || "$D_OVERLAY" == notify60 || "$D_OVERLAY" == notify66 || "$D_OVERLAY" == scatter60 || "$D_OVERLAY" == watch72 || "$D_OVERLAY" == stable60 || "$D_OVERLAY" == stable66 || "$D_OVERLAY" == direct66 || "$D_OVERLAY" == direct60 || "$D_OVERLAY" == joint66 || "$D_OVERLAY" == duo60 || "$D_OVERLAY" == joint72 || "$D_OVERLAY" == side72 || "$D_OVERLAY" == mix60 || "$D_OVERLAY" == front72 || "$D_OVERLAY" == front66 || "$D_OVERLAY" == front60 || "$D_OVERLAY" == frontmm72 || "$D_OVERLAY" == gaps72 || "$D_OVERLAY" == feed72 || "$D_OVERLAY" == pace72 || "$D_OVERLAY" == jointmm72 || "$D_OVERLAY" == ahead72 || "$D_OVERLAY" == vocab72 || "$D_OVERLAY" == short72 || "$D_OVERLAY" == link72 || "$D_OVERLAY" == return72 || "$D_OVERLAY" == rapid72 || "$D_OVERLAY" == swift72 || "$D_OVERLAY" == twin72 || "$D_OVERLAY" == lead72 || "$D_OVERLAY" == mergecast72 || "$D_OVERLAY" == sum72 || "$D_OVERLAY" == slots72 || "$D_OVERLAY" == castslots72 || "$D_OVERLAY" == localq72 || "$D_OVERLAY" == act72 || "$D_OVERLAY" == double72 || "$D_OVERLAY" == coreq72 || "$D_OVERLAY" == blend72 || "$D_OVERLAY" == shard72 || "$D_OVERLAY" == lean60 || "$D_OVERLAY" == high66 ]]; then
  cmp ihc_group.py "$D_OVERLAY/hcu_vllm_das/ihc_group.py"
  grep -q '^validated' logs/tune54.log
  for m in 24 27 30 36; do grep -q '^verified' logs/group$m.log; done
fi
if [[ "$D_OVERLAY" == group54 && ! -e logs/heads48.log ]]; then bash preflight_heads.sh; fi
if [[ "$D_OVERLAY" == group54 && ! -e logs/check_pair.log ]]; then
  bash preflight_width.sh &
  width_pid=$!
  PYTHONPATH="$PWD/group54" HIP_VISIBLE_DEVICES=9 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none timeout 95 python3 -u check_pair.py >logs/check_pair.log 2>&1 || echo "Exclude pair_rms"
  wait "$width_pid"
fi
if [[ "$D_OVERLAY" == pair54 || "$D_OVERLAY" == forward54 || "$D_OVERLAY" == dual54 || "$D_OVERLAY" == rope60 || "$D_OVERLAY" == peer60 || "$D_OVERLAY" == join60 || "$D_OVERLAY" == pack60 || "$D_OVERLAY" == joinpack60 || "$D_OVERLAY" == join66 || "$D_OVERLAY" == wide9 || "$D_OVERLAY" == diag66 || "$D_OVERLAY" == qp66 || "$D_OVERLAY" == qwide60 || "$D_OVERLAY" == qwide66 || "$D_OVERLAY" == full60 || "$D_OVERLAY" == pipe60 || "$D_OVERLAY" == rotary60 || "$D_OVERLAY" == aux60 || "$D_OVERLAY" == prefetch60 || "$D_OVERLAY" == reserve60 || "$D_OVERLAY" == return60 || "$D_OVERLAY" == return66 || "$D_OVERLAY" == banks60 || "$D_OVERLAY" == banks66 || "$D_OVERLAY" == focus60 || "$D_OVERLAY" == focus66 || "$D_OVERLAY" == exchange60 || "$D_OVERLAY" == focus72 || "$D_OVERLAY" == trace72 || "$D_OVERLAY" == notify60 || "$D_OVERLAY" == notify66 || "$D_OVERLAY" == scatter60 || "$D_OVERLAY" == watch72 || "$D_OVERLAY" == stable60 || "$D_OVERLAY" == stable66 || "$D_OVERLAY" == direct66 || "$D_OVERLAY" == direct60 || "$D_OVERLAY" == joint66 || "$D_OVERLAY" == duo60 || "$D_OVERLAY" == joint72 || "$D_OVERLAY" == side72 || "$D_OVERLAY" == mix60 || "$D_OVERLAY" == front72 || "$D_OVERLAY" == front66 || "$D_OVERLAY" == front60 || "$D_OVERLAY" == frontmm72 || "$D_OVERLAY" == gaps72 || "$D_OVERLAY" == feed72 || "$D_OVERLAY" == pace72 || "$D_OVERLAY" == jointmm72 || "$D_OVERLAY" == ahead72 || "$D_OVERLAY" == vocab72 || "$D_OVERLAY" == short72 || "$D_OVERLAY" == link72 || "$D_OVERLAY" == return72 || "$D_OVERLAY" == rapid72 || "$D_OVERLAY" == swift72 || "$D_OVERLAY" == twin72 || "$D_OVERLAY" == lead72 || "$D_OVERLAY" == mergecast72 || "$D_OVERLAY" == sum72 || "$D_OVERLAY" == slots72 || "$D_OVERLAY" == castslots72 || "$D_OVERLAY" == localq72 || "$D_OVERLAY" == act72 || "$D_OVERLAY" == double72 || "$D_OVERLAY" == coreq72 || "$D_OVERLAY" == blend72 || "$D_OVERLAY" == shard72 || "$D_OVERLAY" == lean60 || "$D_OVERLAY" == high66 ]]; then
  cmp pair_rms.py "$D_OVERLAY/hcu_vllm_das/pair_rms.py"
  cmp draft_top.py "$D_OVERLAY/hcu_vllm_das/draft_top.py"
  test -s libpair_rms.so
  grep -q '^verified draft' logs/check_draft.log
  for m in 48 54 60 66 72; do grep -q "^verified pair $m " logs/check_pair.log; done
fi
if [[ "$D_OVERLAY" == forward54 || "$D_OVERLAY" == dual54 || "$D_OVERLAY" == rope60 || "$D_OVERLAY" == peer60 || "$D_OVERLAY" == join60 || "$D_OVERLAY" == pack60 || "$D_OVERLAY" == joinpack60 || "$D_OVERLAY" == join66 || "$D_OVERLAY" == wide9 || "$D_OVERLAY" == diag66 || "$D_OVERLAY" == qp66 || "$D_OVERLAY" == qwide60 || "$D_OVERLAY" == qwide66 || "$D_OVERLAY" == full60 || "$D_OVERLAY" == pipe60 || "$D_OVERLAY" == rotary60 || "$D_OVERLAY" == aux60 || "$D_OVERLAY" == prefetch60 || "$D_OVERLAY" == reserve60 || "$D_OVERLAY" == return60 || "$D_OVERLAY" == return66 || "$D_OVERLAY" == banks60 || "$D_OVERLAY" == banks66 || "$D_OVERLAY" == focus60 || "$D_OVERLAY" == focus66 || "$D_OVERLAY" == exchange60 || "$D_OVERLAY" == focus72 || "$D_OVERLAY" == trace72 || "$D_OVERLAY" == notify60 || "$D_OVERLAY" == notify66 || "$D_OVERLAY" == scatter60 || "$D_OVERLAY" == watch72 || "$D_OVERLAY" == stable60 || "$D_OVERLAY" == stable66 || "$D_OVERLAY" == direct66 || "$D_OVERLAY" == direct60 || "$D_OVERLAY" == joint66 || "$D_OVERLAY" == duo60 || "$D_OVERLAY" == joint72 || "$D_OVERLAY" == side72 || "$D_OVERLAY" == mix60 || "$D_OVERLAY" == front72 || "$D_OVERLAY" == front66 || "$D_OVERLAY" == front60 || "$D_OVERLAY" == frontmm72 || "$D_OVERLAY" == gaps72 || "$D_OVERLAY" == feed72 || "$D_OVERLAY" == pace72 || "$D_OVERLAY" == jointmm72 || "$D_OVERLAY" == ahead72 || "$D_OVERLAY" == vocab72 || "$D_OVERLAY" == short72 || "$D_OVERLAY" == link72 || "$D_OVERLAY" == return72 || "$D_OVERLAY" == rapid72 || "$D_OVERLAY" == swift72 || "$D_OVERLAY" == twin72 || "$D_OVERLAY" == lead72 || "$D_OVERLAY" == mergecast72 || "$D_OVERLAY" == sum72 || "$D_OVERLAY" == slots72 || "$D_OVERLAY" == castslots72 || "$D_OVERLAY" == localq72 || "$D_OVERLAY" == act72 || "$D_OVERLAY" == double72 || "$D_OVERLAY" == coreq72 || "$D_OVERLAY" == blend72 || "$D_OVERLAY" == shard72 || "$D_OVERLAY" == lean60 || "$D_OVERLAY" == high66 ]]; then
  for m in 48 54; do grep -q "^complete $m" "logs/width$m.log"; done
fi
if [[ "$D_OVERLAY" == pair54 && ! -e logs/narrow_v2.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    timeout -k 15 385 python3 -u tune_narrow.py >logs/narrow_v2.log 2>&1 || echo "Exclude narrow"
    python3 lease.py check
    timeout -k 15 195 python3 -u check_ep16.py >logs/check_ep16_v2.log 2>&1 || echo "Exclude peer EP16"
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == pair54 && ! -e logs/kq48.log ]]; then bash preflight_kq.sh; fi
if [[ "$D_OVERLAY" == forward54 && ! -e logs/check_ep16_v3.log ]]; then
  VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    timeout -k 15 195 python3 -u check_ep16.py >logs/check_ep16_v3.log 2>&1 || echo "Exclude v3"
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == forward54 && ! -e logs/tune60.log ]]; then
  bash preflight_high.sh
fi
if [[ "$D_OVERLAY" == dual54 && ! -e logs/check_ep16_v4.log ]]; then
  VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    timeout -k 15 195 python3 -u check_ep16.py >logs/check_ep16_v4.log 2>&1 || echo "Exclude v4"
  python3 lease.py check
  if grep -q '^verified EP16' logs/check_ep16_v4.log; then
    VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      timeout -k 15 195 python3 -u check_peer5.py >logs/check_peer5.log 2>&1 || echo "Exclude peer5"
    python3 lease.py check
  fi
  bash preflight_proj.sh
fi
if [[ "$D_OVERLAY" == rope60 || "$D_OVERLAY" == peer60 || "$D_OVERLAY" == join60 || "$D_OVERLAY" == pack60 || "$D_OVERLAY" == joinpack60 || "$D_OVERLAY" == join66 || "$D_OVERLAY" == wide9 || "$D_OVERLAY" == diag66 || "$D_OVERLAY" == qp66 || "$D_OVERLAY" == qwide60 || "$D_OVERLAY" == qwide66 || "$D_OVERLAY" == full60 || "$D_OVERLAY" == pipe60 || "$D_OVERLAY" == rotary60 || "$D_OVERLAY" == aux60 || "$D_OVERLAY" == prefetch60 || "$D_OVERLAY" == reserve60 || "$D_OVERLAY" == return60 || "$D_OVERLAY" == return66 || "$D_OVERLAY" == banks60 || "$D_OVERLAY" == banks66 || "$D_OVERLAY" == focus60 || "$D_OVERLAY" == focus66 || "$D_OVERLAY" == exchange60 || "$D_OVERLAY" == focus72 || "$D_OVERLAY" == trace72 || "$D_OVERLAY" == notify60 || "$D_OVERLAY" == notify66 || "$D_OVERLAY" == scatter60 || "$D_OVERLAY" == watch72 || "$D_OVERLAY" == stable60 || "$D_OVERLAY" == stable66 || "$D_OVERLAY" == direct66 || "$D_OVERLAY" == direct60 || "$D_OVERLAY" == joint66 || "$D_OVERLAY" == duo60 || "$D_OVERLAY" == joint72 || "$D_OVERLAY" == side72 || "$D_OVERLAY" == mix60 || "$D_OVERLAY" == front72 || "$D_OVERLAY" == front66 || "$D_OVERLAY" == front60 || "$D_OVERLAY" == frontmm72 || "$D_OVERLAY" == gaps72 || "$D_OVERLAY" == feed72 || "$D_OVERLAY" == pace72 || "$D_OVERLAY" == jointmm72 || "$D_OVERLAY" == ahead72 || "$D_OVERLAY" == vocab72 || "$D_OVERLAY" == short72 || "$D_OVERLAY" == link72 || "$D_OVERLAY" == return72 || "$D_OVERLAY" == rapid72 || "$D_OVERLAY" == swift72 || "$D_OVERLAY" == twin72 || "$D_OVERLAY" == lead72 || "$D_OVERLAY" == mergecast72 || "$D_OVERLAY" == sum72 || "$D_OVERLAY" == slots72 || "$D_OVERLAY" == castslots72 || "$D_OVERLAY" == localq72 || "$D_OVERLAY" == act72 || "$D_OVERLAY" == double72 || "$D_OVERLAY" == coreq72 || "$D_OVERLAY" == blend72 || "$D_OVERLAY" == shard72 || "$D_OVERLAY" == lean60 || "$D_OVERLAY" == high66 ]]; then
  for m in 60 66; do grep -q '^validated' logs/tune$m.log; done
  grep -q '^verified (False, 4, 12, 1)' logs/group33.log
fi
if [[ "$D_OVERLAY" == high66 && ! -e logs/check_peer6.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    timeout -k 15 195 python3 -u check_peer6.py >logs/check_peer6.log 2>&1 || echo "Exclude peer6"
    python3 lease.py check
    if grep -q '^verified EP16' logs/check_peer6.log; then
      timeout -k 15 195 python3 -u route_test.py >logs/route_test.log 2>&1 || echo "Exclude replay"
    fi
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == rope60 && ! -e logs/check_peer7.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    timeout -k 15 195 python3 -u check_peer7.py >logs/check_peer7.log 2>&1 || echo "Exclude peer7"
    python3 lease.py check
    if grep -q '^verified EP16' logs/check_peer7.log; then
      timeout -k 15 195 python3 -u route7.py >logs/route7.log 2>&1 || echo "Exclude replay"
    fi
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == joinpack60 && ! -e logs/check_peer11.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    timeout -k 15 195 python3 -u check_peer11.py >logs/check_peer11.log 2>&1 || echo "Exclude peer11"
    python3 lease.py check
    if grep -q '^verified EP16' logs/check_peer11.log; then
      timeout -k 15 195 python3 -u route11.py >logs/route11.log 2>&1 || echo "Exclude replay"
    fi
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == joinpack60 && ! -e logs/check_peer9.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    timeout -k 15 195 python3 -u check_peer9.py >logs/check_peer9.log 2>&1 || echo "Exclude peer9"
    python3 lease.py check
    if grep -q '^verified EP16' logs/check_peer9.log; then
      timeout -k 15 195 python3 -u route9.py >logs/route9.log 2>&1 || echo "Exclude replay"
    fi
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == wide9 && ! -e logs/check_peer12.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    timeout -k 15 195 python3 -u check_peer12.py >logs/check_peer12.log 2>&1 || echo "Exclude peer12"
    python3 lease.py check
    if grep -q '^verified EP16' logs/check_peer12.log; then
      timeout -k 15 195 python3 -u route12.py >logs/route12.log 2>&1 || echo "Exclude replay"
    fi
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == diag66 && ! -e logs/check_peer13.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    timeout -k 15 195 python3 -u check_peer13.py >logs/check_peer13.log 2>&1 || echo "Exclude peer13"
    python3 lease.py check
    if grep -q '^verified EP16' logs/check_peer13.log; then
      timeout -k 15 195 python3 -u route13.py >logs/route13.log 2>&1 || echo "Exclude replay"
    fi
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == join66 && ! -e logs/check_peer10.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    timeout -k 15 195 python3 -u check_peer10.py >logs/check_peer10.log 2>&1 || echo "Exclude peer10"
    python3 lease.py check
    if grep -q '^verified EP16' logs/check_peer10.log; then
      timeout -k 15 195 python3 -u route10.py >logs/route10.log 2>&1 || echo "Exclude replay"
    fi
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == peer60 && ! -e logs/check_peer8.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    timeout -k 15 195 python3 -u check_peer8.py >logs/check_peer8.log 2>&1 || echo "Exclude peer8"
    python3 lease.py check
    if grep -q '^verified EP16' logs/check_peer8.log; then
      timeout -k 15 195 python3 -u route8.py >logs/route8.log 2>&1 || echo "Exclude replay"
    fi
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == high66 && ! -e logs/wave54.log ]]; then
  bash preflight_wave.sh
fi
if [[ "$D_OVERLAY" == join60 && ! -e logs/ihcload24.log ]]; then
  bash preflight_load.sh
fi
if [[ "$D_OVERLAY" == full60 || "$D_OVERLAY" == join60 || "$D_OVERLAY" == joinpack60 || "$D_OVERLAY" == peer60 ]]; then
  test -f libpeer6.so
  grep -q '^verified EP16' logs/check_peer6.log
  grep -q '^verified 16 ranks, 154 layers' logs/route_test.log
fi
if [[ "$D_OVERLAY" == peer60 && ! -e logs/layout54.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    pids=()
    for m in 48 54 60 66; do
      HIP_VISIBLE_DEVICES=$((m/6)) timeout -k 10 160 python3 -u tune_layout.py "$m" >"logs/layout$m.log" 2>&1 &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || echo "Exclude incomplete layout test"; done
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == wide9 ]]; then
  test -f libpeer9.so
  grep -q '^verified EP16' logs/check_peer9.log
  grep -q '^verified 16 ranks' logs/route9.log
fi
if [[ "$D_OVERLAY" == diag66 ]]; then
  test -f libpeer11.so
  grep -q '^verified EP16' logs/check_peer11.log
  grep -q '^verified 16 ranks' logs/route11.log
fi
if [[ "$D_OVERLAY" == qp66 ]]; then
  test -f libpeer11.so
  grep -q '^verified EP16' logs/check_peer11.log
  grep -q '^verified 16 ranks' logs/route11.log
fi
if [[ "$D_OVERLAY" == qwide60 ]]; then
  test -f libpeer9.so
  grep -q '^verified EP16' logs/check_peer9.log
  grep -q '^verified 16 ranks' logs/route9.log
fi
if [[ "$D_OVERLAY" == qwide66 ]]; then
  test -f libpeer12.so
  grep -q '^verified EP16' logs/check_peer12.log
  grep -q '^verified 16 ranks' logs/route12.log
fi
if [[ "$D_OVERLAY" == pipe60 ]]; then
  test -f libpeer14.so
  grep -q '^verified EP16' logs/check_peer14.log
  grep -q '^verified 16 ranks' logs/route14.log
fi
if [[ "$D_OVERLAY" == rotary60 ]]; then
  test -f libpeer14.so
  grep -q '^verified EP16' logs/check_peer14.log
  grep -q '^verified 16 ranks' logs/route14.log
fi
if [[ "$D_OVERLAY" == aux60 ]]; then
  test -f libpeer14.so
  grep -q '^verified EP16' logs/check_peer14.log
  grep -q '^verified 16 ranks' logs/route14.log
fi
if [[ "$D_OVERLAY" == prefetch60 ]]; then
  test -f libpeer14.so
  grep -q '^verified EP16' logs/check_peer14.log
  grep -q '^verified 16 ranks' logs/route14.log
fi
if [[ "$D_OVERLAY" == reserve60 ]]; then
  test -f libpeer14.so
  grep -q '^verified EP16' logs/check_peer14.log
  grep -q '^verified 16 ranks' logs/route14.log
fi
if [[ "$D_OVERLAY" == return60 ]]; then
  test -f libpeer16.so
  grep -q '^verified EP16' logs/check_peer16.log
  grep -q '^verified 16 ranks' logs/route16.log
fi
if [[ "$D_OVERLAY" == return66 ]]; then
  test -f libpeer16.so
  grep -q '^verified EP16' logs/check_peer16.log
  grep -q '^verified 16 ranks' logs/route16.log
fi
if [[ "$D_OVERLAY" == banks60 ]]; then
  test -f libpeer14.so
  grep -q '^verified EP16' logs/check_peer14.log
  grep -q '^verified 16 ranks' logs/route14.log
fi
if [[ "$D_OVERLAY" == banks66 ]]; then
  test -f libpeer16.so
  grep -q '^verified EP16' logs/check_peer16.log
  grep -q '^verified 16 ranks' logs/route16.log
fi
if [[ "$D_OVERLAY" == focus60 ]]; then
  test -f libpeer14.so
  grep -q '^verified EP16' logs/check_peer14.log
  grep -q '^verified 16 ranks' logs/route14.log
fi
if [[ "$D_OVERLAY" == focus66 ]]; then
  test -f libpeer16.so
  grep -q '^verified EP16' logs/check_peer16.log
  grep -q '^verified 16 ranks' logs/route16.log
fi
if [[ "$D_OVERLAY" == exchange60 ]]; then
  test -f libpeer14.so
  grep -q '^verified EP16' logs/check_peer14.log
  grep -q '^verified 16 ranks' logs/route14.log
fi
if [[ "$D_OVERLAY" == focus72 ]]; then
  test -f libpeer16.so
  grep -q '^verified EP16' logs/check_peer16.log
  grep -q '^verified 16 ranks' logs/route16.log
fi
if [[ "$D_OVERLAY" == trace72 ]]; then
  test -f libpeer16.so
  grep -q '^verified EP16' logs/check_peer16.log
  grep -q '^verified 16 ranks' logs/route16.log
fi
if [[ "$D_OVERLAY" == notify60 ]]; then
  test -f libpeer19.so
  grep -q '^verified EP16' logs/check_peer19.log
  grep -q '^verified 16 ranks' logs/route19_shared.log
fi
if [[ "$D_OVERLAY" == notify66 ]]; then
  test -f libpeer19.so
  grep -q '^verified EP16' logs/check_peer19.log
  grep -q '^verified 16 ranks' logs/route19_shared.log
fi
if [[ "$D_OVERLAY" == scatter60 ]]; then
  test -f libpeer19.so
  grep -q '^verified EP16' logs/check_peer19.log
  grep -q '^verified 16 ranks' logs/route19_shared.log
fi
if [[ "$D_OVERLAY" == watch72 && ! -e logs/check_peer20.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    timeout -k 15 195 python3 -u check_peer20.py >logs/check_peer20.log 2>&1 || echo "Exclude peer20"
    python3 lease.py check
    if grep -q '^verified EP16' logs/check_peer20.log; then
      PYTHONPATH="$PWD/pipe60" timeout -k 15 220 python3 -u route20.py >logs/route20.log 2>&1 || echo "Exclude peer20 shared replay"
    fi
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == watch72 ]]; then
  test -f libpeer20.so
  grep -q '^verified EP16' logs/check_peer20.log
  grep -q '^verified 16 ranks' logs/route20.log
fi
if [[ "$D_OVERLAY" == stable60 ]]; then
  test -f libpeer20.so
  grep -q '^verified EP16' logs/check_peer20.log
  grep -q '^verified 16 ranks' logs/route20.log
fi
if [[ "$D_OVERLAY" == stable66 ]]; then
  test -f libpeer20.so
  grep -q '^verified EP16' logs/check_peer20.log
  grep -q '^verified 16 ranks' logs/route20.log
fi
if [[ "$D_OVERLAY" == direct66 ]]; then
  test -f libpeer20.so
  grep -q '^verified EP16' logs/check_peer20.log
  grep -q '^verified 16 ranks' logs/route20.log
fi
if [[ "$D_OVERLAY" == direct60 ]]; then
  test -f libpeer20.so
  grep -q '^verified EP16' logs/check_peer20.log
  grep -q '^verified 16 ranks' logs/route20.log
fi
if [[ "$D_OVERLAY" == joint66 ]]; then
  test -f libpeer20.so
  grep -q '^verified EP16' logs/check_peer20.log
  grep -q '^verified 16 ranks' logs/route20.log
fi
if [[ "$D_OVERLAY" == duo60 ]]; then
  test -f libpeer20.so
  grep -q '^verified EP16' logs/check_peer20.log
  grep -q '^verified 16 ranks' logs/route20.log
fi
if [[ "$D_OVERLAY" == joint72 ]]; then
  test -f libpeer20.so
  grep -q '^verified EP16' logs/check_peer20.log
  grep -q '^verified 16 ranks' logs/route20.log
fi
if [[ "$D_OVERLAY" == side72 ]]; then
  test -f libpeer20.so
  grep -q '^verified EP16' logs/check_peer20.log
  grep -q '^verified 16 ranks' logs/route20.log
fi
if [[ "$D_OVERLAY" == mix60 ]]; then
  test -f libpeer20.so
  grep -q '^verified EP16' logs/check_peer20.log
  grep -q '^verified 16 ranks' logs/route20.log
fi
if [[ "$D_OVERLAY" == front72 ]]; then
  test -f libpeer20.so
  grep -q '^verified EP16' logs/check_peer20.log
  grep -q '^verified 16 ranks' logs/route20.log
fi
if [[ "$D_OVERLAY" == front66 ]]; then
  test -f libpeer20.so
  grep -q '^verified EP16' logs/check_peer20.log
  grep -q '^verified 16 ranks' logs/route20.log
fi
if [[ "$D_OVERLAY" == front60 ]]; then
  test -f libpeer20.so
  grep -q '^verified EP16' logs/check_peer20.log
  grep -q '^verified 16 ranks' logs/route20.log
fi
if [[ "$D_OVERLAY" == frontmm72 ]]; then
  test -f libpeer20.so
  grep -q '^verified EP16' logs/check_peer20.log
  grep -q '^verified 16 ranks' logs/route20.log
fi
if [[ "$D_OVERLAY" == gaps72 ]]; then
  test -f libpeer20.so
  grep -q '^verified EP16' logs/check_peer20.log
  grep -q '^verified 16 ranks' logs/route20.log
fi
if [[ "$D_OVERLAY" == feed72 || "$D_OVERLAY" == pace72 || "$D_OVERLAY" == jointmm72 ]]; then
  test -f libpeer20.so
  grep -q '^verified EP16' logs/check_peer20.log
  grep -q '^verified 16 ranks' logs/route20.log
fi
if [[ "$D_OVERLAY" == ahead72 ]]; then
  test -f libpeer20.so
  grep -q '^verified EP16' logs/check_peer20.log
  grep -q '^verified 16 ranks' logs/route20.log
fi
if [[ "$D_OVERLAY" == vocab72 ]]; then
  test -f libpeer20.so
  grep -q '^verified EP16' logs/check_peer20.log
  grep -q '^verified 16 ranks' logs/route20.log
fi
if [[ "$D_OVERLAY" == short72 ]]; then
  test -f libpeer21.so
  grep -q '^verified EP16' logs/check_peer21.log
  grep -q '^verified 16 ranks' logs/route21.log
fi
if [[ "$D_OVERLAY" == rapid72 ]]; then
  test -f libpeer21.so
  grep -q '^verified EP16' logs/check_peer21.log
  grep -q '^verified 16 ranks' logs/route21.log
fi
if [[ "$D_OVERLAY" == swift72 ]]; then
  test -f libpeer25.so
  grep -q '^verified EP16' logs/check_peer25.log
  grep -q '^verified 16 ranks' logs/route25.log
fi
if [[ "$D_OVERLAY" == twin72 ]]; then
  test -f libpeer25.so
  grep -q '^verified EP16' logs/check_peer25.log
  grep -q '^verified 16 ranks' logs/route25.log
fi
if [[ "$D_OVERLAY" == lead72 || "$D_OVERLAY" == mergecast72 || "$D_OVERLAY" == sum72 || "$D_OVERLAY" == slots72 || "$D_OVERLAY" == castslots72 || "$D_OVERLAY" == localq72 || "$D_OVERLAY" == act72 || "$D_OVERLAY" == double72 || "$D_OVERLAY" == coreq72 || "$D_OVERLAY" == blend72 || "$D_OVERLAY" == shard72 ]]; then
  test -f libpeer25.so
  grep -q '^verified EP16' logs/check_peer25.log
  grep -q '^verified 16 ranks' logs/route25.log
fi
if [[ "$D_OVERLAY" == lean60 ]]; then
  test -f libpeer21.so
  grep -q '^verified EP16' logs/check_peer21.log
  grep -q '^verified 16 ranks' logs/route21.log
fi
if [[ "$D_OVERLAY" == join66 ]]; then
  test -f libpeer11.so
  grep -q '^verified EP16' logs/check_peer11.log
  grep -q '^verified 16 ranks' logs/route11.log
fi
if [[ "$D_OVERLAY" == join66 && ! -e logs/bundle54.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    pids=()
    for n in 8192 4096; do
      HIP_VISIBLE_DEVICES=$((n/4096)) timeout -k 10 185 python3 -u tune_proj_tile.py "$n" 2048 >"logs/qb_${n}_2048.log" 2>&1 &
      pids+=("$!")
    done
    for m in 48 54 60 66; do
      HIP_VISIBLE_DEVICES=$((m/6)) timeout -k 10 160 python3 -u tune_bundle.py "$m" >"logs/bundle$m.log" 2>&1 &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || echo "Exclude incomplete bundle test"; done
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == wide9 && ! -e logs/order_mqa5.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    pids=()
    for b in 4 5 6; do
      HIP_VISIBLE_DEVICES=$((b+3)) timeout -k 10 210 python3 -u tune_mqa_order.py "$b" >"logs/order_mqa$b.log" 2>&1 &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || echo "Exclude incomplete MQA test"; done
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == wide9 && ! -e logs/shared_4096_6144.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    pids=()
    for n in 4096 6144; do
      k=6144
      if [[ "$n" == 6144 ]]; then k=2048; fi
      HIP_VISIBLE_DEVICES=$((n/2048)) timeout -k 10 150 python3 -u tune_proj_tile.py "$n" "$k" shared >"logs/shared_${n}_$k.log" 2>&1 &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || echo "Exclude incomplete shared projection test"; done
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == diag66 && ! -e logs/split_10816_6144.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    pids=()
    for n in 10816 6144 8192; do
      case $n in
        10816) k=6144 ;;
        6144) k=8192 ;;
        8192) k=2048 ;;
      esac
      HIP_VISIBLE_DEVICES=${#pids[@]} timeout -k 10 180 python3 -u tune_proj_split.py "$n" "$k" >"logs/split_${n}_$k.log" 2>&1 &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || echo "Exclude incomplete split projection test"; done
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == qp66 && ! -e logs/check_peer14.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    timeout -k 15 195 python3 -u check_peer14.py >logs/check_peer14.log 2>&1 || echo "Exclude peer14"
    python3 lease.py check
    if grep -q '^verified EP16' logs/check_peer14.log; then
      timeout -k 15 195 python3 -u route14.py >logs/route14.log 2>&1 || echo "Exclude replay"
    fi
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == qwide60 && ! -e logs/check_peer15.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    timeout -k 15 195 python3 -u check_peer15.py >logs/check_peer15.log 2>&1 || echo "Exclude peer15"
    python3 lease.py check
    if grep -q '^verified EP16' logs/check_peer15.log; then
      timeout -k 15 195 python3 -u route15.py >logs/route15.log 2>&1 || echo "Exclude replay"
    fi
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == prefetch60 && ! -e logs/check_peer16.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    timeout -k 15 195 python3 -u check_peer16.py >logs/check_peer16.log 2>&1 || echo "Exclude peer16"
    python3 lease.py check
    if grep -q '^verified EP16' logs/check_peer16.log; then
      timeout -k 15 195 python3 -u route16.py >logs/route16.log 2>&1 || echo "Exclude replay"
    fi
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == qp66 && -d logs/detail66 && ! -e logs/live60.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    pids=()
    for m in 60 66; do
      HIP_VISIBLE_DEVICES=${#pids[@]} timeout -k 10 180 python3 -u tune_live.py "$m" >"logs/live$m.log" 2>&1 &
      pids+=("$!")
    done
    for m in 54 60 66; do
      HIP_VISIBLE_DEVICES=${#pids[@]} timeout -k 10 180 python3 -u tune_halves.py "$m" >"logs/halves$m.log" 2>&1 &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || echo "Exclude incomplete HIPC or MLA test"; done
  )
  python3 lease.py check
fi
# All standalone candidate tests finish before the vLLM service starts.
if [[ "$D_OVERLAY" == qwide60 && ! -e logs/cold10816.log ]]; then
  (
    export PYTHONPATH="$PWD/join66" VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    pids=()
    for n in 10816 6144 4096; do
      k=6144
      if [[ "$n" == 6144 ]]; then k=8192; fi
      HIP_VISIBLE_DEVICES=${#pids[@]} timeout -k 10 165 python3 -u tune_cold.py "$n" "$k" >"logs/cold$n.log" 2>&1 &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || echo "Exclude incomplete rotating-weight test"; done
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == qwide66 && ! -e logs/retry_cold10816.log ]]; then
  (
    export PYTHONPATH="$PWD/join66" VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    pids=()
    for n in 10816 6144 4096; do
      k=6144
      if [[ "$n" == 6144 ]]; then k=8192; fi
      HIP_VISIBLE_DEVICES=${#pids[@]} timeout -k 10 165 python3 -u tune_cold.py "$n" "$k" >"logs/retry_cold$n.log" 2>&1 &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || echo "Exclude incomplete rotating-weight test"; done
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == qwide60 && ! -e logs/check_rotary.log ]]; then
  PYTHONPATH="$PWD/join66" VLLM_PLUGINS=none HCU_ADAPTER_HOST=none HIP_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    timeout -k 10 100 python3 -u check_rotary.py >logs/check_rotary.log 2>&1 || echo "Exclude incomplete M-RoPE test"
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == qwide66 && ! -e logs/packed60_10816.log ]]; then
  (
    export PYTHONPATH="$PWD/join66" VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    pids=()
    for m in 60 66 54; do
      for n in 10816 6144; do
        k=6144
        if [[ "$n" == 6144 ]]; then k=8192; fi
        HIP_VISIBLE_DEVICES=${#pids[@]} timeout -k 10 185 python3 -u tune_packed.py "$m" "$n" "$k" >"logs/packed${m}_$n.log" 2>&1 &
        pids+=("$!")
      done
    done
    for pid in "${pids[@]}"; do wait "$pid" || echo "Exclude incomplete packed projection test"; done
  )
  python3 lease.py check
fi
# Finish all projection probes before export of profile flags.
if [[ "$D_OVERLAY" == qwide66 && ! -e logs/retry_rotary.log ]]; then
  PYTHONPATH="$PWD/join66" VLLM_PLUGINS=none HCU_ADAPTER_HOST=none HIP_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    timeout -k 10 135 python3 -u check_rotary.py >logs/retry_rotary.log 2>&1 || echo "Exclude incomplete M-RoPE test"
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == full60 && ! -e logs/route_aux.log ]]; then
  PYTHONPATH="$PWD/pipe60" VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    timeout -k 15 220 python3 -u route_aux.py >logs/route_aux.log 2>&1 || echo "Exclude incomplete shared-expert overlap"
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == full60 && ! -e logs/ihc_prefetch30.log ]]; then
  (
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    pids=()
    for m in 27 30 33; do
      HIP_VISIBLE_DEVICES=${#pids[@]} timeout -k 10 120 python3 -u tune_ihc_prefetch.py "$m" >"logs/ihc_prefetch$m.log" 2>&1 &
      pids+=("$!")
    done
    PYTHONPATH="$PWD/rotary60" VLLM_PLUGINS=none HCU_ADAPTER_HOST=none HIP_VISIBLE_DEVICES=3 timeout -k 10 140 python3 -u check_index.py >logs/check_index2.log 2>&1 &
    pids+=("$!")
    for pid in "${pids[@]}"; do wait "$pid" || echo "Exclude incomplete iHC prefetch"; done
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == rotary60 && ! -e logs/check_index.log ]]; then
  PYTHONPATH="$PWD/rotary60" VLLM_PLUGINS=none HCU_ADAPTER_HOST=none HIP_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    timeout -k 10 140 python3 -u check_index.py >logs/check_index.log 2>&1 || echo "Exclude incomplete index rotation"
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == prefetch60 && ! -e logs/check_peer17.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    timeout -k 15 195 python3 -u check_peer17.py >logs/check_peer17.log 2>&1 || echo "Exclude peer17"
    python3 lease.py check
    if grep -q '^verified EP16' logs/check_peer17.log; then
      timeout -k 15 195 python3 -u route17.py >logs/route17.log 2>&1 || echo "Exclude replay"
    fi
  )
  python3 lease.py check
fi
if [[ ( "$D_OVERLAY" == return60 || "$D_OVERLAY" == pipe60 ) && ! -e logs/check_peer18.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    timeout -k 15 195 python3 -u check_peer18.py >logs/check_peer18.log 2>&1 || echo "Exclude peer18"
    python3 lease.py check
    if grep -q '^verified EP16' logs/check_peer18.log; then
      timeout -k 15 195 python3 -u route18.py >logs/route18.log 2>&1 || echo "Exclude replay"
    fi
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == aux60 && ! -e logs/check_index3.log ]]; then
  PYTHONPATH="$PWD/aux60" VLLM_PLUGINS=none HCU_ADAPTER_HOST=none HIP_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    timeout -k 10 140 python3 -u check_index.py >logs/check_index3.log 2>&1 || echo "Exclude incomplete index test"
  python3 lease.py check
fi
if [[ ( "$D_OVERLAY" == banks66 || "$D_OVERLAY" == return66 || "$D_OVERLAY" == pipe60 ) && ! -e logs/probe_tp_quant.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    tp_work=$(mktemp -d "$PWD/logs/tp_quant.XXXXXXXX")
    TP_WORK="$tp_work" timeout -k 15 210 python3 -m torch.distributed.run --standalone --nproc-per-node=16 probe_tp_quant.py >logs/probe_tp_quant.log 2>&1 || echo "Exclude TP2 quantized exchange"
    rmdir "$tp_work" 2>/dev/null || true
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == reserve60 ]]; then
  if [[ ! -e logs/check_reserve.log ]]; then
    PYTHONPATH="$PWD/reserve60" VLLM_PLUGINS=none HCU_ADAPTER_HOST=none HIP_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      timeout -k 10 160 python3 -u check_reserve.py >logs/check_reserve.log 2>&1 || echo "Exclude reserve"
    python3 lease.py check
  fi
  grep -q '^verified graph reserve' logs/check_reserve.log
fi
if [[ "$D_OVERLAY" == return60 || "$D_OVERLAY" == return66 ]]; then
  grep -q '^verified graph reserve' logs/check_reserve.log
fi
if [[ "$D_OVERLAY" == return66 ]]; then
  if [[ ! -e logs/check_reserve66.log ]]; then
    PYTHONPATH="$PWD/return66" VLLM_PLUGINS=none HCU_ADAPTER_HOST=none HIP_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      timeout -k 10 160 python3 -u check_reserve.py 66 >logs/check_reserve66.log 2>&1 || echo "Exclude reserve66"
    python3 lease.py check
  fi
  grep -q '^verified graph reserve' logs/check_reserve66.log
fi
if [[ "$D_OVERLAY" == banks60 || "$D_OVERLAY" == banks66 ]]; then
  if [[ ! -e logs/check_banks.log ]]; then
    PYTHONPATH="$PWD/$D_OVERLAY" VLLM_PLUGINS=none HCU_ADAPTER_HOST=none HIP_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      timeout -k 10 205 python3 -u check_banks.py >logs/check_banks.log 2>&1 || echo "Exclude enlarged graph banks"
    python3 lease.py check
  fi
  grep -q '^verified 480 retained graph segments' logs/check_banks.log
fi
if [[ "$D_OVERLAY" == focus60 || "$D_OVERLAY" == focus66 || "$D_OVERLAY" == focus72 ]]; then
  if [[ ! -e "logs/check_$D_OVERLAY.log" ]]; then
    PYTHONPATH="$PWD/$D_OVERLAY" VLLM_PLUGINS=none HCU_ADAPTER_HOST=none HIP_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      timeout -k 10 190 python3 -u check_banks.py "${D_OVERLAY: -2}" >"logs/check_$D_OVERLAY.log" 2>&1 || echo "Exclude focused graphs"
    python3 lease.py check
  fi
  grep -q '^verified 160 retained graph segments' "logs/check_$D_OVERLAY.log"
fi
if [[ "$D_OVERLAY" == exchange60 ]]; then
  grep -q '^verified 160 retained graph segments' logs/check_focus60.log
  test -f libtp_quant.so
  test "$(grep -c '^exact ' logs/probe_tp_quant.log)" -eq 40
fi
if [[ "$D_OVERLAY" == focus66 && ! -e logs/peer16cap72.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    HIP_VISIBLE_DEVICES=0 PYTHONPATH="$PWD/focus66" timeout -k 10 140 python3 -u index72.py >logs/index72.log 2>&1 &
    idx72=$!
    HIP_VISIBLE_DEVICES=1 PYTHONPATH="$PWD/focus66" timeout -k 10 140 python3 -u rotate72.py >logs/rotate72.log 2>&1 || echo "Exclude 72-row rotary"
    wait "$idx72" || echo "Exclude 72-row index"
    python3 lease.py check
    timeout -k 15 195 python3 -u peer16cap72.py >logs/peer16cap72.log 2>&1 || echo "Exclude peer16 cap72"
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == exchange60 && ! -e logs/check_peer19.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    timeout -k 15 195 python3 -u check_peer19.py >logs/check_peer19.log 2>&1 || echo "Exclude peer19"
    python3 lease.py check
    if grep -q '^verified EP16' logs/check_peer19.log; then
      PYTHONPATH="$PWD/pipe60" timeout -k 15 220 python3 -u route19.py >logs/route19.log 2>&1 || echo "Exclude peer19 replay"
    fi
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == trace72 && ! -e logs/route19_shared.log ]]; then
  grep -q '^verified EP16' logs/check_peer19.log
  PYTHONPATH="$PWD/pipe60" VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    timeout -k 15 220 python3 -u route19.py >logs/route19_shared.log 2>&1 || echo "Exclude peer19 shared replay"
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == trace72 && ! -e logs/probe_tp_scatter.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    tp_work=$(mktemp -d "$PWD/logs/tp_scatter.XXXXXXXX")
    TP_WORK="$tp_work" timeout -k 15 210 python3 -m torch.distributed.run --standalone --nproc-per-node=16 probe_tp_scatter.py >logs/probe_tp_scatter.log 2>&1 || echo "Exclude TP2 reduce-scatter"
    rmdir "$tp_work" 2>/dev/null || true
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == notify60 || "$D_OVERLAY" == notify66 ]]; then
  grep -q '^verified 160 retained graph segments' "logs/check_focus${D_OVERLAY: -2}.log"
fi
if [[ "$D_OVERLAY" == scatter60 ]]; then
  test -f libtp_scatter.so
  test "$(grep -c '^exact ' logs/probe_tp_scatter.log)" -eq 40
  grep -q '^verified 160 retained graph segments' logs/check_focus60.log
fi
if [[ "$D_OVERLAY" == watch72 ]]; then
  grep -q '^verified 160 retained graph segments' logs/check_focus72.log
  mkdir -p logs/watch72
fi
if [[ "$D_OVERLAY" == stable60 || "$D_OVERLAY" == stable66 ]]; then
  grep -q '^verified 160 retained graph segments' "logs/check_focus${D_OVERLAY: -2}.log"
fi
if [[ "$D_OVERLAY" == stable60 && ! -e logs/scatter_wall.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    tp_work=$(mktemp -d "$PWD/logs/tp_scatter.XXXXXXXX")
    TP_WORK="$tp_work" timeout -k 15 210 python3 -m torch.distributed.run --standalone --nproc-per-node=16 probe_tp_scatter.py >logs/scatter_wall.log 2>&1 || echo "Exclude TP2 reduce-scatter"
    rmdir "$tp_work" 2>/dev/null || true
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == direct60 || "$D_OVERLAY" == direct66 ]]; then
  grep -q '^verified 160 retained graph segments' "logs/check_focus${D_OVERLAY: -2}.log"
  test -f libtp_scatter.so
  python3 read_scatter.py
fi
if [[ "$D_OVERLAY" == stable66 && ! -e logs/quant_wall.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    tp_work=$(mktemp -d "$PWD/logs/tp_quant.XXXXXXXX")
    TP_WORK="$tp_work" timeout -k 15 210 python3 -m torch.distributed.run --standalone --nproc-per-node=16 probe_tp_quant.py >logs/quant_wall.log 2>logs/quant_wall.stderr || echo "Exclude TP2 quantization"
    rmdir "$tp_work" 2>/dev/null || true
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == lean60 || "$D_OVERLAY" == lead72 || "$D_OVERLAY" == mergecast72 || "$D_OVERLAY" == sum72 || "$D_OVERLAY" == slots72 || "$D_OVERLAY" == castslots72 || "$D_OVERLAY" == localq72 || "$D_OVERLAY" == act72 || "$D_OVERLAY" == double72 || "$D_OVERLAY" == coreq72 || "$D_OVERLAY" == blend72 || "$D_OVERLAY" == shard72 || "$D_OVERLAY" == twin72 || "$D_OVERLAY" == swift72 || "$D_OVERLAY" == link72 || "$D_OVERLAY" == return72 || "$D_OVERLAY" == rapid72 || "$D_OVERLAY" == short72 || "$D_OVERLAY" == joint66 || "$D_OVERLAY" == duo60 || "$D_OVERLAY" == gaps72 || "$D_OVERLAY" == feed72 || "$D_OVERLAY" == pace72 || "$D_OVERLAY" == jointmm72 || "$D_OVERLAY" == ahead72 || "$D_OVERLAY" == vocab72 || "$D_OVERLAY" == joint72 ]]; then
  grep -q '^verified 160 retained graph segments' "logs/check_focus${D_OVERLAY: -2}.log"
  test -f libtp_scatter.so && test -f libtp_quant.so
  python3 read_scatter.py
  test "$(grep -c '^exact ' logs/quant_wall.log)" -eq 40
fi
if [[ "$D_OVERLAY" == direct66 && ! -e logs/route_side.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    PYTHONPATH="$PWD/pipe60" timeout -k 15 310 python3 -u route_side.py >logs/route_side.log 2>&1 || echo "Exclude auxiliary stream"
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == direct66 && ! -e logs/tune_shared.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    PYTHONPATH="$PWD/pipe60" timeout -k 10 160 python3 -u tune_shared.py >logs/tune_shared.log 2>&1 || echo "Exclude shared projections"
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == side72 && ! -e logs/route_front.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    PYTHONPATH="$PWD/joint72" timeout -k 15 310 python3 -u route_front.py >logs/route_front.log 2>&1 || echo "Exclude pre-router overlap"
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == side72 ]]; then
  grep -q '^verified 16 ranks, 231 layers' logs/route_side.log
  grep -q '^verified 160 retained graph segments' logs/check_focus72.log
  test -f libtp_scatter.so
  python3 read_scatter.py
  test -f libtp_quant.so
  test "$(grep -c '^exact ' logs/quant_wall.log)" -eq 40
fi
if [[ ( "$D_OVERLAY" == direct60 || "$D_OVERLAY" == gaps72 ) && ! -e logs/check_peer21.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    timeout -k 15 195 python3 -u check_peer21.py >logs/check_peer21.log 2>&1 || echo "Exclude peer21"
    python3 lease.py check
    if grep -q '^verified EP16' logs/check_peer21.log; then
      PYTHONPATH="$PWD/pipe60" timeout -k 15 220 python3 -u route21.py >logs/route21.log 2>&1 || echo "Exclude peer21 shared replay"
    fi
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == direct60 && ! -e logs/segments72.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/joint72"
    pids=()
    for m in 60 66 72; do
      HIP_VISIBLE_DEVICES=$((m/6)) timeout -k 10 175 python3 -u tune_segments.py "$m" >"logs/segments$m.log" 2>&1 &
      pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid" || echo "Exclude D576 segmented tiles"; done
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == mix60 ]]; then
  grep -q '^verified 16 ranks, 231 layers' logs/route_side.log
  grep -q '^verified six projections' logs/tune_shared.log
  grep -q '^verified 160 retained graph segments' logs/check_focus60.log
  test -f libtp_scatter.so
  python3 read_scatter.py
  test -f libtp_quant.so
  test "$(grep -c '^exact ' logs/quant_wall.log)" -eq 40
fi
if [[ "$D_OVERLAY" == front72 ]]; then
  grep -q '^verified 16 ranks, 231 layers' logs/route_front.log
  grep -q '^verified six projections' logs/tune_shared.log
  grep -q '^verified 160 retained graph segments' logs/check_focus72.log
  test -f libtp_scatter.so
  python3 read_scatter.py
  test -f libtp_quant.so
  test "$(grep -c '^exact ' logs/quant_wall.log)" -eq 40
fi
if [[ "$D_OVERLAY" == front66 ]]; then
  grep -q '^verified 16 ranks, 231 layers' logs/route_front.log
  grep -q '^verified six projections' logs/tune_shared.log
  grep -q '^verified 160 retained graph segments' logs/check_focus66.log
  test -f libtp_scatter.so
  python3 read_scatter.py
  test -f libtp_quant.so
  test "$(grep -c '^exact ' logs/quant_wall.log)" -eq 40
fi
if [[ "$D_OVERLAY" == front60 ]]; then
  grep -q '^verified 16 ranks, 231 layers' logs/route_front.log
  grep -q '^verified six projections' logs/tune_shared.log
  grep -q '^verified 160 retained graph segments' logs/check_focus60.log
  test -f libtp_scatter.so
  python3 read_scatter.py
  test -f libtp_quant.so
  test "$(grep -c '^exact ' logs/quant_wall.log)" -eq 40
fi
if [[ "$D_OVERLAY" == front72 && ! -e logs/router_mm.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    timeout -k 10 100 python3 -u tune_router_mm.py >logs/router_mm.log 2>&1 || echo "Exclude gate layouts"
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == frontmm72 ]]; then
  grep -q '^verified FP32 router over 24 inputs per size' logs/router_mm.log
  grep -q '^verified 16 ranks, 231 layers' logs/route_front.log
  grep -q '^verified six projections' logs/tune_shared.log
  grep -q '^verified 160 retained graph segments' logs/check_focus72.log
  test -f libtp_scatter.so
  python3 read_scatter.py
  test -f libtp_quant.so
  test "$(grep -c '^exact ' logs/quant_wall.log)" -eq 40
fi
if [[ "$D_OVERLAY" == gaps72 ]]; then
  mkdir -p logs/gaps72
fi
if [[ "$D_OVERLAY" == feed72 || "$D_OVERLAY" == pace72 || "$D_OVERLAY" == jointmm72 ]]; then
  grep -q '^verified FP32 router over 24 inputs per size' logs/router_mm.log
fi
if [[ "$D_OVERLAY" == gaps72 && ! -e logs/live72.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    HIP_VISIBLE_DEVICES=1 timeout -k 10 160 python3 -u tune_ihc_prefetch.py 36 >logs/ihc_prefetch36.log 2>&1 &
    ihc_pid=$!
    HIP_VISIBLE_DEVICES=0 timeout -k 10 195 python3 -u tune_live.py 72 >logs/live72.log 2>&1 || echo "Exclude live72"
    wait "$ihc_pid" || echo "Exclude incomplete 36-row iHC prefetch"
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == frontmm72 && ! -e logs/head72.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    pids=()
    for m in 12 72; do
      HIP_VISIBLE_DEVICES=${#pids[@]} timeout -k 10 180 python3 -u tune_head72.py "$m" >"logs/head$m.log" 2>&1 &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || echo "Exclude incomplete LM head tuning"; done
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == short72 || "$D_OVERLAY" == vocab72 || "$D_OVERLAY" == ahead72 ]]; then
  grep -q '^verified FP32 router over 24 inputs per size' logs/router_mm.log
  grep -q '^verified (12, 2, 3, False)' logs/ihc_prefetch36.log
  grep -q '^done' logs/ihc_prefetch36.log
fi
if [[ "$D_OVERLAY" == short72 || "$D_OVERLAY" == vocab72 ]]; then
  grep -q '^verified 72 (128, 128, 128, 4, 1)' logs/head72.log
fi
if [[ "$D_OVERLAY" == jointmm72 && ! -e logs/route22.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    for v in 22 23 24; do
      timeout -k 15 195 python3 -u "check_peer$v.py" >"logs/check_peer$v.log" 2>&1 || echo "Exclude peer$v"
      python3 lease.py check
      grep -q '^verified EP16' "logs/check_peer$v.log" || exit 1
    done
    PYTHONPATH="$PWD/pipe60" timeout -k 15 265 python3 -u route22.py >logs/route22.log 2>&1
  ) || echo "Exclude incomplete reduce replay"
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == jointmm72 && ! -e logs/align72.log ]]; then
  (
    export PYTHONPATH="$PWD/vocab72" VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    HIP_VISIBLE_DEVICES=0 timeout -k 12 150 python3 -u tune_align72.py >logs/align72.log 2>&1 || echo "Exclude incomplete alignment test"
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == ahead72 && ! -e logs/route25.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    for v in 25 26 27; do
      timeout -k 15 195 python3 -u "check_peer$v.py" >"logs/check_peer$v.log" 2>&1 || echo "Exclude peer$v"
      python3 lease.py check || exit 1
      grep -q '^verified EP16' "logs/check_peer$v.log" || exit 1
    done
    PYTHONPATH="$PWD/pipe60" timeout -k 15 265 python3 -u route25.py >logs/route25.log 2>&1
  ) || echo "Exclude incomplete wave dispatch replay"
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == short72 ]]; then
  grep -q '^verified 16 ranks, 231 layers' logs/route22.log
fi
if [[ "$D_OVERLAY" == short72 && ! -e logs/head66.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    HIP_VISIBLE_DEVICES=0 timeout -k 10 180 python3 -u tune_head72.py 66 >logs/head66.log 2>&1 &
    pid=$!
    HIP_VISIBLE_DEVICES=1 timeout -k 10 180 python3 -u tune_head72.py 60 >logs/head60.log 2>&1 || echo "Exclude 60-row head"
    wait "$pid" || echo "Exclude 66-row head"
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == short72 && ! -e logs/route25.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    if grep -q '^verified EP16' logs/check_peer25.log; then
      PYTHONPATH="$PWD/pipe60" timeout -k 15 265 python3 -u route25.py >logs/route25.log 2>&1 || echo "Exclude peer25"
    fi
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == short72 && ! -e logs/check_text72.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    HIP_VISIBLE_DEVICES=0 PYTHONPATH="$PWD/rapid72" timeout -k 10 150 python3 -u check_text72.py >logs/check_text72.log 2>&1 || echo "Exclude rapid72"
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == lean60 || "$D_OVERLAY" == lead72 || "$D_OVERLAY" == mergecast72 || "$D_OVERLAY" == sum72 || "$D_OVERLAY" == slots72 || "$D_OVERLAY" == castslots72 || "$D_OVERLAY" == localq72 || "$D_OVERLAY" == act72 || "$D_OVERLAY" == double72 || "$D_OVERLAY" == coreq72 || "$D_OVERLAY" == blend72 || "$D_OVERLAY" == shard72 || "$D_OVERLAY" == twin72 || "$D_OVERLAY" == swift72 || "$D_OVERLAY" == link72 || "$D_OVERLAY" == return72 || "$D_OVERLAY" == rapid72 ]]; then
  grep -q '^verified 609 prompts, 6 boundary lengths, 12 reused UVA slots' logs/check_text72.log
  grep -q '^verified 16 ranks, 231 layers' logs/route22.log
  grep -q '^verified FP32 router over 24 inputs per size' logs/router_mm.log
fi
if [[ "$D_OVERLAY" == rapid72 && ! -e logs/strided_q72.log ]]; then
  (
    export PYTHONPATH="$PWD/rapid72" VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    HIP_VISIBLE_DEVICES=0 timeout -k 10 150 python3 -u check_strided_q.py 72 >logs/strided_q72.log 2>&1 || echo "Exclude strided joint Q"
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == lead72 || "$D_OVERLAY" == mergecast72 || "$D_OVERLAY" == sum72 || "$D_OVERLAY" == slots72 || "$D_OVERLAY" == castslots72 || "$D_OVERLAY" == localq72 || "$D_OVERLAY" == act72 || "$D_OVERLAY" == double72 || "$D_OVERLAY" == coreq72 || "$D_OVERLAY" == blend72 || "$D_OVERLAY" == shard72 || "$D_OVERLAY" == twin72 || "$D_OVERLAY" == swift72 ]]; then
  grep -q '^verified 16 ranks, 231 layers, native/peer20/peer21/peer25 ms' logs/route25.log
  grep -q '^verified 72 (128, 128, 128, 4, 1)' logs/head72.log
  grep -q '^prompts 609 fragments 656502 ' logs/check_stream72.log
  test "${D_TAIL:-0}" == 1
fi
if [[ ( "$D_OVERLAY" == swift72 || "$D_OVERLAY" == twin72 ) && ! -e logs/check_qviews72.log ]]; then
  VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HIP_VISIBLE_DEVICES=0 PYTHONPATH="$PWD/twin72" timeout -k 10 140 python3 -u check_qviews72.py >logs/check_qviews72.log 2>&1 || echo "Exclude twin72"
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == lead72 || "$D_OVERLAY" == mergecast72 || "$D_OVERLAY" == sum72 || "$D_OVERLAY" == slots72 || "$D_OVERLAY" == castslots72 || "$D_OVERLAY" == localq72 || "$D_OVERLAY" == act72 || "$D_OVERLAY" == double72 || "$D_OVERLAY" == coreq72 || "$D_OVERLAY" == blend72 || "$D_OVERLAY" == shard72 || "$D_OVERLAY" == twin72 ]]; then
  grep -q '^verified strided joint Q 72 42 shards' logs/strided_q72.log
  grep -q '^verified 72 strided rotary, pack and index over 8 inputs' logs/check_qviews72.log
fi
if [[ "$D_OVERLAY" == twin72 && ! -e logs/layout72.log ]]; then
  (
    export PYTHONPATH="$PWD/twin72" VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    HIP_VISIBLE_DEVICES=0 timeout -k 10 220 python3 -u tune_layout72.py >logs/layout72.log 2>&1 &
    layout_pid=$!
    HIP_VISIBLE_DEVICES=2 timeout -k 10 220 python3 -u tune_prefetch72.py 72 >logs/prefetch72.log 2>&1 &
    prefetch_pid=$!
    HIP_VISIBLE_DEVICES=1 timeout -k 10 220 python3 -u tune_split36.py >logs/split36.log 2>&1 || echo "Exclude shared splits"
    wait "$prefetch_pid" || echo "Exclude D576 prefetch"
    wait "$layout_pid" || echo "Exclude D576 layout"
  )
  python3 lease.py check
fi
# End of optional 72-row probes.
if [[ "$D_OVERLAY" == lead72 || "$D_OVERLAY" == mergecast72 || "$D_OVERLAY" == sum72 || "$D_OVERLAY" == slots72 || "$D_OVERLAY" == castslots72 || "$D_OVERLAY" == localq72 || "$D_OVERLAY" == act72 || "$D_OVERLAY" == double72 || "$D_OVERLAY" == coreq72 || "$D_OVERLAY" == blend72 || "$D_OVERLAY" == shard72 ]]; then
  grep -q '^verified both shared splits 36' logs/split36.log
fi
if [[ "$D_OVERLAY" == shard72 && ! -e logs/flip72.log ]]; then
  VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HIP_VISIBLE_DEVICES=0 PYTHONPATH="$PWD/twin72" timeout -k 10 155 python3 -u tune_flip72.py 6 >logs/flip72.log 2>&1 || echo "Exclude MQA layout changes"
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == lean60 ]]; then
  grep -q '^prompts 609 fragments 656502 ' logs/check_stream72.log
  grep -q '^exact 30 .*(30, True)' logs/router_mm.log
  test "${D_TAIL:-0}" == 1
fi
if [[ "$D_OVERLAY" == lean60 && ! -e logs/cache72.log ]]; then
  VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HIP_VISIBLE_DEVICES=0 PYTHONPATH="$PWD/shard72" timeout -k 10 180 python3 -u tune_cache72.py >logs/cache72.log 2>&1 || echo "Exclude D576 batch changes"
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == lean60 && ! -e logs/route_lead.log ]]; then
  VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/shard72" timeout -k 15 240 python3 -u route_lead.py >logs/route_lead.log 2>&1 || echo "Exclude split-K overlap"
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == lead72 ]]; then
  grep -q '^verified 16 ranks, 77 layers, serial/front/up ms ' logs/route_lead.log
fi
if [[ "$D_OVERLAY" == lead72 && ! -e logs/extra72.log ]]; then
  VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HIP_VISIBLE_DEVICES=0 timeout -k 10 180 python3 -u tune_extra72.py >logs/extra72.log 2>&1 || echo "extra72 rejected"
fi
if [[ "$D_OVERLAY" == lead72 && ! -e logs/slots72.log ]]; then
  VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HIP_VISIBLE_DEVICES=0 timeout -k 10 75 python3 -u tune_slots72.py >logs/slots72.log 2>&1 || echo "slots72 rejected"
fi
if [[ "$D_MAP" == wave72.json && ! -e logs/route_return72.log ]]; then
  VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/pipe60" timeout -k 15 240 python3 -u route_return72.py >logs/route_return72.log 2>&1 || echo "Exclude EP return candidates"
fi
if [[ "$D_APIS" == 4 && "$D_OVERLAY" == rapid72 && ! -e logs/route32.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    for v in 28 32; do
      timeout -k 15 195 python3 -u "check_peer$v.py" >"logs/check_peer$v.log" 2>&1 || exit 1
      python3 lease.py check || exit 1
      grep -q '^verified EP16' "logs/check_peer$v.log" || exit 1
    done
    PYTHONPATH="$PWD/pipe60" timeout -k 15 265 python3 -u route32.py >logs/route32.log 2>&1
  ) || echo "Exclude EP return variants"
  python3 lease.py check
fi
if [[ "$D_APIS" == 4 && "$D_OVERLAY" == rapid72 && ! -e logs/probe_row72.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    tp_work=$(mktemp -d "$PWD/logs/tp_row.XXXXXXXX")
    TP_WORK="$tp_work" timeout -k 15 210 python3 -m torch.distributed.run --standalone --nproc-per-node=16 probe_row72.py >logs/probe_row72.log 2>&1 || echo "Exclude TP2 per-row signals"
    rmdir "$tp_work" 2>/dev/null || true
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == mergecast72 || "$D_OVERLAY" == sum72 || "$D_OVERLAY" == slots72 || "$D_OVERLAY" == castslots72 || "$D_OVERLAY" == localq72 || "$D_OVERLAY" == act72 || "$D_OVERLAY" == double72 || "$D_OVERLAY" == coreq72 || "$D_OVERLAY" == blend72 || "$D_OVERLAY" == link72 || "$D_OVERLAY" == return72 ]]; then
  test -f libpeer32.so && test -f libtp_row.so || exit 2
  grep -q '^verified EP16' logs/check_peer32.log
  grep -q '^verified 16 ranks, 77 layers, peer21/25/28/32 ms' logs/route32.log
  test "$(grep -c '^exact ' logs/probe_row72.log)" -eq 40
  cmp tp_row.py "$D_OVERLAY"/hcu_vllm_das/tp_quant.py
  if [[ ! -e logs/pad72.log ]]; then
    PYTHONPATH="$PWD/rapid72" VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HIP_VISIBLE_DEVICES=0 timeout -k 10 200 python3 -u tune_pad72.py >logs/pad72.log 2>&1 || echo "Exclude D576 pads"
  fi
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == return72 && "$D_QUEUES" == 4 && ! -e logs/dual72.log ]]; then
 PYTHONPATH="$PWD/return72" VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HIP_VISIBLE_DEVICES=0 timeout -k 10 210 python3 -u tune_dual72.py >logs/dual72.log 2>&1 || echo "Exclude dual D576"
fi
if [[ "$D_OVERLAY" == return72 && "$D_QUEUES" == 4 && ! -e logs/probe_index_tp72.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    tp_work=$(mktemp -d "$PWD/logs/tp_index.XXXXXXXX")
    TP_WORK="$tp_work" timeout -k 15 210 python3 -m torch.distributed.run --standalone --nproc-per-node=16 probe_index_tp72.py >logs/probe_index_tp72.log 2>&1 || echo "Exclude TP index exchange"
    rmdir "$tp_work" 2>/dev/null || true
  )
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == link72 ]]; then
  test -f libtp_index.so
  test "$(grep -c '^exact ' logs/probe_index_tp72.log)" -eq 40
  cmp tp_index.py link72/hcu_vllm_das/tp_index.py
fi
if [[ "$D_OVERLAY" == link72 && ! -e logs/space72.log ]]; then
  PYTHONPATH="$PWD/link72" VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HIP_VISIBLE_DEVICES=0 HCU_INT8_LT_DEBUG=1 timeout -k 10 230 python3 -u tune_space72.py >logs/space72.log 2>&1 || echo "Exclude workspace plans"
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == link72 && ! -e logs/check_peer33.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    timeout -k 15 195 python3 -u check_peer33.py >logs/check_peer33.log 2>&1 || exit 1
    python3 lease.py check || exit 1
    grep -q '^verified EP16' logs/check_peer33.log || exit 1
    PYTHONPATH="$PWD/pipe60" timeout -k 15 265 python3 -u route33.py >logs/route33.log 2>&1
  ) || echo "Exclude EP return signaling"
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == blend72 ]]; then
  test -f libtp_index.so && test -f libtp_row.so
  test "$(grep -c '^exact ' logs/probe_index_tp72.log)" -eq 40
  cmp tp_index.py blend72/hcu_vllm_das/tp_index.py
  grep -q '^verified (12, 2, 3, False)' logs/ihc_prefetch36.log
  if [[ ! -e logs/space72_retry.log ]]; then
    PYTHONPATH="$PWD/link72" VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HIP_VISIBLE_DEVICES=0 HCU_INT8_LT_DEBUG=1 timeout -k 10 230 python3 -u tune_space72.py >logs/space72_retry.log 2>&1 || echo "Exclude workspace plans"
  fi
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == blend72 && ! -e logs/cast36.log ]]; then
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HIP_VISIBLE_DEVICES=0 timeout -k 10 65 python3 -u tune_cast36.py >logs/cast36.log 2>&1 || echo "Exclude cast36"
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == blend72 && ! -e logs/load72.log ]]; then
  PYTHONPATH="$PWD/blend72" VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HIP_VISIBLE_DEVICES=0 timeout -k 10 150 python3 -u tune_load72.py >logs/load72.log 2>&1 || echo "Exclude tiled KV loads"
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == feed72 || "$D_OVERLAY" == pace72 ]]; then
  grep -q '^verified (12, 2, 3, False)' logs/ihc_prefetch36.log
  grep -q '^verified 609 prompts, 6 boundary lengths, 12 reused UVA slots' logs/check_text72.log
  grep -q '^prompts 609 fragments 656502 ' logs/check_stream72.log
  test "${D_TAIL:-0}" == 1
fi
if [[ "$D_OVERLAY" == feed72 ]]; then
  grep -q '^verified cast36 over 24 inputs, median ratio 0.94' logs/cast36.log
  cmp cast36.py feed72/hcu_vllm_das/cast36.py
fi
if [[ "$D_OVERLAY" == feed72 && ! -e logs/check_peer34.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    timeout -k 15 195 python3 -u check_peer34.py >logs/check_peer34.log 2>&1 || exit 1
    python3 lease.py check || exit 1
    grep -q '^verified EP16' logs/check_peer34.log || exit 1
    PYTHONPATH="$PWD/pipe60" timeout -k 15 265 python3 -u route34.py >logs/route34.log 2>&1
  ) || echo "Exclude per-token waits"
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == mergecast72 ]]; then
  grep -q '^verified cast36 over 24 inputs' logs/cast36.log
  cmp cast36.py mergecast72/hcu_vllm_das/cast36.py
  cmp tp_index.py mergecast72/hcu_vllm_das/tp_index.py
fi
if [[ "$D_OVERLAY" == mergecast72 ]]; then
  test -f libtp_index.so && test -f libtp_row.so
  test "$(grep -c '^exact ' logs/probe_index_tp72.log)" -eq 40
  grep -q '^verified (12, 2, 3, False)' logs/ihc_prefetch36.log
fi
if [[ "$D_OVERLAY" == mergecast72 && ! -e logs/check_peer35.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    timeout -k 15 195 python3 -u check_peer35.py >logs/check_peer35.log 2>&1 || exit 1
    python3 lease.py check || exit 1
    grep -q '^verified EP16' logs/check_peer35.log || exit 1
    PYTHONPATH="$PWD/pipe60" timeout -k 15 265 python3 -u route35.py >logs/route35.log 2>&1
  ) || echo "Exclude shared output fusion"
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == sum72 ]]; then
  test -f libpeer35.so && test -f libtp_index.so && test -f libtp_row.so
  test "$(grep -c '^exact ' logs/probe_index_tp72.log)" -eq 40
  grep -q '^verified (12, 2, 3, False)' logs/ihc_prefetch36.log
  grep -q '^verified EP16' logs/check_peer35.log
  grep -q '^verified 16 ranks, 77 layers, peer32/35' logs/route35.log
  cmp tp_index.py "$D_OVERLAY"/hcu_vllm_das/tp_index.py
fi
if [[ "$D_OVERLAY" == sum72 && ! -e logs/check_peer36.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    timeout -k 15 195 python3 -u check_peer36.py >logs/check_peer36.log 2>&1 || exit 1
    python3 lease.py check || exit 1
    grep -q '^verified EP16' logs/check_peer36.log || exit 1
    PYTHONPATH="$PWD/pipe60" timeout -k 15 265 python3 -u route36.py >logs/route36.log 2>&1
  ) || echo "Exclude fused slot mapping"
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == slots72 ]]; then
  test -f libpeer35.so && test -f libtp_index.so && test -f libtp_row.so
  test "$(grep -c '^exact ' logs/probe_index_tp72.log)" -eq 40
  grep -q '^verified (12, 2, 3, False)' logs/ihc_prefetch36.log
  grep -q '^verified EP16' logs/check_peer35.log
  grep -q '^verified 16 ranks, 77 layers, peer32/35' logs/route35.log
  cmp tp_index.py "$D_OVERLAY"/hcu_vllm_das/tp_index.py
  test -f libpeer36.so
  grep -q '^verified EP16' logs/check_peer36.log
  grep -q '^verified 16 ranks, 77 layers, peer35/36' logs/route36.log
fi
if [[ "$D_OVERLAY" == slots72 && ! -e logs/route_split_send.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    PYTHONPATH="$PWD/pipe60" timeout -k 15 235 python3 -u route_split_send.py >logs/route_split_send.log 2>&1 || exit 1
    python3 lease.py check || exit 1
    grep -q '^verified 16 ranks, 77 layers, peer36/37/38' logs/route_split_send.log || exit 1
    best=$(python3 -c 'import json; a=json.loads(next(s.split(" ms ")[1] for s in open("logs/route_split_send.log") if s.startswith("verified 16 ranks")))[0]; print(36+a.index(min(a)) if min(a)<a[0]*0.99 else 36)')
    if [[ "$best" == 37 || "$best" == 38 ]]; then
      timeout -k 15 195 python3 -u "check_peer$best.py" >"logs/check_peer$best.log" 2>&1 || exit 1
      grep -q '^verified EP16' "logs/check_peer$best.log" || exit 1
    fi
  ) || echo "Exclude split sends"
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == castslots72 ]]; then
  test -f libpeer35.so && test -f libtp_index.so && test -f libtp_row.so
  test "$(grep -c '^exact ' logs/probe_index_tp72.log)" -eq 40
  grep -q '^verified (12, 2, 3, False)' logs/ihc_prefetch36.log
  grep -q '^verified EP16' logs/check_peer35.log
  grep -q '^verified 16 ranks, 77 layers, peer32/35' logs/route35.log
  cmp tp_index.py "$D_OVERLAY"/hcu_vllm_das/tp_index.py
  test -f libpeer36.so
  grep -q '^verified EP16' logs/check_peer36.log
  grep -q '^verified 16 ranks, 77 layers, peer35/36' logs/route36.log
  grep -q '^verified cast36 over 24 inputs' logs/cast36.log
  cmp cast36.py "$D_OVERLAY"/hcu_vllm_das/cast36.py
fi
if [[ "$D_OVERLAY" == castslots72 && ! -e logs/check_peer39.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    timeout -k 15 195 python3 -u check_peer39.py >logs/check_peer39.log 2>&1 || exit 1
    python3 lease.py check || exit 1
    grep -q '^verified EP16' logs/check_peer39.log || exit 1
    PYTHONPATH="$PWD/pipe60" timeout -k 15 265 python3 -u route39.py >logs/route39.log 2>&1
  ) || echo "Exclude shared quantization"
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == localq72 ]]; then
  test -f libpeer35.so && test -f libtp_index.so && test -f libtp_row.so
  test "$(grep -c '^exact ' logs/probe_index_tp72.log)" -eq 40
  grep -q '^verified (12, 2, 3, False)' logs/ihc_prefetch36.log
  grep -q '^verified EP16' logs/check_peer35.log
  grep -q '^verified 16 ranks, 77 layers, peer32/35' logs/route35.log
  cmp tp_index.py "$D_OVERLAY"/hcu_vllm_das/tp_index.py
  test -f libpeer36.so
  grep -q '^verified EP16' logs/check_peer36.log
  grep -q '^verified 16 ranks, 77 layers, peer35/36' logs/route36.log
  grep -q '^verified cast36 over 24 inputs' logs/cast36.log
  cmp cast36.py "$D_OVERLAY"/hcu_vllm_das/cast36.py
  test -f libpeer39.so
  grep -q '^verified EP16' logs/check_peer39.log
  grep -q '^verified 16 ranks, 77 layers, peer36/39' logs/route39.log
fi
if [[ "$D_OVERLAY" == localq72 && ! -e logs/check_act36.log ]]; then
  VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HIP_VISIBLE_DEVICES=0 timeout -k 10 130 python3 -u check_act36.py >logs/check_act36.log 2>&1 || echo "Exclude fused SiLU"
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == act72 ]]; then
  test -f libpeer35.so && test -f libtp_index.so && test -f libtp_row.so
  test "$(grep -c '^exact ' logs/probe_index_tp72.log)" -eq 40
  grep -q '^verified (12, 2, 3, False)' logs/ihc_prefetch36.log
  grep -q '^verified EP16' logs/check_peer35.log
  grep -q '^verified 16 ranks, 77 layers, peer32/35' logs/route35.log
  cmp tp_index.py "$D_OVERLAY"/hcu_vllm_das/tp_index.py
  test -f libpeer36.so
  grep -q '^verified EP16' logs/check_peer36.log
  grep -q '^verified 16 ranks, 77 layers, peer35/36' logs/route36.log
  test -f libact36.so
  cmp act36.py "$D_OVERLAY"/hcu_vllm_das/act36.py
  grep -q '^verified act36 3 128 inputs' logs/check_act36.log
fi
if [[ "$D_OVERLAY" == act72 && ! -e logs/check_core36.log ]]; then
  VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HIP_VISIBLE_DEVICES=0 timeout -k 10 120 python3 -u check_core36.py >logs/check_core36.log 2>&1 || echo "Exclude local quant"
  python3 lease.py check
fi
if [[ ! -e logs/core_modes36.log ]]; then
  VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HIP_VISIBLE_DEVICES=0 timeout -k 10 110 python3 -u core_modes36.py >logs/core_modes36.log 2>&1 || echo "Exclude Core quant candidates"
  python3 lease.py check
fi
if [[ ! -e logs/check_peer40.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    HIP_VISIBLE_DEVICES=0 timeout -k 10 110 python3 -u light_modes36.py >logs/light_modes36.log 2>&1 || exit 1
    python3 lease.py check || exit 1
    timeout -k 15 195 python3 -u check_peer40.py >logs/check_peer40.log 2>&1 || exit 1
    python3 lease.py check || exit 1
    grep -q '^verified EP16' logs/check_peer40.log || exit 1
    PYTHONPATH="$PWD/pipe60" timeout -k 15 265 python3 -u route40.py >logs/route40.log 2>&1
  ) || echo "Exclude Adapter quant candidate"
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == double72 ]]; then
  test -f libpeer35.so && test -f libtp_index.so && test -f libtp_row.so
  test "$(grep -c '^exact ' logs/probe_index_tp72.log)" -eq 40
  grep -q '^verified (12, 2, 3, False)' logs/ihc_prefetch36.log
  grep -q '^verified EP16' logs/check_peer35.log
  grep -q '^verified 16 ranks, 77 layers, peer32/35' logs/route35.log
  cmp tp_index.py "$D_OVERLAY"/hcu_vllm_das/tp_index.py
  test -f libpeer36.so
  grep -q '^verified EP16' logs/check_peer36.log
  grep -q '^verified 16 ranks, 77 layers, peer35/36' logs/route36.log
  if [[ ! -e logs/check_peer37.log ]]; then
    VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout -k 15 195 python3 -u check_peer37.py >logs/check_peer37.log 2>&1
    python3 lease.py check
  fi
  test -f libpeer37.so
  grep -q '^verified EP16' logs/check_peer37.log
  grep -q '^verified 16 ranks, 77 layers, peer36/37/38' logs/route_split_send.log
  python3 check_bundle72.py double72
fi
if [[ "$D_OVERLAY" != double72 && ! -e logs/route_fanout.log ]]; then
  (
    export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    PYTHONPATH="$PWD/pipe60" timeout -k 15 265 python3 -u route_fanout.py >logs/route_fanout.log 2>&1
  ) || echo "Exclude EP16 fanout"
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == coreq72 ]]; then
  test -f libpeer35.so && test -f libtp_index.so && test -f libtp_row.so
  test "$(grep -c '^exact ' logs/probe_index_tp72.log)" -eq 40
  grep -q '^verified (12, 2, 3, False)' logs/ihc_prefetch36.log
  grep -q '^verified EP16' logs/check_peer35.log
  grep -q '^verified 16 ranks, 77 layers, peer32/35' logs/route35.log
  cmp tp_index.py "$D_OVERLAY"/hcu_vllm_das/tp_index.py
  test -f libpeer36.so
  grep -q '^verified EP16' logs/check_peer36.log
  grep -q '^verified 16 ranks, 77 layers, peer35/36' logs/route36.log
  grep -q '^verified cast36 over 24 inputs' logs/cast36.log
  cmp cast36.py "$D_OVERLAY"/hcu_vllm_das/cast36.py
  test -f libpeer40.so
  grep -q '^verified EP16' logs/check_peer40.log
  grep -q '^verified 16 ranks, 77 layers, peer36/40' logs/route40.log
  python3 check_bundle72.py coreq72
fi
profile_args=()
if [[ -n ${D_PROFILE_DIR:-} ]]; then
  profile_args=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"'"$D_PROFILE_DIR"'","torch_profiler_activities":["CUDA"],"torch_profiler_with_stack":false,"torch_profiler_dump_cuda_time_total":false,"ignore_frontend":true,"max_iterations":2}')
fi
if [[ ${D_NUMA:-0} == 1 ]]; then
  profile_args+=(--numa-bind --numa-bind-nodes 0 0 0 0 0 0 0 0 1 1 1 1 1 1 1 1)
fi
if [[ ${D_SHARD_SAMPLE:-0} == 1 ]]; then
  profile_args+=(--enable-batch-sharded-sampling)
fi
exec vllm serve /model_copy/Hy4-Channel-INT4-w4a8 \
  "${profile_args[@]}" \
  --trust-remote-code \
  --dtype bfloat16 \
  --quantization compressed-tensors \
  --host 127.0.0.1 \
  --port 29330 \
  --tensor-parallel-size "${D_TP:-1}" \
  --enable-expert-parallel \
  --all2all-backend deepep_low_latency \
  --moe-backend deep_gemm \
  --attention-backend FLASHMLA_SPARSE \
  --kv-cache-dtype auto \
  --speculative-config '{"method":"dfly","enforce_eager":'"${D_DRAFT_EAGER:-true}"',"num_speculative_tokens":'"${D_K:-5}"',"rejection_sample_method":"synthetic","synthetic_acceptance_length":4.0}' \
  --max-model-len 135168 \
  --max-num-batched-tokens "${D_MAX_BATCHED_TOKENS:-72}" \
  --gpu-memory-utilization "${D_MEM:-0.90}" \
  --enable-prefix-caching \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --default-chat-template-kwargs '{"reasoning_effort":"no_think"}' \
  --kv-transfer-config '{"kv_connector":"DecodeBenchConnector","kv_role":"kv_both","kv_connector_extra_config":{"startup_fill":true}}' \
  --compilation-config "$D_COMPILATION_CONFIG" \
  --data-parallel-size "${D_DP:-16}" \
  --data-parallel-size-local "${D_DP:-16}" \
  --data-parallel-address 127.0.0.1 \
  --data-parallel-rpc-port 29331 \
  --prefill-schedule-interval "${D_INTERVAL:-1}" \
  --api-server-count "${D_APIS:-1}" \
  --max-num-seqs "${D_MAX_SEQS:-11}"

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
if [[ ${D_TUNE_INT8:-0} == 1 && ! -f lt_k5.ready ]]; then
  if [[ "$D_OVERLAY" == small5 ]]; then
    HIP_VISIBLE_DEVICES=3 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u check_small5.py >logs/check_small5.log 2>&1
    python3 lease.py check
  fi
  HIP_VISIBLE_DEVICES=3 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u bench_mqa6.py >logs/bench_mqa6.log 2>&1 || echo "See logs/bench_mqa6.log"
  python3 lease.py check
  HIP_VISIBLE_DEVICES=3 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u tune_k5.py >logs/tune_k5.log 2>&1 || echo "See logs/tune_k5.log"
  python3 lease.py check
fi
if [[ ${D_HIPC52:-0} == 1 && ! -e hipc52.json ]]; then
  HIP_VISIBLE_DEVICES=3 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u tune_hipc52.py >logs/tune_hipc52.log 2>&1 || echo "See logs/tune_hipc52.log"
  python3 lease.py check
fi
if [[ ${D_HIPC52:-0} == 1 && ! -e tiles52.json ]]; then
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -u place52.py >logs/place52.log 2>&1 || echo "See logs/place52.log"
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == profile48 && ! -e logs/check_mqa_48.log ]]; then
  HIP_VISIBLE_DEVICES=3 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u check_mqa_48.py >logs/check_mqa_48.log 2>&1 || echo "See logs/check_mqa_48.log"
  python3 lease.py check
fi
if [[ ${D_TUNE_HIPC48:-0} == 1 && -f logs/profile48/loads44_15_00768.npy ]]; then
  HIP_VISIBLE_DEVICES=3 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u check_mqa_48.py --edges >logs/check_edges.log 2>&1 || echo "See logs/check_edges.log"
  python3 lease.py check
  if [[ ! -e hipc48.json ]]; then
    HIP_VISIBLE_DEVICES=3 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u tune_hipc52.py 48 >logs/tune_hipc48.log 2>&1 || echo "See logs/tune_hipc48.log"
    python3 lease.py check
  fi
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -u place48.py >logs/place48.log 2>&1 || echo "See logs/place48.log"
  python3 lease.py check
fi
if [[ ${D_TUNE_MLA48:-0} == 1 ]]; then
  HIP_VISIBLE_DEVICES=3 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u tune_mla48.py >logs/tune_mla48.log 2>&1 || echo "See logs/tune_mla48.log"
  python3 lease.py check
fi
if [[ ${D_TUNE_TP48:-0} == 1 || ${D_TUNE_TP48:-0} == wide || ${D_TUNE_TP48:-0} == proto ]]; then
  tp_log=logs/tune_tp48.log
  if [[ $D_TUNE_TP48 == proto ]]; then tp_log=logs/tune_tp48_supported.log; fi
  if [[ $D_TUNE_TP48 == wide ]]; then tp_log=logs/tune_tp48_wide.log; fi
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u tune_tp48.py >"$tp_log" 2>&1 || echo "See $tp_log"
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == gather48 ]]; then
  HIP_VISIBLE_DEVICES=2,3 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -u check_gather48.py >logs/check_gather48.log 2>&1
  python3 lease.py check
fi
if [[ ${D_TUNE_TILE:-0} == 1 ]]; then
  HIP_VISIBLE_DEVICES=4 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u tune_ihc48.py >logs/tune_ihc48.log 2>&1 || echo "See logs/tune_ihc48.log"
  python3 lease.py check
  HIP_VISIBLE_DEVICES=3 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u tune_tile.py >logs/tune_tile.log 2>&1 || echo "See logs/tune_tile.log"
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == cap24k5 ]]; then
  HIP_VISIBLE_DEVICES=3 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u check_cap24.py >logs/check_cap24.log 2>&1
  python3 lease.py check
fi
if [[ ${D_TUNE_EP48:-0} == 1 ]]; then
  VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u tune_ep48.py >logs/tune_ep48.log 2>&1 || echo "See logs/tune_ep48.log"
  python3 lease.py check
fi
if [[ ${D_TUNE_GATE48:-0} == 1 ]]; then
  HIP_VISIBLE_DEVICES=3 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u tune_gate48.py >logs/tune_gate48.log 2>&1 || echo "See logs/tune_gate48.log"
  python3 lease.py check
fi
if [[ ${D_TUNE_ORDER:-0} == 1 ]]; then
  HIP_VISIBLE_DEVICES=3 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u tune_order.py >logs/tune_order.log 2>&1 || echo "See logs/tune_order.log"
  python3 lease.py check
fi
if [[ ${D_TUNE_MM48:-0} == 1 ]]; then
  HIP_VISIBLE_DEVICES=3 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u tune_mm48.py >logs/tune_mm48.log 2>&1 || echo "See logs/tune_mm48.log"
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == idx48 ]]; then
  D_EP_LAYOUT=1 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u tune_ep48.py >logs/layout_ep48.log 2>&1 || echo "See logs/layout_ep48.log"
  python3 lease.py check
  HIP_VISIBLE_DEVICES=3 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u tune_kpart48.py >logs/tune_kpart48.log 2>&1 || echo "See logs/tune_kpart48.log"
  python3 lease.py check
fi
if [[ ${D_TUNE_MORE:-0} == 1 && -f logs/profile48/loads44_15_00768.npy ]]; then
  HIP_VISIBLE_DEVICES=3 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u tune_hipc52.py 48 extended >logs/tune_hipc_more.log 2>&1 || echo "Extended HIPC search failed"
  python3 lease.py check
fi
if [[ ${D_SIGNAL_TEST:-0} == 1 ]]; then
  HIP_VISIBLE_DEVICES=3 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u check_signal48.py >logs/check_signal48.log 2>&1 || echo "Signal check failed"
  python3 lease.py check
fi
if [[ ${D_SIGNAL_TEST:-0} == 1 ]] && grep -q '^verified signal48 ' logs/check_signal48.log; then
  D_EP_SBO=1 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u tune_ep48.py >logs/probe_overlap48.log 2>&1 || echo "See logs/probe_overlap48.log"
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == ag48 || "$D_OVERLAY" == agmask48 ]]; then
  probe_log=logs/probe_aiter_$D_OVERLAY.log
  tp_work=$(mktemp -d "$PWD/logs/tp48.XXXXXXXX")
  TP_WORK="$tp_work" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none \
    timeout -k 15 180 python3 -m torch.distributed.run --standalone --nproc-per-node=16 probe_aiter48.py > "$probe_log" 2>&1
  rmdir "$tp_work" 2>/dev/null || true
  python3 lease.py check
  [[ $(grep -c '^exact ' "$probe_log") == 24 ]]
fi
if [[ "$D_OVERLAY" == mask48 || "$D_OVERLAY" == agmask48 ]]; then
  HIP_VISIBLE_DEVICES=3 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u check_mask48.py >logs/check_mask48.log 2>&1
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == agmask48 ]] && [[ $(grep -c "^exact " logs/tune_layout48.log 2>/dev/null || true) != 4 ]]; then
  HIP_VISIBLE_DEVICES=3 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u tune_layout48.py >logs/tune_layout48.log 2>&1 || echo "See logs/tune_layout48.log"
  python3 lease.py check
fi
if [[ "$D_OVERLAY" == stack48 ]]; then
  HIP_VISIBLE_DEVICES=3 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u check_lt48.py >logs/check_lt48.log 2>&1 || echo "See logs/check_lt48.log"
  python3 lease.py check
  HIP_VISIBLE_DEVICES=3 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u check_stack48.py >logs/check_stack48.log 2>&1
  python3 lease.py check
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

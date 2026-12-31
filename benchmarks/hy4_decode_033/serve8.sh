#!/usr/bin/env bash
# Single-node, 8 x gfx938. Requires the matching 0.33 adapter and plugin wheels.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/ep8"
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo VLLM_HOST_IP=127.0.0.1
export HCU_ADAPTER_HOST=vllm
export VLLM_PLUGINS=hcu_adapter
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export ROCSHMEM_GDR_DISABLE_XDP=1
export DEEP_EP_NORMAL_MNVL=1
export GPU_MAX_HW_QUEUES=2
export VLLM_HCU_USE_CUSTOM_OPS=1
export TOKENIZERS_PARALLELISM=false
export HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES=hy4-ct-w4a8,hy4-vl,hy4-dfly,hy4-pcp-dfly,bytelevel-prompt-tail
export VLLM_DEEPEP_BUFFER_SIZE_MB=4096
export HCU_VLLM_HY4_IHC_LAUNCH=1
export HCU_VLLM_HY4_DENSE_FUSION=1
export HCU_VLLM_HY4_FUSED_ROUTING=1
export VLLM_HCU_ENABLE_BYTELEVEL_DETOKENIZER_TAIL=1
export HCU_VLLM_HY4_LL_TUNING=1
export HCU_VLLM_HY4_STANDARD_DECODE_GRAPH=1
export VLLM_USE_BREAKABLE_CUDAGRAPH=1

MODEL="${MODEL:-/data_docker/Hy4-Channel-INT4-w4a8}"
exec vllm serve "$MODEL" \
  --trust-remote-code \
  --dtype bfloat16 \
  --quantization compressed-tensors \
  --host 127.0.0.1 \
  --port 29430 \
  --tensor-parallel-size 2 \
  --enable-expert-parallel \
  --all2all-backend deepep_low_latency \
  --moe-backend deep_gemm \
  --attention-backend FLASHMLA_SPARSE \
  --kv-cache-dtype auto \
  --speculative-config '{"method":"dfly","enforce_eager":false,"num_speculative_tokens":5,"rejection_sample_method":"synthetic","synthetic_acceptance_length":4.0}' \
  --max-model-len 135168 \
  --max-num-batched-tokens 90 \
  --gpu-memory-utilization 0.88 \
  --enable-prefix-caching \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --default-chat-template-kwargs '{"reasoning_effort":"no_think"}' \
  --kv-transfer-config '{"kv_connector":"DecodeBenchConnector","kv_role":"kv_both","kv_connector_extra_config":{"startup_fill":true}}' \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,2,4,6,12,18,24,30,36,42,48,54,60,66,72,78,84,90]}' \
  --data-parallel-size 4 \
  --data-parallel-size-local 4 \
  --data-parallel-address 127.0.0.1 \
  --data-parallel-rpc-port 29431 \
  --prefill-schedule-interval 1 \
  --api-server-count 8 \
  --max-num-seqs 15

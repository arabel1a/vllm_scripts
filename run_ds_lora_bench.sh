#!/bin/bash
# r8-vs-r16 tax A/B serve: production config (dspark5, prefix, async, overlap),
# parameterized adapter rank. ADAPTER / MAX_LORA_RANK / PORT from env.
set -u
MAX_LORA_RANK="${MAX_LORA_RANK:-16}"
ADAPTER="${ADAPTER:-/data/models/DeepSeek-V4-Flash-0731-lora-ms-rank16}"
PORT="${PORT:-1996}"

export VLLM_DISABLE_COMPILE_CACHE=1
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE="AIV"
export HCCL_BUFFSIZE=1024
export VLLM_ASCEND_LORA_MOE_OVERLAP=1
export VLLM_SERVER_DEV_MODE=1

vllm serve "/data/models/DeepSeek-V4-Flash-0731-w8a8" \
  --safetensors-load-strategy 'prefetch' \
  --max-model-len 90000 \
  --max-num-batched-tokens 16384 \
  --served-model-name ds \
  --gpu-memory-utilization 0.9 \
  --max-num-seqs 8 \
  --data-parallel-size 1 \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --quantization ascend \
  --port "$PORT" \
  --block-size 32 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --tokenizer-mode deepseek_v4 \
  --tool-call-parser deepseek_v4 \
  --enable-auto-tool-choice \
  --reasoning-parser deepseek_v4 \
  --async-scheduling \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false},"enable_cpu_binding": "true","multistream_overlap_shared_expert":false}' \
  --enable-lora \
  --max-loras 2 \
  --max-lora-rank "$MAX_LORA_RANK" \
  --lora-modules lora-adapter1="$ADAPTER" lora-adapter2="$ADAPTER" \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"greedy"}'

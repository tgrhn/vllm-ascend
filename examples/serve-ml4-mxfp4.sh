#!/usr/bin/env bash
# Mistral Large 4, msModelSlim W4A4C8, one Ascend 950DT node.
# Run inside a vLLM Ascend container with the checkpoint mounted read-only.
# Usage: bash serve-ml4-mxfp4.sh /path/to/quantized
set -euo pipefail

model=${1:-${MODEL_PATH:-/mnt/share/t00968554/ml4-mxfp4-20261225-1957/quantized}}
for file in params.json tekken.json quant_model_description.json quant_model_weights.safetensors.index.json; do
    [[ -s "$model/$file" ]] || { echo "Missing $model/$file" >&2; exit 1; }
done
grep -q '"W4A4_MXFP4"' "$model/quant_model_description.json" || {
    echo "Expected msModelSlim W4A4_MXFP4 weights" >&2
    exit 1
}

export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export HCCL_OP_EXPANSION_MODE=AIV PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_ENGINE_READY_TIMEOUT_S=1800 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1

exec vllm serve "$model" \
    --host "${HOST:-127.0.0.1}" --port "${PORT:-18793}" --served-model-name ml4 \
    --config-format mistral --tokenizer-mode mistral --quantization ascend \
    --tensor-parallel-size 8 --enable-expert-parallel --safetensors-load-strategy lazy \
    --max-model-len "${MAX_MODEL_LEN:-133120}" --max-num-seqs 8 --max-num-batched-tokens 4096 \
    --gpu-memory-utilization 0.92 --no-enable-prefix-caching --generation-config vllm \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4,8,16,32]}' \
    --speculative-config '{"method":"dspark","num_speculative_tokens":3,"enforce_eager":true}' \
    --attention-config '{"indexer_kv_dtype":"fp8"}' --kv-cache-dtype fp8

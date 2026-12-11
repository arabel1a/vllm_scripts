# env setup
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
EXPERIMENT=${EXPERIMENT:-2026_09_21_ds_lora_ep_prof}
PROF_DIR=${PROF_DIR:-${SCRIPT_DIR}/logs/${EXPERIMENT}/qlora_profile}
SERVICE_SCRIPT=${SERVICE_SCRIPT:-run_ds_lora.sh}
mkdir -p ${SCRIPT_DIR}/logs/${EXPERIMENT}
MODEL_PREPARE_TIMEOUT_S=700
PROCESS_KILL_TIMEOUT_S=30


# vllm service setup
export PORT=1995
URL=http://localhost:${PORT}/v1/chat/completions
MODEL_TAG=DeepSeek-V4-Flash-0731-w8a8
export SERVED_MODEL_NAME="ds"
export MODEL="/data/models/${MODEL_TAG}"
export SERVED_MODEL_NAME_LORA="lora-adapter1"
PROFILE_MODEL=${PROFILE_MODEL:-$SERVED_MODEL_NAME_LORA}
# PROFILE_MODEL=${PROFILE_MODEL:-$SERVED_MODEL_NAME}



# qlora
echo "qlora"
export VLLM_TORCH_PROFILER_DIR="${PROF_DIR}"
nohup bash ${SCRIPT_DIR}/${SERVICE_SCRIPT} &> ${SCRIPT_DIR}/logs/$EXPERIMENT/log_serve_vllm_${MODEL_TAG}.txt &

READY=0
for i in $(seq 1 $((MODEL_PREPARE_TIMEOUT_S / 10))); do
    if curl -sf -m 3 -o /dev/null http://localhost:${PORT}/health; then READY=1; break; fi
    sleep 10
done
if [ "$READY" != "1" ]; then echo "service not ready after ${MODEL_PREPARE_TIMEOUT_S}s, aborting"; exit 1; fi

# warmup
python run_evalscope.py \
    --number 8 \
    --parallel 8 \
    --model $PROFILE_MODEL \
    --api openai \
    --url $URL \
    --dataset random \
    --seed 42 \
    --tokenizer-path $MODEL \
    --min-prompt-length 8192 \
    --max-prompt-length 8192 \
    --min-tokens 16 \
    --max-tokens 16 \
    --prefix-length 0 \
    --extra-args '{"ignore_eos": true}' \
    --outputs-dir ${SCRIPT_DIR}/logs/${EXPERIMENT} \
    --rate -1

curl -sf -X POST http://localhost:${PORT}/start_profile || { echo "start_profile failed"; exit 1; }
python run_evalscope.py \
    --number 8 \
    --parallel 8 \
    --model $PROFILE_MODEL \
    --api openai \
    --url $URL \
    --dataset random \
    --seed 43 \
    --tokenizer-path $MODEL \
    --min-prompt-length 8192 \
    --max-prompt-length 8192 \
    --min-tokens 128 \
    --max-tokens 128 \
    --prefix-length 0 \
    --extra-args '{"ignore_eos": true}' \
    --outputs-dir ${SCRIPT_DIR}/logs/${EXPERIMENT} \
    --rate -1
curl -sf -X POST http://localhost:${PORT}/stop_profile || echo "WARNING: stop_profile failed"
# python -c 'from torch_npu.profiler.profiler import analyse; analyse("/tmp/ds_prof")'

# kill the whole service tree (front-end SIGTERM leaves orphaned EngineCore/workers)
PID=$(ps -ef | grep "vllm serve ${MODEL}" | grep -v grep | awk '{print $2}')
kill $PID 2>/dev/null
sleep $PROCESS_KILL_TIMEOUT_S
for p in $(ps -eo pid,args | grep -E "VLLM::|EngineCore|vllm serve" | grep -v grep | awk '{print $1}'); do kill -9 $p 2>/dev/null; done
sleep 3
if curl -sf -m 2 -o /dev/null http://localhost:${PORT}/health; then
    echo "ERROR: port ${PORT} still serving, processes may remain"
else
    echo "service stopped cleanly"
fi

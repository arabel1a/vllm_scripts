# env setup
EXPERIMENT="2026_11_27_ds_w8a8_ep_lora_dspark5_new_dataset32_mnbt16k_nomtp_refactoring"
EXPERIMENT_DIR=logs/${EXPERIMENT}
mkdir -p $EXPERIMENT_DIR

MODEL_PREPARE_TIMEOUT_S=700
PROCESS_KILL_TIMEOUT_S=30

# vllm service setup
PORT=1995
URL=http://0.0.0.0:${PORT}/v1/chat/completions
MODEL_TAG=DeepSeek-V4-Flash-0731-w8a8
MODEL_DIR=/data/models
MODEL="${MODEL_DIR}/${MODEL_TAG}"
MODEL_NAME=ds
MODEL_NAME_LORA="lora-adapter1"

# evalscope setup
BATCH_SIZE=8
WARMUP_NUM=8
SAMPLES_NUM=32
DATASET_PATH=data/dataset.jsonl


# vllm serve
nohup bash run_ds_lora.sh &> $EXPERIMENT_DIR/log_serve_vllm_lora_${MODEL_TAG}.txt &
sleep $MODEL_PREPARE_TIMEOUT_S

evalscope perf \
    --model $MODEL_NAME_LORA \
    --parallel $BATCH_SIZE \
    --number $SAMPLES_NUM \
    --warmup-num $WARMUP_NUM \
    --api openai \
    --url $URL \
    --seed 42 \
    --outputs-dir $EXPERIMENT_DIR \
    --dataset line_by_line \
    --dataset-path ${DATASET_PATH} \
    --tokenizer-path $MODEL \

evalscope perf \
    --model $MODEL_NAME \
    --parallel $BATCH_SIZE \
    --number $SAMPLES_NUM \
    --warmup-num $WARMUP_NUM \
    --api openai \
    --url $URL \
    --seed 42 \
    --outputs-dir $EXPERIMENT_DIR \
    --dataset line_by_line \
    --dataset-path ${DATASET_PATH} \
    --tokenizer-path $MODEL \

PID=$(ps -ef | grep "vllm serve ${MODEL}" | grep -v grep | awk '{print $2}')
kill $PID
echo "Killed $PID"
sleep $PROCESS_KILL_TIMEOUT_S

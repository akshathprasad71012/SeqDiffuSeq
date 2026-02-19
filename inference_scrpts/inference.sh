#!/bin/bash

MODEL_NAME=""
SCHEDULE_PATH=""
DATA_NAME=""
STEPS=1000
USE_DDIM="False"
USE_DPM="False"
OUT_DIR=""
SEED=10708
GEN_BY_Q="False"
GEN_BY_MIX="False"
MIX_PROB=0
MIX_PART=1
TOP_P=-1
CLAMP="no_clamp"
BATCH_SIZE=10
NUM_SAMPLES=-1
SEQ_LEN=64
SAVE_ATTENTIONS="yes"
TOKENIZER_TYPE="byte-level"

while [[ $# -gt 0 ]]; do
  case $1 in
    --model_path)    MODEL_NAME="$2"; shift 2 ;;
    --schedule_path) SCHEDULE_PATH="$2"; shift 2 ;;
    --data_name)     DATA_NAME="$2"; shift 2 ;;
    --steps)         STEPS="$2"; shift 2 ;;
    --out_dir)       OUT_DIR="$2"; shift 2 ;;
    --seed)          SEED="$2"; shift 2 ;;
    --gen_by_q)      GEN_BY_Q="$2"; shift 2 ;;
    --gen_by_mix)    GEN_BY_MIX="$2"; shift 2 ;;
    --mix_prob)      MIX_PROB="$2"; shift 2 ;;
    --mix_part)      MIX_PART="$2"; shift 2 ;;
    --top_p)         TOP_P="$2"; shift 2 ;;
    --clamp)         CLAMP="$2"; shift 2 ;;
    --batch_size)    BATCH_SIZE="$2"; shift 2 ;;
    --num_samples)   NUM_SAMPLES="$2"; shift 2 ;;
    --seq_len)       SEQ_LEN="$2"; shift 2 ;;
    --use_ddim)      USE_DDIM="True"; shift 1 ;;
    --use_dpm)       USE_DPM="True"; shift 1 ;;
    --tokenizer)     TOKENIZER_TYPE="$2"; shift 2 ;;
    *) echo "Unknown parameter passed: $1"; exit 1 ;;
  esac
done

if [ -z "$MODEL_NAME" ] || [ -z "$SCHEDULE_PATH" ] || [ -z "$DATA_NAME" ]; then
    echo "Error: --model_name, --schedule_path, and --data_name are required."
    exit 1
fi

if [ -z "$OUT_DIR" ]; then
    OUT_DIR="${MODEL_NAME}"
fi

VAL_TXT="./data/${DATA_NAME}/test"
DIFFUSION_STEPS=${STEPS}

python -u inference_main.py \
    --model_name_or_path "${MODEL_NAME}" \
    --sequence_len_src 128 \
    --batch_size "${BATCH_SIZE}" \
    --num_samples "${NUM_SAMPLES}" \
    --top_p "${TOP_P}" \
    --time_schedule_path "${SCHEDULE_PATH}" \
    --seed "${SEED}" \
    --val_txt_path "${VAL_TXT}" \
    --generate_by_q "${GEN_BY_Q}" \
    --generate_by_mix "${GEN_BY_MIX}" \
    --out_dir "${OUT_DIR}" \
    --diffusion_steps "${DIFFUSION_STEPS}" \
    --clamp "${CLAMP}" \
    --sequence_len "${SEQ_LEN}" \
    --generate_by_mix_prob "${MIX_PROB}" \
    --generate_by_mix_part "${MIX_PART}" \
    --use_ddim "${USE_DDIM}" \
    --use_dpm "${USE_DPM}" \
    --tokenizer_type ${TOKENIZER_TYPE} \
    --save_attentions "${SAVE_ATTENTIONS}"
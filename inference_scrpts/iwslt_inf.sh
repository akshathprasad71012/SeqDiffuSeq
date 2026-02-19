#!/bin/bash


MODEL_NAME=$1
SCHEDULE_PATH=$2
DATA_NAME=$3
STEPS=$4
SOLVER=$5
USE_DDIM=False
USE_DPM=False
case "$5" in
    --use_ddim)     USE_DDIM=True;;
    
    --use_dpm)      USE_DPM=True; shift ;;
esac

if [ -z "$OUT_DIR" ]; then
    OUT_DIR=${MODEL_NAME}
fi

SEED=${6:-10708}
GEN_BY_Q=${7:-"False"}
GEN_BY_MIX=${8:-"False"}
MIX_PROB=${9:-0}
MIX_PART=${10:-1}

TOP_P=-1
CLAMP="no_clamp"
BATCH_SIZE=10
DIFFUSION_STEPS=${STEPS}
NUM_SAMPLES=-1
SEQ_LEN=64
VAL_TXT="./data/${DATA_NAME}/test"


python -u inference_main.py --model_name_or_path ${MODEL_NAME} --sequence_len_src 128 \
--batch_size ${BATCH_SIZE} --num_samples ${NUM_SAMPLES} --top_p ${TOP_P} --time_schedule_path ${SCHEDULE_PATH} \
--seed ${SEED} --val_txt_path ${VAL_TXT} --generate_by_q ${GEN_BY_Q} --generate_by_mix ${GEN_BY_MIX} \
--out_dir ${OUT_DIR} --diffusion_steps ${DIFFUSION_STEPS} --clamp ${CLAMP} --sequence_len ${SEQ_LEN} --generate_by_mix_prob ${MIX_PROB} --generate_by_mix_part ${MIX_PART} --use_ddim ${USE_DDIM} --use_dpm ${USE_DPM} --save_attentions yes
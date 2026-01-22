#!/bin/bash

# model list:
# monolingual LLMs
# mistralai/Mixtral-8x7B-Instruct-v0.1
# berkeley-nest/Starling-LM-7B-alpha
# meta-llama/Llama-2-13b-chat-hf
# teknium/OpenHermes-2.5-Mistral-7B

# multilingual lLMs
# bigscience/mt0-xxl
# allenai/mtk-instruct-11b-def-pos # the size of this mode is 13B instead of 11B
# bigscience/bloomz-7b1

REPO=$PWD
GPU=${1:-1}
MODEL=${2:-"teknium/OpenHermes-2.5-Mistral-7B"}
MODEL_TYPE=${3:-llama}
PATTERN_ID=${4:-0}
# DATA_DIR=${5:-"$REPO/download/udpos"}
DATA_DIR=${5:-"$REPO/download/toy"}
OUT_DIR=${6:-"$REPO/outputs/"}

TASK='udpos-llm'
export CUDA_VISIBLE_DEVICES=$GPU
# LANGS='en,af,ar,az,bg,bn,de,el,es,et,eu,fa,fi,fr,gu,he,hi,hu,id,it,ja,jv,ka,kk,ko,lt,ml,mr,ms,my,nl,pa,pl,pt,qu,ro,ru,sw,ta,te,th,tl,tr,uk,ur,vi,yo,zh' # ner
# LANGS="az,bn,gu,jv,ka,ml,ms,my,pa,qu,sw,vi,zh"
# LANGS='en,af,ar,bg,de,el,es,et,eu,fa,fi,fr,he,hi,hu,id,it,ja,kk,ko,lt,mr,nl,pl,pt,ro,ru,ta,te,th,tl,tr,uk,ur,vi,wo,yo,zh' # udpos
LANGS='de'
MAX_LENGTH=1024

SEED=42

EVAL_BATCH_SIZE=32


runfewshot(){
  NAME="${MODEL}-MaxLen${MAX_LENGTH}-Pattern${PATTERN_ID}-base"
  SAVE_DIR="$OUT_DIR/$TASK/$PATTERN_ID/${NAME}/"
  RESULT_FILE="results_${TASK}_full.csv"
  mkdir -p $SAVE_DIR
  python $PWD/run_baseline/main.py \
    --model_type $MODEL_TYPE \
    --model_id $MODEL \
    --task_name $TASK \
    --data_dir $DATA_DIR \
    --per_gpu_eval_batch_size $EVAL_BATCH_SIZE \
    --max_seq_length $MAX_LENGTH \
    --output_dir $SAVE_DIR/ \
    --log_file 'train' \
    --predict_languages $LANGS \
    --overwrite_output_dir \
    --pattern_id $PATTERN_ID \
    --seed $SEED \
    --fp 16 \

  python $PWD/results_to_csv.py \
    --input_path "${SAVE_DIR}test_results.txt" \
    --save_path $RESULT_FILE \
    --name $NAME
}

runfewshot

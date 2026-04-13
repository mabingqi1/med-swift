#!/bin/bash

# show env，查看申请的卡是否正常
nvidia-smi

# install, 安装一些依赖，docker如果存在可以不用安装
# apt-get update
# apt-get install -y libgl1-mesa-glx
# apt-get install -y libglib2.0-dev

# 设置错误时立即退出
set -euo pipefail

# conda env, 激活自己的conda，注意conda安装路径
source /yinghepool/zhangshuheng/miniconda3/etc/profile.d/conda.sh
conda activate med-swift

# scripts
DIR_SCRIPTS=/yinghepool/zhangshuheng/codes/tmp/med-swift
export PYTHONPATH=$DIR_SCRIPTS

# delete cache files
rm -rf ~/.cache/modelscope/hub

# DIR_CURR
DIR_CURR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
echo "DIR_CURR: $DIR_CURR"

# DIR WORK
DIR_WORK=$(cd "$DIR_CURR/../.." && pwd) 
cd $DIR_WORK
echo "DIR_WORK: $DIR_WORK"


# DIR_OUTPUT
DIR_OUTPUT=${1:-$DIR_CURR}
echo "DIR_OUTPUT: $DIR_OUTPUT"


# CLEAR OUTPUT
rm -rf \
    $DIR_OUTPUT/last $DIR_OUTPUT/best \
    $DIR_OUTPUT/runs $DIR_OUTPUT/args.json \
    $DIR_OUTPUT/checkpoint-* $DIR_OUTPUT/images \
    $DIR_OUTPUT/inference $DIR_OUTPUT/logging.jsonl


# RUN TRAIN
CONFIG_FILE=$DIR_CURR/config_train.yaml

gpu_count=$(echo "$NVIDIA_VISIBLE_DEVICES" | awk -F ',' '{print NF}')
nproc_per_node=$gpu_count
NPROC_PER_NODE=$nproc_per_node \
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
VIDEO_MAX_PIXELS=15745600 \
VIDEO_MAX_TOKEN_NUM=76800 \
IMAGE_MAX_TOKEN_NUM=102400 \
FPS_MAX_FRAMES=7000 \
XYSIZE=384 \
ZSIZE=128 \
python -m swift.cli.main sft \
    --config $CONFIG_FILE \
    --output_dir $DIR_OUTPUT


# RUN INFER
CONFIG_FILE=$DIR_CURR/config_infer.yaml
CKPT_USE=last

# last, 先只用last
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
VIDEO_MAX_PIXELS=15745600 \
VIDEO_MAX_TOKEN_NUM=76800 \
IMAGE_MAX_TOKEN_NUM=102400 \
FPS_MAX_FRAMES=7000 \
XYSIZE=384 \
ZSIZE=128 \
python -m med_swift.cli.main infer \
    --output_dir $DIR_OUTPUT \
    --config_path $CONFIG_FILE \
    --ckpt_use $CKPT_USE


# RUN EVALUATION
CONFIG_FILE=$DIR_CURR/config_evaluation.yaml
python -m med_swift.evaluation.report_evaluation_with_report_splitter \
    --config_path $CONFIG_FILE \
    --output_dir $DIR_OUTPUT \
    --ckpt_use $CKPT_USE

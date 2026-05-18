#!/bin/bash

# show env，查看申请的卡是否正常
nvidia-smi
export FLA_TILELANG=0
# install, 安装一些依赖，docker如果存在可以不用安装
# apt-get update
# apt-get install -y libgl1-mesa-glx
# apt-get install -y libglib2.0-dev

# conda env, 激活自己的conda，注意conda安装路径
source /yinghepool/miniconda3/etc/profile.d/conda.sh
conda activate /yinghepool/mabingqi/envs/swiftv4

# scripts
DIR_SCRIPTS=/yinghepool/mabingqi/med-swift
export PYTHONPATH=$DIR_SCRIPTS:$PYTHONPATH
# delete cache files
rm -rf ~/.cache/modelscope/hub

# DIR_CURR
DIR_CURR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
echo "DIR_CURR: $DIR_CURR"

# DIR WORK
DIR_WORK=$(cd "$DIR_CURR/../../.." && pwd)
cd $DIR_WORK
echo "DIR_WORK: $DIR_WORK"

# DIR_OUTPUT
DIR_OUTPUT=$DIR_CURR/output
echo "DIR_OUTPUT: $DIR_OUTPUT"

# CLEAR OUTPUT
mkdir -p $DIR_OUTPUT
rm -rf $DIR_OUTPUT/*

# copy to output dir
cp $DIR_CURR/* $DIR_OUTPUT/

# RUN TRAIN
CONFIG_FILE=$DIR_CURR/config_train.yaml
nproc_per_node=4
NPROC_PER_NODE=$nproc_per_node \
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
VIDEO_MAX_PIXELS=157456 \
VIDEO_MAX_TOKEN_NUM=768 \
IMAGE_MAX_TOKEN_NUM=1024 \
FPS_MAX_FRAMES=70 \
python -m swift.cli.main sft \
    $CONFIG_FILE \
    --output_dir $DIR_OUTPUT \
    --response_prefix '<think>\n\n</think>\n\n'
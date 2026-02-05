#!/bin/bash

# show env，查看申请的卡是否正常
nvidia-smi

# install, 安装一些依赖，docker如果存在可以不用安装
# apt-get update
# apt-get install -y libgl1-mesa-glx
# apt-get install -y libglib2.0-dev

# conda env, 激活自己的conda，注意conda安装路径
source /yinghepool/zhangshuheng/miniconda3/etc/profile.d/conda.sh
conda activate med-swift

# delete cache files
rm -rf ~/.cache/modelscope/hub

# output
DIR_OUTPUT=$(readlink -f "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)")

# scripts
DIR_SCRIPTS=$(readlink -f "$DIR_OUTPUT"/../../../../)
export PYTHONPATH=$DIR_SCRIPTS:$PYTHONPATH

# DIR WORK
DIR_WORK=$DIR_SCRIPTS
cd $DIR_WORK

export MED_IMG_VIS=$DIR_OUTPUT/med_vis

# RUN INFER
CONFIG_FILE=$DIR_OUTPUT/config_infer.yaml

# # last
# PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
# VIDEO_MAX_PIXELS=15745600 \
# VIDEO_MAX_TOKEN_NUM=7680000 \
# IMAGE_MAX_TOKEN_NUM=1024000 \
# FPS_MAX_FRAMES=256 \
# python -m med_swift.cli.main infer \
#     --output_dir $DIR_OUTPUT \
#     --config_path $CONFIG_FILE \
#     --ckpt_use last

# # best
# PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
# VIDEO_MAX_PIXELS=15745600 \
# VIDEO_MAX_TOKEN_NUM=7680000 \
# IMAGE_MAX_TOKEN_NUM=1024000 \
# FPS_MAX_FRAMES=256 \
# python -m med_swift.cli.main infer \
#     --output_dir $DIR_OUTPUT \
#     --config_path $CONFIG_FILE \
#     --ckpt_use best

# custom ckpt
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
VIDEO_MAX_PIXELS=15745600 \
VIDEO_MAX_TOKEN_NUM=7680000 \
IMAGE_MAX_TOKEN_NUM=1024000 \
FPS_MAX_FRAMES=256 \
python -m med_swift.cli.main infer \
    --output_dir $DIR_OUTPUT \
    --config_path $CONFIG_FILE \
    --ckpt_use med_projects/zsh_chest_report/output/check_report_20260203_1_zst_qwen3vl_2b_t8_mean_full_ct_rate/checkpoint-6600

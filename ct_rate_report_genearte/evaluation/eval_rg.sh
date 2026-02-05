#!/bin/bash

# show env，查看申请的卡是否正常
nvidia-smi

# 设置错误时立即退出
set -euo pipefail

source /yinghepool/zhangshuheng/miniconda3/etc/profile.d/conda.sh
conda activate ct-rate-eval

DIR_SCRIPTS=/yinghepool/zhangshuheng/codes/med-swift/med_projects/zsh_ct_rate/evaluation
export PYTHONPATH=$DIR_SCRIPTS
cd $DIR_SCRIPTS

# cuda
CUDA_ID=0
PATH_RESULT=/yinghepool/zhangshuheng/codes/med-swift/med_projects/zsh_ct_rate/output/check_report_20260203_2_zst_qwen3vl_2b_t8_mean_full_20_epoch/inference/CT_RATE_test/infer_results-last.jsonl
# PATH_RESULT=$1

echo "Formatting output... [Swift]"
python format_output_swift.py \
    --path_result $PATH_RESULT

echo "[1/4] extracting cls results..."
CUDA_VISIBLE_DEVICES=$CUDA_ID python reportgen_evaluation/infer.py \
    --input_json $PATH_RESULT-format.json \
    --model_path /yinghepool/zhangshuheng/models/custom/CT-RATE/RadBertClassifier.pth \
    --radbert_path /yinghepool/zhangshuheng/models/custom/CT-RATE/radbert_local \
    --out_csv $PATH_RESULT-format.csv

echo "[2/4] calculating cls metrics..."
python reportgen_evaluation/calc_scores.py \
    --pred_csv $PATH_RESULT-format.csv \
    --gt_csv /yinghepool/zhangshuheng/models/custom/CT-RATE/valid_predicted_labels.csv \
    --out_json $PATH_RESULT-format_metrics_cls.json

echo "[3/4] calculating crg metrics..."
python reportgen_evaluation/crg_score.py \
    --pred_csv $PATH_RESULT-format.csv \
    --gt_csv /yinghepool/zhangshuheng/models/custom/CT-RATE/valid_predicted_labels.csv \
    --out_json $PATH_RESULT-format_metrics_crg.json

echo "[4/4] calculating nlg metrics..."
python reportgen_evaluation/nlg_metrics.py \
    --pred_json $PATH_RESULT-format.json \
    --gt_json /yinghepool/zhangshuheng/models/custom/CT-RATE/ground_truth.json \
    --out_json $PATH_RESULT-format_metrics_nlg.json



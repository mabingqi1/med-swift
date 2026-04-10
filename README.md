# med-projects

本仓库用于沉淀医学算法训练任务的目录规范，目标是同时服务：
- 算法同学快速落地训练/推理/评测
- LLM 自动化串联实验配置、运行脚本与文档生成

以下规范基于当前 `report_generate` 的实际结构整理。

## 1. 目录总览（以 `report_generate/zsh_head_ct_thick` 为例）

```text
med-projects/
└── report_generate/
    └── zsh_head_ct_thick/
        ├── README.md                        # 任务级说明（数据定义、输出字段、注意事项）
        ├── datasets/                        # 数据集注册
        │   ├── head_report_e2e_tiantan.py
        │   ├── head_report_e2e_yimai.py
        │   └── head_report_e2e_test.py
        ├── templates/                       # 模板注册（图像/视频预处理、token替换）
        │   └── med_qwen3_vl.py
        └── exps/                            # 实验目录（一组配置 + 启动脚本）
            └── 20260212_1_qwen3vl_4b_full_multi_channel_128/
                ├── README.md                # 本实验设置说明
                ├── config_train.yaml        # 训练配置
                ├── config_infer.yaml        # 推理配置
                ├── config_evaluation.yaml   # 评测配置
                ├── k8s_train.sh             # 训练+推理+评测一体脚本
                ├── k8s_infer.sh             # 推理+评测脚本
                ├── k8s_train.yaml           # K8S 资源配置（train）
                └── k8s_infer.yaml           # K8S 资源配置（infer）
```

## 2. 分层职责

- `任务层（zsh_head_ct_thick）`
- 负责“通用能力定义”，包括数据注册和模板注册。
- 不放具体某次实验超参；实验差异统一放到 `exps/*`。

- `datasets/`
- 每个文件注册一个或多个 `dataset_name`。
- `dataset_name` 必须与 `config_train.yaml` / `config_infer.yaml` 中引用名完全一致。
- 负责把原始样本行转换为训练所需 `messages/videos/data/source` 格式。

- `templates/`
- 注册 `template_type`（例如 `med-Qwen3VL-channel`）。
- `config_train.yaml` 的 `template` 字段必须引用这里已注册的模板名。
- 放置与模态处理强相关的逻辑（窗宽窗位、多通道、采样策略、尺寸约束）。

- `exps/<exp_name>/`
- 一个目录对应一次可复现实验。
- 目录内必须自包含 train/infer/eval 配置和可执行脚本。
- `README.md` 写清楚本实验关键设定（如通道、分辨率、训练策略）。

## 3. 实验目录命名建议

建议格式：

```text
YYYYMMDD_<index>_<model>_<train_type>_<key_setting>
```

示例：
- `20260212_1_qwen3vl_4b_full_multi_channel_128`

含义：
- `20260212`：实验发起日期
- `1`：当日第几个实验
- `qwen3vl_4b`：主模型
- `full`：训练方式（如 full/lora）
- `multi_channel_128`：关键差异参数

## 4. 配置文件约定

- `config_train.yaml`
- 训练超参与数据集定义。
- 包含 `model/template/train_type/dataset/val_dataset/custom_register_path` 等核心字段。

- `config_infer.yaml`
- 推理引擎与请求参数。
- 常见字段：`model_id_or_path/adapters/max_batch_size/request_config/pred_name`。

- `config_evaluation.yaml`
- 评测阶段输入输出字段与外部服务配置。
- 常见字段：`pred_name/probs_name/findings_prefix/impressions_prefix/url_report_splitter`。

- `custom_register_path`
- 统一写相对任务目录的 python 文件路径（`datasets/*.py`, `templates/*.py`）。
- 目的：保证 train/infer 时自动加载自定义注册逻辑。

## 5. 脚本与 K8S 配置约定

- `k8s_train.sh`
- 通常串联 `sft -> infer -> evaluation`，用于完整回归。

- `k8s_infer.sh`
- 通常执行 `infer -> evaluation`，用于已训练模型的评估。

- `k8s_train.yaml` / `k8s_infer.yaml`
- 管理 pod 名称、GPU 型号数量、镜像、命名空间及脚本参数。
- `cmd` 可选：若不写 `cmd`，默认执行同目录同名前缀脚本（如 `k8s_train.yaml -> k8s_train.sh`，`k8s_infer.yaml -> k8s_infer.sh`）。
- `cmd_args` 可选：作为脚本第一个参数传入，通常用于指定 `DIR_OUTPUT`。
- 当 `cmd_args` 未提供时，输出目录默认使用脚本所在目录（`k8s_*.sh` 中的默认逻辑）。
- 当 `cmd_args` 提供时，输出目录写入 `cmd_args` 指定路径。
- `cmd_args` 主要用于给 LLM 指定产物落盘位置；LLM 生成配置时应按规范放到指定目录。
- 在 `k8s_*.yaml` 中，可按场景增加或取消 `cmd_args` 注释：需要固定输出目录时取消注释并填写路径，不需要时保留注释或移除字段。

## 6. 新任务落地最小清单

1. 在 `report_generate/<task_name>/datasets` 注册训练/验证/测试数据集。
2. 在 `report_generate/<task_name>/templates` 注册模板并确定 `template_type`。
3. 新建 `report_generate/<task_name>/exps/<exp_name>/`。
4. 填写 `config_train.yaml`、`config_infer.yaml`、`config_evaluation.yaml`。
5. 填写 `k8s_train.sh`、`k8s_infer.sh` 以及对应的 `k8s_*.yaml`。
6. 在任务级和实验级 `README.md` 写明关键设定与输出说明。

## 7. 给 LLM 的结构化约束

- 一个实验的所有入口文件必须放在同一 `exps/<exp_name>/` 目录下。
- 数据集名、模板名、脚本参数之间应可静态解析并相互对应。
- README 需明确“这个目录是什么、跑什么、产出什么”，避免隐式约定。

## 8. 输出示例（参考真实产物）

参考目录：
- `/yinghepool/mm-train/report_generate/zsh_head_ct_thick/20260212_1_qwen3vl_4b_full_multi_channel_128`

示例结构：

```text
/yinghepool/mm-train/report_generate/zsh_head_ct_thick/20260212_1_qwen3vl_4b_full_multi_channel_128/
├── args.json
├── logging.jsonl
├── runs/
│   └── events.out.tfevents.*
├── images/
│   ├── train_loss.png
│   ├── train_learning_rate.png
│   ├── eval_loss.png
│   └── eval_token_acc.png
├── checkpoint-14600/
├── checkpoint-14800/
├── checkpoint-15000/
├── checkpoint-15200/
├── checkpoint-15230/
│   ├── model-00001-of-00002.safetensors
│   ├── model-00002-of-00002.safetensors
│   ├── model.safetensors.index.json
│   ├── trainer_state.json
│   ├── training_args.bin
│   └── video_preprocessor_config.json
└── inference/
    └── head-report-e2e-standard-test-20260122-1000/
        ├── infer_results-last.jsonl
        ├── infer_results-last-evaluation-list.jsonl
        ├── infer_results-last-evaluation-result.json
        ├── infer_results-last-evaluation-metrics-per-aisu.png
        └── infer_results-last-evaluation-metrics-with-reduce.png
```

输出解读：
- 根目录：一次实验的统一输出目录（通常由 `cmd_args` 指定，未指定时默认在脚本目录）。
- `checkpoint-*`：训练中间与最终模型快照，`last` 通常对应最大 step 的 checkpoint。
- `images/`：训练与验证指标曲线图，用于快速判断收敛与过拟合。
- `runs/events.out.tfevents.*`：TensorBoard 事件文件。
- `inference/<dataset_name>/infer_results-last.jsonl`：推理结果明细。
- `inference/<dataset_name>/infer_results-last-evaluation-result.json`：聚合评测指标。
- `inference/<dataset_name>/infer_results-last-evaluation-list.jsonl`：逐条样本评测明细。

## 9. Git Commit 触发训练约定

- 当 Git `commit message` 写为“启动训练”并携带 yaml 脚本路径时，`claw` 会自动触发训练任务。
- 对应执行命令为：`batch_cmd run -i xxx.yaml`。
- 建议 `commit message` 格式：`启动训练：xxx.yaml`。
- 支持 list 方式一次提交多条 yaml；`claw` 会按列表逐条执行 `batch_cmd run -i <yaml>`。
- 建议多任务格式：
  - `启动训练：`
  - `- path/to/a.yaml`
  - `- path/to/b.yaml`
- `xxx.yaml` 使用当前仓库目录下的相对路径（不要写绝对路径）。

示例（单条）：
```text
启动训练：report_generate/zsh_head_ct_thick/exps/20260212_1_qwen3vl_4b_full_multi_channel_128/k8s_train.yaml
```

示例（list）：
```text
启动训练：
- report_generate/zsh_head_ct_thick/exps/20260212_1_qwen3vl_4b_full_multi_channel_128/k8s_train.yaml
- report_generate/zsh_head_ct_thick/exps/20260212_1_qwen3vl_4b_full_multi_channel_128/k8s_infer.yaml
```


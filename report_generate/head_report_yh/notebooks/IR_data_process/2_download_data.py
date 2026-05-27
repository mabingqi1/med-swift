import os
import sys
import inspect
import subprocess
import tempfile
import importlib.util

# ================================================================
# DataFlow2 项目根目录 & 原始 Config 路径
# ================================================================
DATAFLOW2_DIR = "/yinghepool/mabingqi/DataFlow2"
CONFIG_PATH   = os.path.join(DATAFLOW2_DIR, "dataflow2/Data_preprocess_iR/Config.py")

# ================================================================
# 在此处修改 CONFIG 参数（仅填写需要覆盖的字段，未填写的保持原值）
# ================================================================
OVERRIDES = dict(
    task_id         = '030',
    taskNo          = '030-15',
    id_list_file    = "/yinghepool/mabingqi/med-projects/report_generate/head_report_yh/notebooks/IR_data_process/CT颅脑骨折AISU补充报告修改·260525.xlsx",
    
    only_image      = True,
    data_dir        = "/yinghepool/HT_data/iResearch",
    label_map_path  = "/yinghepool/HT_data/data_save/label_map.json",
    is_check        = False,
    save_dir        = "/yinghepool/HT_data/data_save",
    project_dirname = "/yinghepool/HT_data/data_save/CT_胸部_纵膈占位",
    task_dirname    = "纵膈占位",
)


# ================================================================
# 工具函数
# ================================================================

def _load_class(file_path: str):
    """从指定 Python 文件加载唯一的类（与 DataFlow2 内 load_class_from_file 逻辑一致）。"""
    module_name = os.path.splitext(os.path.basename(file_path))[0]
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    classes = [obj for _, obj in inspect.getmembers(module, inspect.isclass)
               if obj.__module__ == module_name]
    if not classes:
        raise ValueError(f"未在 '{file_path}' 中找到类")
    if len(classes) > 1:
        raise ValueError(f"'{file_path}' 中存在多个类，请确保只有一个")
    return classes[0]


def _build_temp_config(base_cfg_path: str, overrides: dict) -> str:
    """
    读取原始 CONFIG 类的所有属性，合并 overrides 后写入临时 .py 文件。
    返回临时文件的绝对路径。
    """
    OrigCls = _load_class(base_cfg_path)

    # 取原始类的类级属性（跳过私有属性与方法）
    attrs = {k: v for k, v in vars(OrigCls).items()
             if not k.startswith("_") and not callable(v)}

    # 覆盖指定字段
    attrs.update(overrides)

    lines = ["class CONFIG:\n"]
    for k, v in attrs.items():
        lines.append(f"    {k} = {repr(v)}\n")

    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=False,
        dir=DATAFLOW2_DIR, prefix="tmp_config_", encoding="utf-8",
    )
    tmp.writelines(lines)
    tmp.flush()
    tmp.close()
    return tmp.name


# ================================================================
# 主入口
# ================================================================

def run(overrides: dict = None):
    """
    读取并合并 CONFIG，在 DataFlow2 目录下调用 run_IR.py 执行下载流程。
    等价于 download_label_data_iResearch.sh，但支持动态配置修改。
    """
    if overrides is None:
        overrides = OVERRIDES

    tmp_cfg = _build_temp_config(CONFIG_PATH, overrides)
    rel_cfg = os.path.relpath(tmp_cfg, DATAFLOW2_DIR)

    print(f"[INFO] 合并后的临时 config : {tmp_cfg}")
    print(f"[INFO] 工作目录            : {DATAFLOW2_DIR}")
    print(f"[INFO] 执行命令            : python scripts/run_IR.py {rel_cfg}")
    print()

    try:
        subprocess.run(
            [sys.executable, "scripts/run_IR.py", rel_cfg],
            cwd=DATAFLOW2_DIR,
            check=True,
        )
    finally:
        if os.path.exists(tmp_cfg):
            os.unlink(tmp_cfg)
            print(f"\n[INFO] 临时 config 已清理: {tmp_cfg}")


if __name__ == "__main__":
    run()
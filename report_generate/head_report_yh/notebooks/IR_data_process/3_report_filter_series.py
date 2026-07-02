''' 
Attention：第2步为使用dataflow2下载数据，ref：/yinghepool/luyan_mllm/DataFlow2
3. 报告数据筛选序列脚本
'''
import pandas as pd
import json
import os
import shutil
import requests
from pathlib import Path

# ===== 配置 =====
XLSX_PATH = [
    "/yinghepool/mabingqi/med-projects/report_generate/head_report_yh/notebooks/IR_data_process/标注任务统计-20260629113259.xlsx",
]
DICOM_BASE = [
    "/yinghepool/HT_data/iResearch/056-1/20260303150346/dicom"
]
API_URL = "http://172.16.2.88:30913/interface_head_ct/run_full"
JSONL_PATH = "/yinghepool/mabingqi/med-projects/report_generate/head_report_yh/notebooks/IR_data_process/3_series_results_batch3_fracture_train.jsonl"
TIMEOUT = 300

# ===== 读取 XLSX =====
rows = []
for xlsx_path in XLSX_PATH:
    df = pd.read_excel(xlsx_path, sheet_name=0)
    for _, row in df.iterrows():
        rows.append(row.to_dict())
print(f"共 {len(rows)} 条数据")

# ===== 加载已处理的 check_id（断点续传）=====
done_ids = set()
if os.path.exists(JSONL_PATH):
    with open(JSONL_PATH, "r", encoding="utf-8") as _f:
        for _line in _f:
            try:
                _rec = json.loads(_line)
                if "study_instance_uid" in _rec:
                    done_ids.add(str(_rec["study_instance_uid"]))
            except Exception:
                pass
print(f"已处理 {len(done_ids)} 条，跳过重复")

# ===== 批量处理 =====
with open(JSONL_PATH, "a", encoding="utf-8") as jsonl_f:
    for i, row in enumerate(rows):
        check_id = row["病例编号"]
        study_uid = row["StudyInstanceUID"]
        if str(study_uid) in done_ids:
            print(f"[{i+1}/{len(rows)}] SKIP {check_id}: 已处理")
            continue
        # report_wys = row["影像所见（修改后）"]
        # report_wyg = row["影像诊断（修改后）"]
        report_wys = row["影像所见"]
        report_wyg = row["影像诊断"]        

        # 构造 series_dcms_dict
        dicom_dir = None
        for base_dir in DICOM_BASE:
            potential_dir = os.path.join(base_dir, check_id)
            if os.path.isdir(potential_dir):
                dicom_dir = potential_dir
                break
        
        if dicom_dir is None:
            print(f"[{i+1}/{len(rows)}] SKIP {check_id}: dicom目录{dicom_dir}不存在")
            jsonl_f.write(json.dumps({"check_id": check_id, "error": "dicom dir not found"}, ensure_ascii=False) + "\n")
            continue

        series_dcms_dict = {}
        for name in sorted(os.listdir(dicom_dir)):
            full_path = os.path.join(dicom_dir, name)
            if os.path.isdir(full_path):
                series_dcms_dict[name] = full_path

        if not series_dcms_dict:
            print(f"[{i+1}/{len(rows)}] SKIP {check_id}: 无series目录")
            jsonl_f.write(json.dumps({"check_id": check_id, "error": "no series"}, ensure_ascii=False) + "\n")
            continue

        # 调用 API
        payload = {
            "study_instance_uid": study_uid,
            "study_report_wys": report_wys,
            "study_report_wyg": report_wyg,
            "series_dcms_dict": series_dcms_dict,
        }
        
        try:
            resp = requests.post(API_URL, json=payload, timeout=TIMEOUT)
        except Exception as e:
            print(f"[{i+1}/{len(rows)}] ERROR {check_id}: {e}")
            jsonl_f.write(json.dumps({"check_id": check_id, "error": str(e)}, ensure_ascii=False) + "\n")
            continue

        # 检查接口响应
        if not resp.ok:
            err_msg = f"HTTP {resp.status_code}: {resp.text[:200]}"
            print(f"[{i+1}/{len(rows)}] ERROR {check_id}: {err_msg}")
            jsonl_f.write(json.dumps({"check_id": check_id, "error": err_msg}, ensure_ascii=False) + "\n")
            continue
        # 检查接口返回的 JSON 是否有效
        try:
            result = resp.json()
        except Exception as e:
            print(f"[{i+1}/{len(rows)}] ERROR {check_id}: invalid JSON - {e}, body: {resp.text[:200]}")
            jsonl_f.write(json.dumps({"check_id": check_id, "error": f"invalid JSON: {e}"}, ensure_ascii=False) + "\n")
            continue

        # 写入 JSONL
        jsonl_f.write(json.dumps(result, ensure_ascii=False) + "\n")
        jsonl_f.flush()

        status = result.get("status") or result.get("error") or result.get("message") or result.get("msg") or "ok"
        print(f"[{i+1}/{len(rows)}] {check_id} -> {status}")

print(f"\n完成！结果保存在: {JSONL_PATH}")
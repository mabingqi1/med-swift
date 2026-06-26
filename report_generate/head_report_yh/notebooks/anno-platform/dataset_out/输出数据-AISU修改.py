# 基于AISU修改数据导出
# 1. 读主json(无中文名)中 source==gt 的实例作为基础list
# 2. 子json(带中文AISU名)中 source==pred + tp_fp==TP -> 加入list
# 3. 子json中 source==gt + tp_fp==TN -> 按aisu从list中删除
# 4. 与 TRAIN-AISU_label_v7-B*.jsonl / VAL-AISU_label_v7-B*.jsonl 按 study_instance_uid 匹配，
#    补充 brain_report、series_zst_path，并将 is_diagnosed 补充到 structure_aisu_v7 各项中

import os
import json
import re
import glob

ROOT_DIR = "/yinghepool/mm-data/anno-platform/datas/CT-Head-report-auto-anno-1w-20260610"
JSONL_DIR = "/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0"
# CPT_SOURCE_FILES = [
#     "TRAIN-CPT-AISU_labelv7-TianTan-79k.jsonl",
# ]

# True: v2 文件保留源 jsonl 全量记录，并替换其中修改过的记录。
# False: v2 文件只保存本次匹配到并修改过的记录。
SAVE_ALL_ITEMS_TO_V2 = True

def iter_source_jsonl_files(jsonl_dir: str) -> list:
    files = []
    for prefix in ("TRAIN", "VAL"):
        pattern = os.path.join(jsonl_dir, f"{prefix}-AISU_label_v7-B*.jsonl")
        for fpath in sorted(glob.glob(pattern)):
            if fpath.endswith("-v2.jsonl"):
                continue
            files.append(fpath)
    # for filename in CPT_SOURCE_FILES:
    #     fpath = os.path.join(jsonl_dir, filename)
    #     if os.path.exists(fpath) and not fpath.endswith("-v2.jsonl"):
    #         files.append(fpath)
    return files


def load_jsonl_lookup(jsonl_dir: str) -> dict:
    """加载所有 TRAIN/VAL-AISU_label_v7-B*.jsonl，构建 study_instance_uid -> record 的查找表"""
    lookup = {}
    source_files = iter_source_jsonl_files(jsonl_dir)
    for fpath in source_files:
        with open(fpath, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                uid = record.get("study_instance_uid")
                if uid:
                    lookup[uid] = record
    print(f"[JSONL] 共加载 {len(lookup)} 条记录（来自 {len(source_files)} 个文件）")
    return lookup


def build_v2_jsonl_path(jsonl_path: str) -> str:
    if jsonl_path.endswith(".jsonl"):
        return jsonl_path[:-6] + "-v2.jsonl"
    return jsonl_path + "v2"


def save_v2_jsonl_files(jsonl_dir: str, updated_results: list, save_all_items: bool = True) -> None:
    updated_by_uid = {
        item["study_instance_uid"]: item
        for item in updated_results
    }

    for src_path in iter_source_jsonl_files(jsonl_dir):
        dst_path = build_v2_jsonl_path(src_path)
        total = 0
        replaced = 0
        output_lines = []
        with open(src_path, encoding="utf-8") as src:
            for line in src:
                line = line.strip()
                if not line:
                    continue
                total += 1
                record = json.loads(line)
                uid = record.get("study_instance_uid")
                if uid in updated_by_uid:
                    record = updated_by_uid[uid]
                    replaced += 1
                    output_lines.append(json.dumps(record, ensure_ascii=False) + "\n")
                elif save_all_items:
                    output_lines.append(json.dumps(record, ensure_ascii=False) + "\n")

        if replaced == 0:
            print(f"[SKIP] {os.path.basename(src_path)} 无替换，跳过生成 v2")
            continue

        with open(dst_path, "w", encoding="utf-8") as dst:
            dst.writelines(output_lines)
        save_mode = "全量" if save_all_items else "仅修改项"
        print(
            f"[SAVE] {os.path.basename(dst_path)} 已保存({save_mode})，"
            f"替换 {replaced}/{total} 条，写入 {len(output_lines)} 条"
        )


def has_chinese(s: str) -> bool:
    return bool(re.search(r"[一-鿿]", s))


def extract_fields(inst: dict) -> dict:
    aiu = inst.get('aiu', '')
    aisu = inst.get('aisu', '')
    return {
        "AIU_AISU": f"{aiu}_{aisu}",
        "disease": inst.get("report_diagnosis", ""),
        "location": inst.get("report_anatomy", ""),
        "description": inst.get("report_description", ""),
    }


def main():
    jsonl_lookup = load_jsonl_lookup(JSONL_DIR)
    all_results = []

    for study_uid in sorted(os.listdir(ROOT_DIR)):
        study_dir = os.path.join(ROOT_DIR, study_uid)
        if not os.path.isdir(study_dir):
            continue

        for series_uid in sorted(os.listdir(study_dir)):
            series_dir = os.path.join(study_dir, series_uid)
            if not os.path.isdir(series_dir):
                continue

            files = os.listdir(series_dir)

            # 主json：annotation开头、.json结尾、无中文字符
            main_files = [
                f for f in files
                if f.startswith("annotation") and f.endswith(".json") and not has_chinese(f)
            ]
            # 子json：annotation开头、.json结尾、含中文字符
            sub_files = sorted([
                f for f in files
                if f.startswith("annotation") and f.endswith(".json") and has_chinese(f)
            ])

            # if not main_files:
            #     print(f"[SKIP] 无主json: {series_dir}")
            #     continue

            main_path = os.path.join(series_dir, main_files[0])
            print(f"\n{'='*60}")
            print(f"[series] {study_uid}/{series_uid}")
            # print(f"  主json: {main_files[0]}")

            # Step 1: 读主json，取 source==gt 作为基础list
            with open(main_path, encoding="utf-8") as f:
                main_data = json.load(f)

            instances_list = []
            for inst in main_data.get("instances", []):
                if inst.get("source") == "gt":
                    instances_list.append(extract_fields(inst))

            # print(f"  [Step1] 主json gt实例 ({len(instances_list)} 条):")
            # for d in instances_list:
            #     print(f"    {d}")

            # Step 2: 子json 中 source==pred & tp_fp==TP -> 加入list
            added = []
            for sub_file in sub_files:
                sub_path = os.path.join(series_dir, sub_file)
                with open(sub_path, encoding="utf-8") as f:
                    sub_data = json.load(f)
                for inst in sub_data.get("instances", []):
                    if inst.get("source") == "pred" and inst.get("tp_fp") == "TP":
                        d = extract_fields(inst)
                        instances_list.append(d)
                        added.append((sub_file, d))

            if added:
                print(f"  [Step2] 新增 pred-TP ({len(added)} 条):")
                for sub_file, d in added:
                    print(f"    [{sub_file}] {d}")
            else:
                print(f"  [Step2] 无 pred-TP 新增")

            # Step 3: 子json 中 source==gt & tp_fp==TN -> 按aisu删除
            tn_aisu_set = set()
            for sub_file in sub_files:
                sub_path = os.path.join(series_dir, sub_file)
                with open(sub_path, encoding="utf-8") as f:
                    sub_data = json.load(f)
                for inst in sub_data.get("instances", []):
                    if inst.get("source") == "gt" and inst.get("tp_fp") == "TN":
                        tn_aisu_set.add(inst.get("aisu", ""))

            if tn_aisu_set:
                before = len(instances_list)
                instances_list = [
                    d for d in instances_list
                    if d["AIU_AISU"].split("_")[-1] not in tn_aisu_set
                ]
                print(f"  [Step3] 删除 gt-TN aisu={tn_aisu_set}，{before} -> {len(instances_list)} 条")
            else:
                print(f"  [Step3] 无 gt-TN 删除")

            print(f"  [最终] list ({len(instances_list)} 条):")
            for d in instances_list:
                print(f"    {d}")

            all_results.append({
                "study_instance_uid": study_uid,
                "series_instance_uid": series_uid,
                "structure_aisu_v7": instances_list,
            })

    # Step 4: 与 JSONL 匹配，补充 brain_report、series_zst_path 和 is_diagnosed
    matched = 0
    for item in all_results:
        uid = item["study_instance_uid"]
        record = jsonl_lookup.get(uid)
        if record is None:
            print(f"[WARN] study_instance_uid 未匹配到 JSONL: {uid}")
            continue
        matched += 1
        item["brain_report"] = record.get("brain_report", "")
        item["series_zst_path"] = record.get("series_zst_path", "")

        # 按 AIU_AISU 构建 is_diagnosed 查找表
        ref_map = {
            d["AIU_AISU"]: d.get("is_diagnosed")
            for d in record.get("structure_aisu_v7", [])
            if "AIU_AISU" in d
        }
        for d in item["structure_aisu_v7"]:
            aiu_aisu = d.get("AIU_AISU", "")
            if aiu_aisu in ref_map:
                d["is_diagnosed"] = ref_map[aiu_aisu]
            else:
                d["is_diagnosed"] = None

    print(f"\n[Step4] JSONL 匹配完成：{matched}/{len(all_results)} 条匹配成功")

    save_v2_jsonl_files(JSONL_DIR, all_results, save_all_items=SAVE_ALL_ITEMS_TO_V2)

    print(f"\n\n{'='*60}")
    print(f"共处理 {len(all_results)} 个 series")
    return all_results


if __name__ == "__main__":
    main()

import json
import os
from collections import defaultdict
from typing import Dict, Iterable, Optional, Tuple


ROOT_DIR = "/yinghepool/mm-data/anno-platform/datas/CT-Head-report-B17-tt1w-20260708"
ANNOTATION_FILENAME = "annotation-B17-tt1w-20260708.json"
JSONL_DIR = "/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/TRAIN-CPT-AISU_labelv7-TianTan-79k.jsonl"
OUTPUT_JSONL_PATH = "/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/TRAIN-AISU_label-B5-TianTan-10k.jsonl"


StudySeriesKey = Tuple[str, str]


# def build_v2_jsonl_path(jsonl_path: str) -> str:
#     if jsonl_path.endswith(".jsonl"):
#         return jsonl_path[:-6] + "-v2.jsonl"
#     return jsonl_path + "-v2"


def iter_annotation_files(root_dir: str) -> Iterable[Tuple[str, str, str]]:
    """Yield (study_uid, series_uid, annotation_path) from ROOT_DIR/*/*/annotation.json."""
    for study_uid in sorted(os.listdir(root_dir)):
        study_dir = os.path.join(root_dir, study_uid)
        if not os.path.isdir(study_dir):
            continue

        for series_uid in sorted(os.listdir(study_dir)):
            series_dir = os.path.join(study_dir, series_uid)
            if not os.path.isdir(series_dir):
                continue

            annotation_path = os.path.join(series_dir, ANNOTATION_FILENAME)
            if os.path.exists(annotation_path):
                yield study_uid, series_uid, annotation_path


def format_brain_report(findings: str, conclusion: str) -> str:
    findings = (findings or "").strip()
    conclusion = (conclusion or "").strip()
    return f"Findings: {findings}\nImpression: {conclusion}"


def load_modified_reports(root_dir: str) -> Tuple[Dict[StudySeriesKey, str], Dict[str, list]]:
    reports_by_series: Dict[StudySeriesKey, str] = {}
    reports_by_study = defaultdict(list)
    total = 0
    skipped = 0
    skipped_examples = []
    duplicate_series = 0

    for study_uid, series_uid, annotation_path in iter_annotation_files(root_dir):
        total += 1
        with open(annotation_path, encoding="utf-8") as f:
            data = json.load(f)

        report_modified = data.get("report_modified") or {}
        findings = report_modified.get("findings")
        conclusion = report_modified.get("conclusion")
        if findings is None and conclusion is None:
            skipped += 1
            if len(skipped_examples) < 5:
                skipped_examples.append(annotation_path)
            continue

        brain_report = format_brain_report(findings, conclusion)
        key = (study_uid, series_uid)
        if key in reports_by_series and reports_by_series[key] != brain_report:
            duplicate_series += 1
            print(f"[WARN] 重复 study+series 且内容不同，将以后者覆盖: {study_uid}/{series_uid}")
        reports_by_series[key] = brain_report
        reports_by_study[study_uid].append((series_uid, brain_report))

    print(
        f"[ANNOTATION] 扫描 {total} 个 annotation，"
        f"有效 {len(reports_by_series)} 个，跳过 {skipped} 个，重复冲突 {duplicate_series} 个"
    )
    if skipped_examples:
        print("[ANNOTATION] 空 report_modified 示例:")
        for path in skipped_examples:
            print(f"  - {path}")
    return reports_by_series, reports_by_study


def choose_report_for_record(
    record: dict,
    reports_by_series: Dict[StudySeriesKey, str],
    reports_by_study: Dict[str, list],
) -> Optional[str]:
    study_uid = str(record.get("study_instance_uid") or "").strip()
    series_uid = str(record.get("series_instance_uid") or "").strip()
    if not study_uid:
        return None

    exact = reports_by_series.get((study_uid, series_uid))
    if exact is not None:
        return exact

    study_reports = reports_by_study.get(study_uid) or []
    if len(study_reports) == 1:
        return study_reports[0][1]

    return None


def replace_jsonl_brain_report(jsonl_path: str, reports_by_series: Dict[StudySeriesKey, str],
                               reports_by_study: Dict[str, list]) -> None:
    dst_path = OUTPUT_JSONL_PATH

    total = 0
    replaced = 0
    missing = 0
    ambiguous_study = 0
    output_lines = []

    with open(jsonl_path, encoding="utf-8") as src:
        for line in src:
            line = line.strip()
            if not line:
                continue

            total += 1
            record = json.loads(line)
            brain_report = choose_report_for_record(record, reports_by_series, reports_by_study)
            if brain_report is None:
                missing += 1
                study_uid = str(record.get("study_instance_uid") or "").strip()
                series_uid = str(record.get("series_instance_uid") or "").strip()
                if study_uid and (study_uid in reports_by_study) and ((study_uid, series_uid) not in reports_by_series):
                    ambiguous_study += 1
                continue
            else:
                record["brain_report"] = brain_report
                replaced += 1

            record.pop("structure_aisu_v7", None)
            output_lines.append(json.dumps(record, ensure_ascii=False) + "\n")

    with open(dst_path, "w", encoding="utf-8") as dst:
        dst.writelines(output_lines)

    print(
        f"[SAVE] {dst_path}\n"
        f"       total={total}, replaced={replaced}, missing={missing}, "
        f"ambiguous_study={ambiguous_study}, written={len(output_lines)}"
    )


def main() -> None:
    reports_by_series, reports_by_study = load_modified_reports(ROOT_DIR)
    replace_jsonl_brain_report(JSONL_DIR, reports_by_series, reports_by_study)


if __name__ == "__main__":
    main()

import argparse
import copy
import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import tqdm


logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


AISU_LABEL_PATH = "/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/label_v7.txt"
DEFAULT_PRED_PATH = (
    "/yinghepool/mabingqi/med_pipeline/med-swift/med_pipeline/pipelines/air_piepline/pipline-finalv3-tt-748.jsonl"
    # "/yinghepool/zhangshuheng/codes/mycodes/20260713-测试颅脑715ppl/CT颅脑AIR测试集·天坛医院030-14-0608-series_nii-with_pred.jsonl"
)
DEFAULT_GT_PATH = (
    "/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/test_dataset/TEST-AISU-label_v7-GoldTianTan-710-v2.jsonl"
    # "/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/test_dataset/TEST-AISU-label_v7-GoldYiMai-541-v2.jsonl"
)


def load_aisu_labels(label_path: str) -> List[str]:
    with open(label_path, "r", encoding="utf-8") as f:
        return [
            re.sub(r"\s+", "", line.strip())
            for line in f
            if line.strip() and "无效" not in line
        ]


AIU_AISU_LABELS = load_aisu_labels(AISU_LABEL_PATH)
AISU_TO_AIU_AISU: Dict[str, str] = {}
for aiu_aisu in AIU_AISU_LABELS:
    AISU_TO_AIU_AISU.setdefault(aiu_aisu.split("_")[-1], aiu_aisu)


@dataclass
class PipelineEvaluateConfig:
    abnorm_list: List[str] = field(default_factory=lambda: copy.deepcopy(AIU_AISU_LABELS))
    pred_path: str = DEFAULT_PRED_PATH
    gt_path: str = DEFAULT_GT_PATH
    gt_col: str = "structure_aisu_v7"
    pred_col: str = "pipeline_output.structured_part_report"
    case_name: str = "study_instance_uid"
    report_col: str = "brain_report"
    save_badcase: bool = True
    output_prefix: Optional[str] = None


class PipelinePerformanceComputor:
    def __init__(self, config: PipelineEvaluateConfig):
        self.config = config
        self.target_set = set(config.abnorm_list)

    @staticmethod
    def _normalize_label(value: Any) -> str:
        label = re.sub(r"\s+", "", str(value or "").strip())
        return re.sub(r"[（(]非明确[）)]$", "", label)

    @staticmethod
    def _get_nested(data: Dict[str, Any], path: str, default: Any = None) -> Any:
        cur: Any = data
        for key in path.split("."):
            if not isinstance(cur, dict) or key not in cur:
                return default
            cur = cur[key]
        return cur

    @staticmethod
    def _case_id(row: Dict[str, Any]) -> str:
        return str(
            row.get("study_instance_uid")
            or row.get("StudyInstanceUID")
            or row.get("case")
            or "unknown"
        )

    @staticmethod
    def _read_jsonl(path: str) -> List[Dict[str, Any]]:
        datas = []
        with open(path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    datas.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"JSON decode failed at {path}:{line_no}: {exc}") from exc
        return datas

    def _extract_label_from_item(self, item: Dict[str, Any]) -> str:
        aiu_aisu = self._normalize_label(item.get("AIU_AISU", ""))
        if aiu_aisu:
            return aiu_aisu

        aiu = self._normalize_label(item.get("AIU", item.get("aiu", "")))
        aisu = self._normalize_label(item.get("AISU", item.get("aisu", "")))
        if aiu and aisu:
            return f"{aiu}_{aisu}"
        if aisu:
            return AISU_TO_AIU_AISU.get(aisu, aisu)
        return ""

    def _parse_structured_labels(self, structured_items: Any) -> List[str]:
        if not isinstance(structured_items, list):
            return []

        extracted = []
        for item in structured_items:
            if not isinstance(item, dict):
                continue
            label = self._extract_label_from_item(item)
            if label in self.target_set:
                extracted.append(label)
        return list(dict.fromkeys(extracted))

    def _load_gt_map(self) -> Tuple[Dict[str, Dict[str, Any]], int, int]:
        gt_datas = self._read_jsonl(self.config.gt_path)
        gt_map: Dict[str, Dict[str, Any]] = {}
        skipped_empty = 0
        duplicated = 0

        for row in gt_datas:
            gt_items = row.get(self.config.gt_col, [])
            gt_labels = self._parse_structured_labels(gt_items)
            if not gt_labels:
                skipped_empty += 1
                continue

            case_id = self._case_id(row)
            if case_id in gt_map:
                duplicated += 1
                logger.warning(f"重复 GT case_id，后出现的记录会覆盖前一条: {case_id}")
            row = dict(row)
            row["_gt_labels"] = gt_labels
            gt_map[case_id] = row

        return gt_map, skipped_empty, duplicated

    def _merge_datas(self) -> List[Dict[str, Any]]:
        pred_datas = self._read_jsonl(self.config.pred_path)
        gt_map, skipped_empty_gt, duplicated_gt = self._load_gt_map()

        merged = []
        missing_gt = 0
        for pred_row in pred_datas:
            case_id = self._case_id(pred_row)
            gt_row = gt_map.get(case_id)
            if gt_row is None:
                missing_gt += 1
                continue

            merged.append(
                {
                    "case": case_id,
                    "gt": gt_row,
                    "pred": pred_row,
                    "gt_labels": gt_row["_gt_labels"],
                    "pred_labels": self._parse_structured_labels(
                        self._get_nested(pred_row, self.config.pred_col, [])
                    ),
                }
            )

        logger.info(f"预测数据: {len(pred_datas)} 条")
        logger.info(f"有效 GT: {len(gt_map)} 条，空 GT 跳过: {skipped_empty_gt} 条，重复 GT: {duplicated_gt} 条")
        logger.info(f"匹配参与评估: {len(merged)} 条，预测中未匹配到有效 GT: {missing_gt} 条")
        return merged

    def extract_batch(self, datas: List[Dict[str, Any]]) -> Tuple[pd.DataFrame, pd.DataFrame]:
        infos_gt = []
        infos_pred = []

        for row in tqdm.tqdm(datas, total=len(datas), desc="extract labels"):
            gt_labels = set(row["gt_labels"])
            pred_labels = set(row["pred_labels"])
            res_gt = {"case": row["case"]}
            res_pred = {"case": row["case"]}

            for name in self.config.abnorm_list:
                res_gt[name] = 1 if name in gt_labels else 0
                res_pred[name] = 1 if name in pred_labels else 0

            infos_gt.append(res_gt)
            infos_pred.append(res_pred)

        return pd.DataFrame(infos_gt), pd.DataFrame(infos_pred)

    def compute_performance(self, df_gt: pd.DataFrame, df_pred: pd.DataFrame) -> pd.DataFrame:
        df_gt = df_gt.set_index("case") if "case" in df_gt.columns else df_gt
        df_pred = df_pred.set_index("case") if "case" in df_pred.columns else df_pred

        df_gt.index = df_gt.index.astype(str)
        df_pred.index = df_pred.index.astype(str)
        common = df_gt.index.intersection(df_pred.index)

        infos = []
        for name in self.config.abnorm_list:
            curr_gt = df_gt.loc[common, name].values
            curr_pred = df_pred.loc[common, name].values

            tp = ((curr_gt == 1) & (curr_pred == 1)).sum()
            tn = ((curr_gt == 0) & (curr_pred == 0)).sum()
            fp = ((curr_gt == 0) & (curr_pred == 1)).sum()
            fn = ((curr_gt == 1) & (curr_pred == 0)).sum()

            recall = round(tp / (tp + fn + 1e-9), 4)
            precision = round(tp / (tp + fp + 1e-9), 4)
            f1 = round(2 * precision * recall / (precision + recall + 1e-9), 4)

            infos.append(
                {
                    "name": name,
                    "gt": int(tp + fn),
                    "tp": int(tp),
                    "tn": int(tn),
                    "fp": int(fp),
                    "fn": int(fn),
                    "recall": recall,
                    "precision": precision,
                    "f1": f1,
                }
            )

        df_res = pd.DataFrame(infos)
        sum_tp = df_res["tp"].sum()
        sum_fn = df_res["fn"].sum()
        sum_fp = df_res["fp"].sum()

        infos.append(
            {
                "name": "Micro_Avg",
                "gt": "-",
                "tp": "-",
                "tn": "-",
                "fp": "-",
                "fn": "-",
                "recall": round(sum_tp / (sum_tp + sum_fn + 1e-9), 4),
                "precision": round(sum_tp / (sum_tp + sum_fp + 1e-9), 4),
                "f1": round(2 * sum_tp / (2 * sum_tp + sum_fp + sum_fn + 1e-9), 4),
            }
        )
        infos.append(
            {
                "name": "Macro_Avg",
                "gt": "-",
                "tp": "-",
                "tn": "-",
                "fp": "-",
                "fn": "-",
                "recall": round(df_res["recall"].mean(), 4),
                "precision": round(df_res["precision"].mean(), 4),
                "f1": round(df_res["f1"].mean(), 4),
            }
        )

        return pd.DataFrame(infos)

    def save_bad_cases(
        self,
        df_gt: pd.DataFrame,
        df_pred: pd.DataFrame,
        raw_datas: List[Dict[str, Any]],
        save_path: str,
    ) -> None:
        id_to_data_map = {str(d["case"]): d for d in raw_datas}

        df_gt = df_gt.set_index("case") if "case" in df_gt.columns else df_gt
        df_pred = df_pred.set_index("case") if "case" in df_pred.columns else df_pred
        df_gt.index = df_gt.index.astype(str)
        df_pred.index = df_pred.index.astype(str)
        common = df_gt.index.intersection(df_pred.index)

        bad_case_list = []
        for name in self.config.abnorm_list:
            fp_indices = common[(df_gt.loc[common, name] == 0) & (df_pred.loc[common, name] == 1)]
            fn_indices = common[(df_gt.loc[common, name] == 1) & (df_pred.loc[common, name] == 0)]

            for case_id in fp_indices:
                raw = id_to_data_map.get(str(case_id), {})
                bad_case_list.append(self._bad_case_record(raw, name, "FP_误报"))

            for case_id in fn_indices:
                raw = id_to_data_map.get(str(case_id), {})
                bad_case_list.append(self._bad_case_record(raw, name, "FN_漏报"))

        if bad_case_list:
            pd.DataFrame(bad_case_list).sort_values(
                by=["disease", "error_type", "case_id"]
            ).to_csv(save_path, index=False, encoding="utf-8-sig")
            logger.info(f"Bad cases saved: {save_path}")
        else:
            logger.info("无 bad case")

    def _bad_case_record(self, raw: Dict[str, Any], disease: str, error_type: str) -> Dict[str, Any]:
        gt_row = raw.get("gt", {})
        pred_row = raw.get("pred", {})
        pipeline_output = pred_row.get("pipeline_output", {})
        return {
            "case_id": raw.get("case", ""),
            "disease": disease,
            "error_type": error_type,
            "gt_labels": json.dumps(raw.get("gt_labels", []), ensure_ascii=False),
            "pred_labels": json.dumps(raw.get("pred_labels", []), ensure_ascii=False),
            "gt_full": json.dumps(gt_row.get(self.config.gt_col, []), ensure_ascii=False),
            "pred_full": json.dumps(
                self._get_nested(pred_row, self.config.pred_col, []),
                ensure_ascii=False,
            ),
            "gt_report": gt_row.get(self.config.report_col, ""),
            "pred_part_report_wyg": pipeline_output.get("part_report_wyg", ""),
            "pred_part_report_wys": pipeline_output.get("part_report_wys", ""),
        }

    def run_eval(self) -> pd.DataFrame:
        merged = self._merge_datas()
        if not merged:
            raise ValueError("没有可评估样本：预测文件与 GT 文件未匹配到有效 case，或 GT 全为空。")

        df_gt, df_pred = self.extract_batch(merged)
        df_perf = self.compute_performance(df_gt, df_pred)

        if self.config.output_prefix:
            output_prefix = self.config.output_prefix
        else:
            output_prefix = os.path.splitext(self.config.pred_path)[0]

        perf_path = output_prefix + "_pipeline_perf.csv"
        df_perf.to_csv(perf_path, index=False, encoding="utf-8-sig")
        logger.info(f"Performance saved: {perf_path}")

        if self.config.save_badcase:
            self.save_bad_cases(df_gt, df_pred, merged, output_prefix + "_pipeline_badcases.csv")

        return df_perf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate pipeline structured_part_report by AISU v7 labels.")
    parser.add_argument("--pred-path", default=DEFAULT_PRED_PATH)
    parser.add_argument("--gt-path", default=DEFAULT_GT_PATH)
    parser.add_argument("--pred-col", default="pipeline_output.structured_part_report")
    parser.add_argument("--gt-col", default="structure_aisu_v7")
    parser.add_argument("--output-prefix", default=None)
    parser.add_argument("--no-badcase", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = PipelineEvaluateConfig(
        pred_path=args.pred_path,
        gt_path=args.gt_path,
        pred_col=args.pred_col,
        gt_col=args.gt_col,
        output_prefix=args.output_prefix,
        save_badcase=not args.no_badcase,
    )
    computor = PipelinePerformanceComputor(config)
    result = computor.run_eval()
    print(result.to_string(index=False))

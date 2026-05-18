import os
import re
import json
import ast
from dataclasses import dataclass, field
from typing import List, Dict, Any, Union
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import tqdm
from loguru import logger
from tabulate import tabulate
from json_repair import repair_json  
import copy

aisu_label_path = "/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/label_v7.txt"
with open(aisu_label_path, "r", encoding="utf-8") as f:
    lines = [line.strip() for line in f.readlines() if line.strip() and "无效" not in line]

AISU_KEYWORDS = [line.split("_")[-1].strip() for line in lines]
AIU_KEYWORDS  = [line.split("_")[0].strip() for line in lines]

AISU_TO_AIU = {aisu: aiu for aiu, aisu in zip(AIU_KEYWORDS, AISU_KEYWORDS)}
AIU_TO_AISU = {}
for aisu, aiu in AISU_TO_AIU.items():
    AIU_TO_AISU.setdefault(aiu, []).append(aisu)

@dataclass
class ReportPerformanceComputorConfig:
    abnorm_list: List[str] = field(default_factory=lambda: copy.deepcopy(lines))
    # 字段名配置
    thinking: bool = False          # 是否包含 thinking 过程
    gt_col: str = "sturcture_aisu"         # GT 来源变更为 aisu
    pred_col: str = "pred_llm"          # Pred 来源
    report_col: str = "brain_report"    # 原始报告字段 (看你数据里是 report 还是 brain_report)
    case_name: str = "study_instance_uid" # 唯一ID (看你数据里是 series_uid 还是 study_uid)

    save_badcase: bool = False
    max_workers: int = 96

class ReportPerformanceComputor:
    def __init__(self, config: ReportPerformanceComputorConfig):
        self.config = config
        self.target_set = set(self.config.abnorm_list)

    def _parse_aisu_label(self, gt_list: list) -> list:
        extracted = []
        for struc in gt_list:
            aiu_aisu = struc.get("AIU_AISU", "").strip() if "AIU_AISU" in struc else (struc.get("AIU", "").strip() + "_" + struc.get("AISU", "").strip())
            if aiu_aisu in self.target_set:
                extracted.append(aiu_aisu)
        return list(dict.fromkeys(extracted))

    def _normalize_aiu_aisu(self, value: Any) -> str:
        return re.sub(r"\s+", "", str(value or "").strip())

    def _parse_llm_answer(self, text: str) -> list:
        extracted = []
        if not isinstance(text, str) or not text.strip():
            return extracted

        if self.config.thinking:
            text = re.sub(r"#{@.*?#{@}", "", text, flags=re.DOTALL).strip()

        candidates = [
            text.strip(),
            text.replace("\r", "").replace("\n", "").strip(),
        ]

        parsed = None
        for candidate in candidates:
            if not candidate:
                continue

            try:
                parsed = ast.literal_eval(candidate)
                break
            except Exception:
                pass

            try:
                parsed = json.loads(repair_json(candidate))
                break
            except Exception:
                pass

        if parsed is None:
            return extracted

        if isinstance(parsed, dict):
            parsed = [parsed]

        if not isinstance(parsed, list):
            return extracted

        for item in parsed:
            if not isinstance(item, dict):
                continue

            aiu_aisu = item.get("AIU_AISU", "")
            if not aiu_aisu:
                aiu = str(item.get("AIU", "")).strip()
                aisu = str(item.get("AISU", "")).strip()
                if aiu and aisu:
                    aiu_aisu = f"{aiu}_{aisu}"

            aiu_aisu = self._normalize_aiu_aisu(aiu_aisu)
            if aiu_aisu in self.target_set:
                extracted.append(aiu_aisu)

        return list(dict.fromkeys(extracted))

    def process_row(self, row: dict):
        """处理单行数据，返回 {GT_col: 0/1, Pred_col: 0/1}"""
        case_id = row.get(self.config.case_name, "unknown")
        
        # 1. 提取 GT
        gt_list = row.get(self.config.gt_col, [])
        gt_labels = self._parse_aisu_label(gt_list)
        # 2. 提取 Pred
        pred_text = row.get(self.config.pred_col, "")
        pred_labels = self._parse_llm_answer(pred_text)

        # 3. 构造结果字典
        res_gt = {"case": case_id}
        res_pred = {"case": case_id}
        
        for name in self.config.abnorm_list:
            res_gt[name] = 1 if name in gt_labels else 0
            res_pred[name] = 1 if name in pred_labels else 0
            
        return res_gt, res_pred

    def extract_batch(self, datas: list):
        logger.info(f"正在并行提取 {len(datas)} 条数据...")
        infos_gt = []
        infos_pred = []
        
        with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
            results = list(tqdm.tqdm(executor.map(self.process_row, datas), total=len(datas)))
            
        for g, p in results:
            infos_gt.append(g)
            infos_pred.append(p)
            
        return pd.DataFrame(infos_gt), pd.DataFrame(infos_pred)

    # def save_bad_cases(self, df_gt: pd.DataFrame, df_pred: pd.DataFrame, raw_datas: List[dict], save_path: str):
        # logger.info("正在分析 Bad Cases...")
        # id_to_data_map = {str(d.get(self.config.case_name)): d for d in raw_datas}
        
        # # 确保索引类型一致
        # df_gt["case"] = df_gt["case"].astype(str)
        # df_pred["case"] = df_pred["case"].astype(str)
        
        # df_gt = df_gt.set_index("case")
        # df_pred = df_pred.set_index("case")
        
        # common = df_gt.index.intersection(df_pred.index)
        # bad_case_list = []
        
        # for name in self.config.abnorm_list:
        #     # 误报 (FP)
        #     fp_indices = common[(df_gt.loc[common, name] == 0) & (df_pred.loc[common, name] == 1)]
        #     for case_id in fp_indices:
        #         raw = id_to_data_map.get(case_id, {})
        #         bad_case_list.append({
        #             "case_id": case_id,
        #             "disease": name,
        #             "error_type": "FP_误报",
        #             "gt_imp": raw.get(self.config.gt_col, ""), # 显示原始 GT 文本
        #             "pred_full": raw.get(self.config.pred_col, ""), # 显示完整模型输出(含thinking)
        #             "report": raw.get(self.config.report_col, "")
        #         })
                
        #     # 漏报 (FN)
        #     fn_indices = common[(df_gt.loc[common, name] == 1) & (df_pred.loc[common, name] == 0)]
        #     for case_id in fn_indices:
        #         raw = id_to_data_map.get(case_id, {})
        #         bad_case_list.append({
        #             "case_id": case_id,
        #             "disease": name,
        #             "error_type": "FN_漏报",
        #             "gt_imp": raw.get(self.config.gt_col, ""),
        #             "pred_full": raw.get(self.config.pred_col, ""),
        #             "report": raw.get(self.config.report_col, "")
        #         })

        # if self.config.bad_case_list:
        #     df_bad = pd.DataFrame(bad_case_list)
        #     # 排序优化阅读
        #     df_bad = df_bad.sort_values(by=["disease", "error_type"])
        #     df_bad.to_csv(save_path, index=False, encoding='utf-8-sig')
        #     logger.info(f"Bad Cases 已保存: {save_path}")
        # else:
        #     logger.info("无 BadCase")

    def compute_performance(self, df_gt: pd.DataFrame, df_pred: pd.DataFrame):
        # 核心计算逻辑保持不变
        df_gt = df_gt.set_index("case") if "case" in df_gt.columns else df_gt
        df_pred = df_pred.set_index("case") if "case" in df_pred.columns else df_pred
        
        # 确保索引对齐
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
            
            infos.append({"name": name, "gt": int(tp + fn), "tp": int(tp), "fp": int(fp), "fn": int(fn), "recall": recall, "precision": precision, "f1": f1})
            
        # 计算微平均和宏平均
        df_res = pd.DataFrame(infos)
        
        # Macro
        macro_res = {
            "name": "Macro_Avg", 
            "gt": "-",
            "tp": "-",
            "fp": "-",
            "fn": "-",
            "recall": round(df_res["recall"].mean(), 4),
            "precision": round(df_res["precision"].mean(), 4),
            "f1": round(df_res["f1"].mean(), 4)
        }
        
        # Micro
        sum_tp, sum_fn, sum_fp = df_res["tp"].sum(), df_res["fn"].sum(), df_res["fp"].sum()
        micro_res = {
            "name": "Micro_Avg",
            "gt": "-",
            "tp": "-",
            "fp": "-",
            "fn": "-",
            "recall": round(sum_tp / (sum_tp + sum_fn + 1e-9), 4),
            "precision": round(sum_tp / (sum_tp + sum_fp + 1e-9), 4),
            "f1": round(2 * sum_tp / (2 * sum_tp + sum_fp + sum_fn + 1e-9), 4)
        }
        
        infos.append(micro_res)
        infos.append(macro_res)

        return pd.DataFrame(infos)

    def run_eval(self, jsonl_path: str):
        logger.info(f"Processing: {jsonl_path}")
        with open(jsonl_path, 'r') as f:
            datas = []
            for line in f:
                if line.strip():
                    datas.append(json.loads(line))
        
        # 1. 提取标签
        df_gt, df_pred = self.extract_batch(datas)
        
        # 2. 计算指标
        df_perf = self.compute_performance(df_gt, df_pred)
        
        # 3. 保存结果
        if self.config.save_badcase:
            base = os.path.splitext(jsonl_path)[0]
            df_perf.to_csv(base + "_perf.csv", index=False, encoding="utf-8-sig")
            self.save_bad_cases(df_gt, df_pred, datas, base + "_badcases.csv")
        
        return df_perf

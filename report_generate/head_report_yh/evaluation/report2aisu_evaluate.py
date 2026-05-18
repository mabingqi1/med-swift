import os
import re
import json
from dataclasses import dataclass, field
from typing import List, Dict, Any, Tuple
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import tqdm
from loguru import logger
import copy

# 过滤 Qwen3 思考块（空块  ground_truth 或有内容的块）
_THINK_RE = re.compile(r".*?ground_truth\n*", re.DOTALL)

# 读取全量 AIU_AISU 列表（形如 “脑组织病变_腔隙性脑梗死（<1.5cm）”）
aisu_label_path = "/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/label_v4.txt"
with open(aisu_label_path, "r", encoding="utf-8") as f:
    lines = [line.strip() for line in f.readlines() if line.strip() and "无效" not in line]

AISU_KEYWORDS = [line.split("_")[-1].strip() for line in lines]
print(len(AISU_KEYWORDS), "个 AIU_AISU 标签已加载。")

@dataclass
class ReportPerformanceComputorConfig:
    abnorm_list: List[str] = field(default_factory=lambda: copy.deepcopy(AISU_KEYWORDS))
    gt_aisu_col: str = "structured_disease_AIU_AISU"   # aisu
    pred_aisu_col: str = "structured_disease_AIU_AISU" 
    raw_report_col: str = "brain_report" # report
    pred_report_col: str = "pred_llm"
    
    case_name: str = "study_instance_uid"
    max_workers: int = 96

class ReportPerformanceComputor:
    def __init__(self, config: ReportPerformanceComputorConfig):
        self.config = config
        self.target_set = set(self.config.abnorm_list)

    def _parse_aiu_aisu_list(self, items: Any) -> List[str]:
        """
        从 structured_disease_AIU_AISU 列表中提取 AISU 字段。
        items: List[dict]，每项包含 "AISU"
        """
        if not isinstance(items, list):
            return []
        extracted = []
        for it in items:
            if isinstance(it, dict):
                val = it.get("AISU", "") if "AISU" in it else it.get("aisu", "")
                clean = val.strip()
                if clean in self.target_set:
                    extracted.append(clean)
        return extracted

    def aisu_process_row(self, gt_row: dict, pred_row: dict):
        """处理单例，输出二值标签行（case + 每个 AIU_AISU 0/1）"""
        case_id = gt_row.get(self.config.case_name, "unknown")

        gt_items = gt_row.get(self.config.gt_aisu_col, [])
        pred_items = pred_row.get(self.config.pred_aisu_col, [])
        gt_labels = set(self._parse_aiu_aisu_list(gt_items))
        pred_labels = set(self._parse_aiu_aisu_list(pred_items))

        res_gt = {"case": case_id}
        res_pred = {"case": case_id}

        for name in self.config.abnorm_list:
            res_gt[name] = 1 if name in gt_labels else 0
            res_pred[name] = 1 if name in pred_labels else 0

        return res_gt, res_pred

    def aisu_extract_batch(self, gt_datas: List[dict], pred_map: Dict[str, dict]):
        logger.info(f"并行提取 {len(gt_datas)} 条数据...")
        infos_gt, infos_pred = [], []

        def _iter():
            for row in gt_datas:
                cid = row.get(self.config.case_name)
                if cid in pred_map:
                    yield row, pred_map[cid]

        with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
            results = list(tqdm.tqdm(executor.map(lambda pair: self.aisu_process_row(*pair), _iter()),
                                     total=len(gt_datas)))
        for g, p in results:
            infos_gt.append(g)
            infos_pred.append(p)
        return pd.DataFrame(infos_gt), pd.DataFrame(infos_pred)

    def aisu_compute_performance(self, df_gt: pd.DataFrame, df_pred: pd.DataFrame):
        df_gt = df_gt.set_index("case")
        df_pred = df_pred.set_index("case")
        df_gt.index = df_gt.index.astype(str)
        df_pred.index = df_pred.index.astype(str)
        common = df_gt.index.intersection(df_pred.index)

        infos = []
        for name in self.config.abnorm_list:
            curr_gt = df_gt.loc[common, name].values
            curr_pred = df_pred.loc[common, name].values
            tp = ((curr_gt == 1) & (curr_pred == 1)).sum()
            fp = ((curr_gt == 0) & (curr_pred == 1)).sum()
            fn = ((curr_gt == 1) & (curr_pred == 0)).sum()
            recall = round(tp / (tp + fn + 1e-9), 4)
            precision = round(tp / (tp + fp + 1e-9), 4)
            f1 = round(2 * precision * recall / (precision + recall + 1e-9), 4)
            infos.append({
                "name": name,
                "gt": int(tp + fn),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "recall": recall,
                "precision": precision,
                "f1": f1
            })

        df_res = pd.DataFrame(infos)
        macro = {
            "name": "Macro_Avg",
            "gt": "-",
            "tp": "-",
            "fp": "-",
            "fn": "-",
            "recall": round(df_res["recall"].mean(), 4),
            "precision": round(df_res["precision"].mean(), 4),
            "f1": round(df_res["f1"].mean(), 4),
        }
        sum_tp, sum_fn, sum_fp = df_res["tp"].sum(), df_res["fn"].sum(), df_res["fp"].sum()
        micro = {
            "name": "Micro_Avg",
            "gt": "-",
            "tp": "-",
            "fp": "-",
            "fn": "-",
            "recall": round(sum_tp / (sum_tp + sum_fn + 1e-9), 4),
            "precision": round(sum_tp / (sum_tp + sum_fp + 1e-9), 4),
            "f1": round(2 * sum_tp / (2 * sum_tp + sum_fp + sum_fn + 1e-9), 4),
        }
        df_res = pd.concat([df_res, pd.DataFrame([micro, macro])], ignore_index=True)
        return df_res

    def run_eval(self, gt_jsonl_path: str, pred_jsonl_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        logger.info(f"GT: {gt_jsonl_path}")
        logger.info(f"PRED: {pred_jsonl_path}")

        gt_datas = []
        with open(gt_jsonl_path, "r") as f:
            for line in f:
                if line.strip():
                    gt_datas.append(json.loads(line))

        pred_map = {}
        with open(pred_jsonl_path, "r") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    cid = obj.get(self.config.case_name)
                    if cid is not None:
                        pred_map[cid] = obj

        # AISU 指标
        df_gt, df_pred = self.aisu_extract_batch(gt_datas, pred_map)
        df_perf = self.aisu_compute_performance(df_gt, df_pred)

        # 文本报告指标
        df_text = self.report_compute_performance(gt_datas, pred_map)

        return df_perf, df_text

    @staticmethod
    def _report_clean_pred(text: str) -> str:
        """滤除think块"""
        if not isinstance(text, str):
            return ""
        return _THINK_RE.sub("", text).strip()

    @staticmethod
    def _report_tokenize_zh(text: str) -> str:
        """字符级分词，适配中文 BLEU/ROUGE 计算（去空格后逐字加空格）"""
        return " ".join(list(text.replace(" ", "")))

    def report_compute_performance(
        self, gt_datas: List[dict], pred_map: Dict[str, dict]
    ) -> pd.DataFrame:
        """计算文本报告 BLEU / ROUGE 指标（字符级，适合中文）"""
        refs, hyps = [], []
        for row in gt_datas:
            cid = row.get(self.config.case_name)
            if cid not in pred_map:
                continue
            ref = row.get(self.config.raw_report_col, "") or ""
            pred = pred_map[cid].get(self.config.pred_report_col, "") or ""
            pred = self._report_clean_pred(pred)
            if not ref.strip() or not pred.strip():
                continue
            refs.append(ref)
            hyps.append(pred)

        logger.info(f"文本报告指标：共 {len(refs)} 条有效 ref/pred 对")
        results = []

        # ── BLEU（sacrebleu，字符级）─────────────────────────────────────────
        try:
            import sacrebleu
            bleu = sacrebleu.corpus_bleu(hyps, [refs], tokenize="char")
            results += [
                {"metric": "BLEU-1",  "score": round(bleu.precisions[0] / 100, 4)},
                {"metric": "BLEU-2",  "score": round(bleu.precisions[1] / 100, 4)},
                {"metric": "BLEU-4",  "score": round(bleu.score / 100, 4)},
            ]
        except ImportError:
            logger.warning("sacrebleu 未安装，跳过 BLEU。pip install sacrebleu")

        # ── ROUGE（rouge_score，字符级）──────────────────────────────────────
        try:
            from rouge_score import rouge_scorer as rs
            scorer = rs.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
            r1, r2, rl = [], [], []
            for ref, hyp in zip(refs, hyps):
                s = scorer.score(self._report_tokenize_zh(ref), self._report_tokenize_zh(hyp))
                r1.append(s["rouge1"].fmeasure)
                r2.append(s["rouge2"].fmeasure)
                rl.append(s["rougeL"].fmeasure)
            n = len(r1)
            results += [
                {"metric": "ROUGE-1", "score": round(sum(r1) / n, 4)},
                {"metric": "ROUGE-2", "score": round(sum(r2) / n, 4)},
                {"metric": "ROUGE-L", "score": round(sum(rl) / n, 4)},
            ]
        except ImportError:
            logger.warning("rouge_score 未安装，跳过 ROUGE。pip install rouge-score")

        df = pd.DataFrame(results)

        return df


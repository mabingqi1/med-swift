import copy
import os
from dataclasses import dataclass, field
from typing import List

from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from json_repair import repair_json
from loguru import logger
import numpy as np
import pandas as pd
import tqdm

from openai import OpenAI






default_abnorm_list = [
    '主动脉增宽', '主动脉钙化', '冠脉钙化', '异物/置入物', '心包积液', '心脏增大', '挫伤', '支气管扩张', '支气管炎',
    '支气管狭窄', '条索','气管支气管憩室', '气胸', '淋巴结增大', '炎症/感染', '皮下软组织损伤', '纵隔占位', '纵隔积气',
    '结核', '肺不张', '肺动脉增宽', '肺大泡', '肺气肿', '肺水肿', '肺结节', '肺肿物', '胸腔积液', '胸膜占位', '胸膜增厚',
    '脓肿', '膈肌抬高', '钙化', '间质性改变', '食管增厚', '食管裂孔疝', '骨折', '骨肿瘤', '骨质增生'
 ]


default_prompt_template = """
你是一名放射科智能助手，任务是从医生的胸部CT报告中提取出现的疾病。

请严格根据给定的【疾病列表】进行匹配和标准化，输出一个只包含疾病名称的 JSON 格式数组。

要求：
1. **输出格式**：必须是 JSON 数组（例如：["肺结节", "胸腔积液"]），不能包含任何其他文字。
2. **匹配规则**：
   - 如果报告中出现了疾病的同义词、描述性表达或略有变形的说法，也要映射为疾病列表中的标准名称（如"肺CA"对应"肺肿物"，"炎症"等同于"炎症/感染"）。
   - 如果报告中出现了解剖部位（如"左肺结节"中的"左肺"），去掉部位信息后再匹配疾病。
   - 如果描述为否定（如“未见结节”、“无胸腔积液”），不要包含在输出中。
   - 保留疾病核心特征（如"多发性肺结节"需保留"肺结节"）
3. **不要输出疾病列表中未提及的疾病**。
4. **不要推测未出现的疾病**。
5. **无法明确匹配的描述不纳入列表**。

疾病列表：
{abnorm_list}

报告：
{report}
"""










@dataclass
class ReportPerformanceComputorConfig:
    # llm
    base_url: str = "http://172.16.2.88:32521/v1"
    api_key: str = "EMPTY"
    model: str = "qwen"
    enable_thinking: bool = False
    max_tokens: int = 4096
    temperature: float = 0.0
    
    # abnorm
    abnorm_list: List[str] = field(default_factory=lambda: copy.deepcopy(default_abnorm_list))
    prompt_template: str = field(default_factory=lambda: copy.deepcopy(default_prompt_template))
    
    # name
    gt_name: str = "head_report"
    pred_name: str = "pred_llm"
    case_name: str = "series_instance_uid"  # "series_id"# ,
    
    
    # worker
    max_workers: int = 40


class ReportPerformanceComputor:
    def __init__(self, config: ReportPerformanceComputorConfig):
        self.config = config
        self.client = OpenAI(
            base_url=config.base_url,
            api_key=config.api_key,
        )
        
    
    def post_llm(self, prompt: str):
        messages = [
            dict(
                role="user",
                content=prompt
            )
        ]
        res = self.client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            extra_body=dict(
                chat_template_kwargs=dict(
                    enable_thinking=self.config.enable_thinking, # open thinking set to True
                )
            )
        ).choices[0]
        # print(res)
        return res.message


    def extract_aisu_from_report(self, report: str, case: str):
        ret = dict(case=case)
        
        # 判断疾病列表
        prompt = self.config.prompt_template.format(abnorm_list="、".join(self.config.abnorm_list), report=report)
        message = self.post_llm(prompt)
        content = message.content if self.config.enable_thinking else message.reasoning_content
        if content is None:
            content = message.content
        curr_abnorm_list = repair_json(content, return_objects=True)
        for curr_abnorm in curr_abnorm_list:
            if curr_abnorm not in self.config.abnorm_list:
                logger.warning(f"{case}: extracted aisu [{curr_abnorm}] not in abnorm list")
        
        for name in self.config.abnorm_list:
            ret[name] = 1 if name in curr_abnorm_list else 0
        return ret
    
    
    def extract_aisu_batch(self, datas: list):
        infos_gt = []
        infos_pred = []

        if self.config.gt_name != "":
            gt_ps = [(data[self.config.gt_name], data[self.config.case_name]) for data in datas]
            with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
                for info in tqdm.tqdm(executor.map(lambda x: self.extract_aisu_from_report(*x), gt_ps), total=len(gt_ps), desc="gt"):
                    infos_gt.append(info)

        if self.config.pred_name != "":
            pred_ps = [(data[self.config.pred_name], data[self.config.case_name]) for data in datas]
            with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
                for info in tqdm.tqdm(executor.map(lambda x: self.extract_aisu_from_report(*x), pred_ps), total=len(pred_ps), desc="pred"):
                    infos_pred.append(info)
        
        df_gt, df_pred = pd.DataFrame(infos_gt), pd.DataFrame(infos_pred)
                    
        return df_gt, df_pred
        
    
    def compute_performance(self, df_gt: pd.DataFrame, df_pred: pd.DataFrame):
        infos = []
        for name in self.config.abnorm_list:
            curr_gt = np.array(df_gt[name].tolist())
            curr_pred = np.array(df_pred[name].tolist())
            N_tp = ((curr_gt == 1) & (curr_pred == 1)).sum()
            N_tn = ((curr_gt == 0) & (curr_pred == 0)).sum()
            N_fp = ((curr_gt == 0) & (curr_pred == 1)).sum()
            N_fn = ((curr_gt == 1) & (curr_pred == 0)).sum()
            recall = round(N_tp / (N_tp + N_fn + 1e-5), 4)
            precision = round(N_tp / (N_tp + N_fp + 1e-5), 4)
            f1 = round(2 * (precision * recall) / (precision + recall + 1e-6), 4)
            infos.append(dict(
                name=name,
                gt=N_tp + N_fn,
                tp=N_tp,
                fp=N_fp,
                fn=N_fn,
                tn=N_tn,
                recall=recall,
                precision=precision,
                f1=f1
            ))
        
        # 先创建DataFrame用于计算macro mean
        df_out = pd.DataFrame(infos)
        
        # Macro mean: 所有类别指标的平均值
        macro_recall = round(df_out["recall"].mean(), 4)
        macro_precision = round(df_out["precision"].mean(), 4)
        macro_f1 = round(df_out["f1"].mean(), 4)
        
        # Micro mean: 所有类别的TP、FP、FN、TN加总后计算
        total_tp = df_out["tp"].sum()
        total_fp = df_out["fp"].sum()
        total_fn = df_out["fn"].sum()
        total_tn = df_out["tn"].sum()
        total_recall = round(total_tp / (total_tp + total_fn + 1e-5), 4)
        total_precision = round(total_tp / (total_tp + total_fp + 1e-5), 4)
        total_f1 = round(2 * (total_precision * total_recall) / (total_precision + total_recall + 1e-6), 4)
        
        # 添加汇总行
        infos.append(dict(
            name="micro_mean",
            gt=total_tp + total_fn,
            tp=total_tp,
            fp=total_fp,
            fn=total_fn,
            tn=total_tn,
            recall=total_recall,
            precision=total_precision,
            f1=total_f1
        ))
        
        infos.append(dict(
            name="macro_mean",
            gt="-",
            tp="-",
            fp="-",
            fn="-",
            tn="-",
            recall=macro_recall,
            precision=macro_precision,
            f1=macro_f1
        ))
        
        # 重新创建包含所有行的DataFrame
        df_out = pd.DataFrame(infos)
        return df_out
    
    def deal_one_with_path_jsonl(self, path_jsonl: str, is_save: bool=True):
        assert path_jsonl.endswith(".jsonl")
        with open(path_jsonl) as f:
            datas = [json.loads(x) for x in f.readlines()]
            
        df_gt, df_pred = self.extract_aisu_batch(datas)
        df_performance = self.compute_performance(df_gt, df_pred)
        
        if is_save is True:
            df_gt.to_csv(path_jsonl[:-6] + f'-aisu-{self.config.gt_name}.csv', index=None)
            df_pred.to_csv(path_jsonl[:-6] + f'-aisu-{self.config.pred_name}.csv', index=None)
        
        return df_performance, df_gt, df_pred

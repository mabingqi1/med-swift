import argparse
import json
import os
import re
from tqdm import tqdm

import math
from typing import Tuple, List


def parse_report_to_wys_wyg(
    content: str, 
    findings_prefix: str="Findings:", 
    impressions_prefix: str="Impressions:"
) -> Tuple[str, str]:
    findings = ""
    impressions = ""
    
    if impressions_prefix in content:
        impressions = (content + " ").split(impressions_prefix)[-1].strip()
        content = (" " + content).split(impressions_prefix)[0].strip()
    if findings_prefix in content:
        findings = (content + " ").split(findings_prefix)[-1].strip()
    
    return findings, impressions


parser = argparse.ArgumentParser()
parser.add_argument("--path_result", type=str, required=True)
args = parser.parse_args()

input_path = args.path_result
output_path = args.path_result + "-format.json"

# Read the JSONL file and convert it to a list of dictionaries
with open(input_path, "r") as f:
    jsonl_data = f.readlines()
    json_data = [json.loads(line) for line in jsonl_data]

data = [{"outputs": [{"value": {"generated_reports": []}}]}]
for d in tqdm(json_data):
    findings, impression = parse_report_to_wys_wyg(d["pred_llm"])

    # 清理两段文字
    report_text = f"{findings.strip()} {impression.strip()}".strip()

    data[0]["outputs"][0]["value"]["generated_reports"].append(
        {
            "input_image_name": d["VolumeName"],
            "report": report_text,
        }
    )

with open(output_path, "w") as f:
    json.dump(data, f, indent=2)

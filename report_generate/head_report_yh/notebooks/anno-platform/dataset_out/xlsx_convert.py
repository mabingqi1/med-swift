      
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Excel URL 链接修复脚本
功能：读取 .xlsx 文件，修复其中所有 =HYPERLINK(...) 公式的 URL 编码问题，
     确保链接可被 Excel / WPS 正常识别。
使用方法：python fix_excel_links.py input.xlsx output.xlsx
"""

import re
import sys
from urllib.parse import urlparse, parse_qs, urlunparse, quote
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter


import openpyxl
import re

# 修改你的文件路径

file_in = r"/yinghepool/mabingqi/med-projects/report_generate/head_report_yh/notebooks/anno-platform/dataset_out/CT颅脑报告修改-天坛本地数据（1w）-第三阶段.xlsx"
file_out = r"/yinghepool/mabingqi/med-projects/report_generate/head_report_yh/notebooks/anno-platform/dataset_out/CT颅脑报告修改-天坛本地数据（1w）-第三阶段-超链接.xlsx"
# 匹配HYPERLINK括号内第一个引号里的链接
reg = re.compile(r'HYPERLINK\("([^"]+)".*?\)', re.IGNORECASE)

wb = openpyxl.load_workbook(file_in)
for sheet_name in wb.sheetnames:
    ws = wb[sheet_name]
    # 遍历每行每格
    for row in ws.iter_rows():
        for cell in row:
            if cell.value and isinstance(cell.value, str) and cell.value.startswith("=HYPERLINK"):
                res = reg.search(cell.value)
                if res:
                    real_url = res.group(1)
                    cell.value = real_url  # 替换为纯链接文本
                    cell.number_format = "@" # 文本格式防止变形
wb.save(file_out)
print(f"处理完毕，新文件：{file_out}")


# if __name__ == "__main__":
    # if len(sys.argv) != 3:
    #     print("用法: python fix_excel_links.py <输入文件.xlsx> <输出文件.xlsx>")
    #     sys.exit(1)




    # fix_excel_links(input_file, output_file)

    
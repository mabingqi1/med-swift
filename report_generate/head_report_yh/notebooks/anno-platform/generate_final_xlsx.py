import json
import pandas as pd


INPUT_JSON = "/yinghepool/mm-data/anno-platform/anno-list/HeadReport2.0_CT_TestDataset_tiantan162_20260318.json"
DIR_DATAS = "/yinghepool/mm-data/anno-platform/datas/HeadReport2.0_CT_TestDataset_tiantan162_20260318"
OUTPUT_XLSX = "/yinghepool/mabingqi/med-swift/notebooks/anno-platform_scripts/HeadReport2.0_CT_TestDataset_tiantan162_20260318.xlsx"


def main():
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for item in data:
        study_instance_uid = item.get("study_instance_uid", "").strip()
        viewer_url = (
            f"https://med-viewer.imagecore.com.cn/viewer"
            f"?dir_datas={DIR_DATAS}"
            f"&study_instance_uid={study_instance_uid}"
            f"&version_load=HeadReport2.0-TestDataset-tiantan162"
        )
        rows.append({
            "study_instance_uid": study_instance_uid,
            "viewer_url": viewer_url,
        })

    df = pd.DataFrame(rows, columns=["study_instance_uid", "viewer_url"])
    df.to_excel(OUTPUT_XLSX, index=False)

    print(f"Saved {len(df)} rows to {OUTPUT_XLSX}")


if __name__ == "__main__":
    main()
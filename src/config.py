"""共用設定：只用標準函式庫，讓 check 工作能快速執行。"""
import hashlib
import json
from pathlib import Path

BBOX = [140.39, 42.64, 141.01, 43.09]
CRS = "EPSG:32654"
RES = 20
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
SEASON = ("07-01", "09-30")
MAX_CLOUD = 40
MIN_AREA_M2 = 5000
KEEP_CLASSES = [10, 20]  # WorldCover: 10=樹木 20=灌木
THRESH = {"ndvi_before_min": 0.5, "ndvi_after_max": 0.35,
          "dndvi_max": -0.3, "dnbr_min": 0.2}

# ---- ML ----------------------------------------------------------------
HANSEN = {"version": "GFC-2024-v1.12", "last_year": 2024,
          "base_url": "https://storage.googleapis.com/earthenginepartners-hansen/GFC-2024-v1.12"}
ML_CFG = {"tc_min": 30, "block_px": 250, "val_frac": 0.3,
          "neg_ratio": 10, "pos_cap": 200000, "seed": 42,
          "pos_max_dndvi": -0.1}  # 標籤清理：正樣本須實際觀察到 NDVI 淨下降
ML_PARAMS = {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31,
             "min_child_samples": 50, "subsample": 0.8, "subsample_freq": 1,
             "colsample_bytree": 0.8, "random_state": 42, "n_jobs": -1, "verbose": -1}
# 品質閘門：ML 要通過才會成為地圖預設圖層
GATE = {"min_labels": 20, "precision_floor": 0.7, "tolerance": 0.05,
        "count_ratio": [0.3, 3.0]}
LABEL_MATCH_M = 10  # 人工標籤與斑塊的配對距離(公尺)

PIPELINE_VERSION = "v3-clean-labels"  # 改演算法時手動 +1，會觸發重跑

PARAMS = {"bbox": BBOX, "res": RES, "season": SEASON, "max_cloud": MAX_CLOUD,
          "min_area_m2": MIN_AREA_M2, "keep_classes": KEEP_CLASSES,
          "thresholds": THRESH, "hansen": HANSEN, "ml_cfg": ML_CFG,
          "ml_params": ML_PARAMS, "gate": GATE}


def search_items(catalog, year):
    return list(catalog.search(
        collections=["sentinel-2-l2a"], bbox=BBOX,
        datetime=f"{year}-{SEASON[0]}/{year}-{SEASON[1]}",
        query={"eo:cloud_cover": {"lt": MAX_CLOUD}},
    ).items())


def labels_hash():
    p = Path("validation/labels.csv")
    return hashlib.sha256(p.read_bytes()).hexdigest()[:8] if p.exists() else None


def fingerprint(ids_by_year):
    """輸入(影像清單 + 參數 + 標籤 + 版本)的指紋"""
    payload = {"version": PIPELINE_VERSION, "params": PARAMS, "labels": labels_hash(),
               "items": {str(k): sorted(v) for k, v in ids_by_year.items()}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]

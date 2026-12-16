"""獨立測試集工具（不屬於日常 pipeline，pipeline 不會讀取測試標籤）。

  1) 抽樣（凍結版本的輸出，隨機、不含機率等提示）：
     python src/testset.py sample --ml changes_ml.geojson --rules changes_rules.geojson \
         --dev validation/labels.csv --n 30 --seed 2026 --out test_to_label.csv
  2) 人工在 label 欄填 1 / 0；沒把握就留白（視為 unsure，不要硬猜）
  3) 另存為 validation/test_labels.csv 並 commit，之後「只執行一次」評估：
     python src/testset.py eval --ml changes_ml.geojson --rules changes_rules.geojson \
         --labels validation/test_labels.csv
"""
import argparse
import json
import math

import geopandas as gpd
import numpy as np
import pandas as pd

from config import CRS, LABEL_MATCH_M


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def read(path):
    g = gpd.read_file(path)
    return g if len(g) else None


def cmd_sample(a):
    ml = read(a.ml)
    pool = ml[["geometry"]].copy()
    if a.rules:   # 從兩種方法的聯集抽樣，才能公平比較；規則法斑塊若與 ML 重疊就不重複計
        ru = read(a.rules)
        if ru is not None:
            hit = set(gpd.sjoin(ru[["geometry"]], ml[["geometry"]], predicate="intersects").index)
            pool = pd.concat([pool, ru.loc[~ru.index.isin(hit), ["geometry"]]], ignore_index=True)
    pool = gpd.GeoDataFrame(pool, crs=ml.crs)
    if a.dev:     # 排除已用於開發的標籤，避免污染
        dev = pd.read_csv(a.dev)
        if len(dev):
            pts = gpd.GeoDataFrame(dev, geometry=gpd.points_from_xy(dev.lon, dev.lat), crs=4326).to_crs(CRS)
            buf = pts.geometry.buffer(LABEL_MATCH_M)
            keep = ~pool.to_crs(CRS).geometry.apply(lambda g: buf.intersects(g).any())
            print(f"排除開發標籤已涵蓋的斑塊 {int((~keep).sum())} 個")
            pool = pool[keep.values]
    if len(pool) < a.n:
        raise SystemExit(f"可抽樣斑塊只有 {len(pool)}，少於 {a.n}")
    s = pool.sample(n=a.n, random_state=a.seed)
    rp = s.geometry.representative_point()
    out = pd.DataFrame({"lon": rp.x.round(5), "lat": rp.y.round(5), "label": ""})
    out.to_csv(a.out, index=False)
    print(f"已抽出 {a.n} 筆（seed={a.seed}，母體 {len(pool)}）-> {a.out}")
    print("請在 label 欄填 1 / 0，沒把握就留白。標註時不要看模型機率或哪個方法偵測到。")


def evaluate(gdf, pts, y):
    """gdf: 方法的斑塊；pts: 測試點；y: 1/0/NaN(unsure)"""
    pos_total = int((y == 1).sum())
    if gdf is None:
        return {"matched": 0, "precision": None, "found": 0, "pooled_recall": 0.0 if pos_total else None}
    j = gpd.sjoin_nearest(pts.assign(y=y.values), gdf.to_crs(CRS)[["geometry"]],
                          how="left", max_distance=LABEL_MATCH_M, distance_col="d")
    j = j[~j.index.duplicated()]
    m = j[j["index_right"].notna()]
    sure = m[m["y"].notna()]
    unsure = int(m["y"].isna().sum())
    k, n = int((sure["y"] == 1).sum()), int(len(sure))
    res = {"matched": int(len(m)), "unsure_matched": unsure,
           "precision": round(k / n, 3) if n else None, "precision_ci95": wilson(k, n),
           "found": int((m["y"] == 1).sum()), "pooled_recall": round(int((m["y"] == 1).sum()) / pos_total, 3) if pos_total else None}
    if unsure and (n + unsure):   # 不確定的標籤給出最好/最壞情況
        res["precision_bounds_if_unsure"] = [round(k / (n + unsure), 3), round((k + unsure) / (n + unsure), 3)]
    return res


def cmd_eval(a):
    lab = pd.read_csv(a.labels)
    y = pd.to_numeric(lab["label"], errors="coerce").where(lambda s: s.isin([0, 1]))
    pts = gpd.GeoDataFrame(lab, geometry=gpd.points_from_xy(lab.lon, lab.lat), crs=4326).to_crs(CRS)
    report = {"n_labels": int(len(lab)), "n_unsure": int(y.isna().sum()),
              "n_positive": int((y == 1).sum()),
              "ml": evaluate(read(a.ml), pts, y)}
    if a.rules:
        report["rules"] = evaluate(read(a.rules), pts, y)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("\n提醒：這是最終數字。看完之後若再調整任何東西，這批標籤就不再『乾淨』，需要新的測試集。")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--ml", required=True); s.add_argument("--rules"); s.add_argument("--dev")
    s.add_argument("--n", type=int, default=30); s.add_argument("--seed", type=int, required=True)
    s.add_argument("--out", default="test_to_label.csv")
    e = sub.add_parser("eval")
    e.add_argument("--ml", required=True); e.add_argument("--rules"); e.add_argument("--labels", required=True)
    a = ap.parse_args()
    cmd_sample(a) if a.cmd == "sample" else cmd_eval(a)

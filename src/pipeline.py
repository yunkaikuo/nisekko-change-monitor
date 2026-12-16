"""Step 3: 規則法 + LightGBM、人工標籤驗證、品質閘門、MLflow 追蹤"""
import argparse
import hashlib
import json
import math
import os
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import planetary_computer as pc
import xarray as xr
from odc.stac import configure_rio, load
from pystac_client import Client
from rasterio import features
from rasterio.transform import from_origin
from scipy import ndimage
from shapely.geometry import shape

import ml
from config import (BBOX, CRS, GATE, HANSEN, KEEP_CLASSES, LABEL_MATCH_M,
                    MIN_AREA_M2, PARAMS, PIPELINE_VERSION, RES, STAC_URL,
                    THRESH, fingerprint, search_items)

OUT = Path("web/data")
ART = Path("artifacts")
LABELS = Path("validation/labels.csv")


# ---------------------------------------------------------------- 資料
def composite(catalog, year):
    items = search_items(catalog, year)
    print(f"[{year}] 找到 {len(items)} 景")
    if not items:
        raise SystemExit(f"{year} 沒有符合條件的影像")
    ds = load(items, bands=["B04", "B08", "B12", "SCL"], bbox=BBOX, crs=CRS,
              resolution=RES, groupby="solar_day", chunks={"x": 1024, "y": 1024},
              resampling={"SCL": "nearest", "*": "bilinear"})
    ok = ds["SCL"].isin([4, 5])
    offset = xr.where(ds.time >= np.datetime64("2022-01-25"), 1000, 0)

    def refl(b):
        a = ds[b].astype("float32")
        a = a.where(a > 0)
        return ((a - offset) / 10000).clip(0, 1).where(ok)

    red, nir, swir = refl("B04"), refl("B08"), refl("B12")
    out = xr.Dataset({"ndvi": (nir - red) / (nir + red),
                      "nbr": (nir - swir) / (nir + swir)}
                     ).chunk({"time": -1}).median("time", skipna=True).compute()
    clouds = [c for c in (i.properties.get("eo:cloud_cover") for i in items) if c is not None]
    return out, {
        "scenes": len(items), "dates": int(ds.sizes["time"]),
        "item_ids": [i.id for i in items],
        "cloud_mean": round(float(np.mean(clouds)), 1) if clouds else None,
        "valid_ratio": round(float(np.isfinite(out["ndvi"].values).mean()), 3),
    }


def landcover(catalog):
    items = list(catalog.search(collections=["esa-worldcover"], bbox=BBOX,
                                datetime="2021-01-01/2021-12-31").items())
    print(f"WorldCover 找到 {len(items)} 個圖磚")
    ds = load(items, bands=["map"], bbox=BBOX, crs=CRS, resolution=RES, resampling="mode")
    return ds["map"].max("time").compute().values, [i.id for i in items]


def grid_transform(after):
    x, y = after.x.values, after.y.values
    assert y[0] > y[-1], "y 軸應為由北到南"
    return from_origin(x[0] - RES / 2, y[0] + RES / 2, RES, RES)


# ---------------------------------------------------------------- 偵測
def rules_mask(ndvi_b, ndvi_a, nbr_b, nbr_a, lc):
    dndvi, dnbr = ndvi_a - ndvi_b, nbr_b - nbr_a
    m = ((ndvi_b > THRESH["ndvi_before_min"]) & (ndvi_a < THRESH["ndvi_after_max"])
         & (dndvi < THRESH["dndvi_max"]) & (dnbr > THRESH["dnbr_min"]))
    return m & np.isin(lc, KEEP_CLASSES)


def vectorize(mask, transform, extras):
    """遮罩 -> 連通區域 -> 過濾 0.5 ha -> 向量斑塊；extras 是要取區域平均的欄位"""
    lab, n = ndimage.label(mask)
    ids = np.arange(1, n + 1)
    sizes = ndimage.sum(mask, lab, ids)
    keep = ids[sizes >= math.ceil(MIN_AREA_M2 / (RES * RES))]
    lab = np.where(np.isin(lab, keep), lab, 0).astype("int32")
    print(f"候選斑塊 {n}，面積 >= 0.5 ha 保留 {len(keep)}")
    cols = ["id", "area_ha", *extras.keys(), "lon", "lat", "geometry"]
    if len(keep) == 0:
        return gpd.GeoDataFrame(columns=cols, geometry="geometry", crs=4326)
    means = {k: dict(zip(keep, ndimage.mean(a, lab, keep))) for k, a in extras.items()}
    sz = dict(zip(ids, sizes))
    rows = []
    for geom, val in features.shapes(lab, mask=lab > 0, transform=transform):
        v = int(val)
        r = {"id": v, "area_ha": round(sz[v] * RES * RES / 10000, 2)}
        r.update({k: round(float(means[k][v]), 2) for k in extras})
        r["geometry"] = shape(geom).simplify(RES / 2)
        rows.append(r)
    gdf = gpd.GeoDataFrame(rows, crs=CRS).to_crs(4326)
    rp = gdf.geometry.representative_point()
    gdf["lon"], gdf["lat"] = rp.x.round(5), rp.y.round(5)
    return gdf


def mark_overlap(a, b):
    """標示 a 的斑塊是否與 b 的任一斑塊相交（兩種方法是否一致）"""
    if len(a) == 0:
        return a
    hit = set(gpd.sjoin(a[["geometry"]], b[["geometry"]], predicate="intersects").index) if len(b) else set()
    a["overlap"] = a.index.isin(list(hit)).astype(int)
    return a


# ---------------------------------------------------------------- 評估
def load_labels(path=LABELS):
    if not Path(path).exists():
        return None
    df = pd.read_csv(path)
    return df if len(df) else None


def precision(gdf, labels):
    """以人工標籤（lon,lat,label；1=真實變化 0=誤報）評估斑塊層級品質。
    precision：該方法的斑塊中，被標為真實變化的比例。
    pooled_recall：所有標為 1 的點中，落在該方法斑塊內的比例（相對指標，
    只涵蓋『至少被某個方法抓到並被人工確認』的變化，會高估真實召回率）。"""
    n_lab = 0 if labels is None else int(len(labels))
    empty = {"labeled": n_lab, "matched": 0, "precision": None,
             "positives": 0, "found": 0, "pooled_recall": None}
    if labels is None:
        return empty
    n_pos = int((labels["label"] == 1).sum())
    empty["positives"] = n_pos
    if len(gdf) == 0:
        return empty
    pts = gpd.GeoDataFrame(labels, geometry=gpd.points_from_xy(labels.lon, labels.lat),
                           crs=4326).to_crs(CRS)
    polys = gdf.to_crs(CRS)[["id", "geometry"]]
    j = gpd.sjoin_nearest(pts, polys, how="left", max_distance=LABEL_MATCH_M)
    j = j[~j.index.duplicated()]
    m = j[j["id"].notna()]
    found = int((m["label"] == 1).sum())
    return {"labeled": n_lab, "matched": int(len(m)),
            "precision": round(float(m["label"].mean()), 3) if len(m) else None,
            "positives": n_pos, "found": found,
            "pooled_recall": round(found / n_pos, 3) if n_pos else None}


def gate(h_rules, h_ml, n_rules, n_ml, pix):
    """品質閘門：全部條件通過，ML 才成為預設圖層"""
    reasons = []
    if pix is None or pix.get("ap") is None:
        reasons.append("驗證區塊的正樣本不足，無法評估模型")
    if h_ml["matched"] < GATE["min_labels"]:
        reasons.append(f"ML 斑塊上的人工標籤不足（{h_ml['matched']}/{GATE['min_labels']}），請在地圖的 ML 圖層補標")
    elif h_ml["precision"] < GATE["precision_floor"]:
        reasons.append(f"ML precision {h_ml['precision']} 低於下限 {GATE['precision_floor']}")
    elif (h_rules["precision"] is not None
          and h_ml["precision"] < h_rules["precision"] - GATE["tolerance"]):
        reasons.append(f"ML precision {h_ml['precision']} 明顯低於規則法 {h_rules['precision']}")
    if n_rules > 0:
        ratio = n_ml / n_rules
        lo, hi = GATE["count_ratio"]
        if not lo <= ratio <= hi:
            reasons.append(f"ML 與規則法斑塊數比例異常（{ratio:.2f}）")
    return {"passed": not reasons, "primary": "ml" if not reasons else "rules", "reasons": reasons}


# ---------------------------------------------------------------- 工具
def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def write_geojson(gdf, path):
    if len(gdf) == 0:
        Path(path).write_text('{"type":"FeatureCollection","features":[]}')
    else:
        gdf.to_file(path, driver="GeoJSON")


def log_mlflow(a, fp, metrics, params, files):
    import mlflow
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("niseko-change")
    with mlflow.start_run(run_name=f"{a.base}-{a.current}-{fp}"):
        mlflow.set_tags({"git_sha": os.getenv("GITHUB_SHA", "local"), "fingerprint": fp,
                         "pipeline_version": PIPELINE_VERSION})
        mlflow.log_params(params)
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None})
        for f in files:
            mlflow.log_artifact(str(f))


# ---------------------------------------------------------------- 主程式
def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=int, default=2022)
    ap.add_argument("--current", type=int, default=2026)
    a = ap.parse_args()
    pos_years = [y - 2000 for y in range(a.base + 1, min(a.current, HANSEN["last_year"]) + 1)]
    if not pos_years:
        raise SystemExit(f"Hansen 只到 {HANSEN['last_year']}，基準年需小於等於 {HANSEN['last_year'] - 1}")

    configure_rio(cloud_defaults=True)
    catalog = Client.open(STAC_URL, modifier=pc.sign_inplace)
    before, sb = composite(catalog, a.base)
    after, sa = composite(catalog, a.current)
    lc, lc_ids = landcover(catalog)
    transform = grid_transform(after)
    nb, na = before["ndvi"].values, after["ndvi"].values
    bb, ba = before["nbr"].values, after["nbr"].values
    base_extras = {"ndvi_before": nb, "ndvi_after": na}

    # 1) 規則法
    rules = vectorize(rules_mask(nb, na, bb, ba, lc), transform, base_extras)

    # 2) LightGBM
    X = ml.feature_stack(before, after, lc)
    lossyear = ml.read_hansen("lossyear", transform, lc.shape)
    tc = ml.read_hansen("treecover2000", transform, lc.shape)
    domain = np.isin(lc, KEEP_CLASSES)
    model, thr, pix, imp = ml.train_eval(X, lossyear, tc, pos_years, domain)
    proba = ml.predict(model, X, domain)
    mlg = vectorize((proba >= thr) & domain, transform, {**base_extras, "prob": proba})
    mark_overlap(rules, mlg)
    mark_overlap(mlg, rules)

    # 3) 以人工標籤評估 + 閘門
    labels = load_labels()
    h_rules, h_ml = precision(rules, labels), precision(mlg, labels)
    g = gate(h_rules, h_ml, len(rules), len(mlg), pix)
    primary = mlg if g["primary"] == "ml" else rules
    h_primary = h_ml if g["primary"] == "ml" else h_rules
    print("閘門：", json.dumps(g, ensure_ascii=False))

    # 4) 輸出
    OUT.mkdir(parents=True, exist_ok=True)
    ART.mkdir(exist_ok=True)
    write_geojson(rules, OUT / "changes_rules.geojson")
    write_geojson(mlg, OUT / "changes_ml.geojson")
    model.booster_.save_model(str(ART / "model.txt"))
    (ART / "feature_importance.json").write_text(json.dumps(imp, indent=2))
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    fp = fingerprint({a.base: sb["item_ids"], a.current: sa["item_ids"]})

    def stats(g_, h_):
        return {"patches": int(len(g_)),
                "total_area_ha": round(float(g_["area_ha"].sum()), 1) if len(g_) else 0,
                "validation": h_}

    metrics = {
        "run_at": now, "pipeline_version": PIPELINE_VERSION, "fingerprint": fp,
        "years": {"base": a.base, "current": a.current},
        "scenes": {"base": sb["scenes"], "current": sa["scenes"]},
        "dates": {"base": sb["dates"], "current": sa["dates"]},
        "cloud_mean": {"base": sb["cloud_mean"], "current": sa["cloud_mean"]},
        "valid_ratio": {"base": sb["valid_ratio"], "current": sa["valid_ratio"]},
        "primary": g["primary"], "gate": g,
        **stats(primary, h_primary),
        "rules": stats(rules, h_rules),
        "ml": {**stats(mlg, h_ml), "pixel": pix, "feature_importance": imp},
        "duration_s": round(time.time() - t0), "alerts": [],
    }
    manifest = {
        "run_id": os.getenv("GITHUB_RUN_ID", "local"), "run_at": now,
        "git_sha": os.getenv("GITHUB_SHA", "local"),
        "pipeline_version": PIPELINE_VERSION, "fingerprint": fp,
        "years": {"base": a.base, "current": a.current}, "params": PARAMS,
        "inputs": {"stac": STAC_URL,
                   "sentinel2_items": {str(a.base): sb["item_ids"], str(a.current): sa["item_ids"]},
                   "worldcover_items": lc_ids,
                   "hansen": {"version": HANSEN["version"],
                              "tile": ml.hansen_tile(BBOX[0], BBOX[3]),
                              "positive_loss_years": [2000 + y for y in pos_years]}},
        "outputs": {"changes_rules.geojson": sha256(OUT / "changes_rules.geojson"),
                    "changes_ml.geojson": sha256(OUT / "changes_ml.geojson"),
                    "model.txt": sha256(ART / "model.txt")},
        "env": {"python": platform.python_version(),
                "packages": {p: version(p) for p in
                             ["numpy", "xarray", "odc-stac", "geopandas", "rasterio",
                              "lightgbm", "scikit-learn"]}},
    }
    summary = {"base_year": a.base, "current_year": a.current, "run_at": now,
               "primary": g["primary"], "gate_passed": g["passed"], "reasons": g["reasons"],
               "rules": {"patches": len(rules)}, "ml": {"patches": len(mlg)},
               "patches": metrics["patches"], "total_area_ha": metrics["total_area_ha"]}
    for name, obj in [("manifest", manifest), ("metrics", metrics), ("summary", summary)]:
        (OUT / f"{name}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=2))

    # 5) MLflow（預設 SQLite；設 MLFLOW_TRACKING_URI 可改接遠端）。
    #    追蹤失敗只發警告，不影響偵測結果與部署。
    try:
        log_mlflow(a, fp, {
            "ap_val": pix["ap"], "auc_val": pix["auc"], "precision_val_px": pix["precision"],
            "recall_val_px": pix["recall"], "threshold": thr,
            "patches_rules": len(rules), "patches_ml": len(mlg),
            "human_precision_rules": h_rules["precision"], "human_precision_ml": h_ml["precision"],
            "human_matched_ml": h_ml["matched"], "gate_passed": int(g["passed"]),
        }, {"base": a.base, "current": a.current, "hansen": HANSEN["version"],
            "n_pos_train": pix["n_pos_train"], "n_neg_train": pix["n_neg_train"],
            "features": ",".join(ml.FEATURES), "pipeline_version": PIPELINE_VERSION},
            [ART / "model.txt", ART / "feature_importance.json", OUT / "metrics.json"])
    except Exception as e:  # noqa: BLE001
        print(f"::warning::MLflow 記錄失敗（不影響結果）：{type(e).__name__}: {e}")
    print(json.dumps({k: metrics[k] for k in ["primary", "gate", "rules", "duration_s"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

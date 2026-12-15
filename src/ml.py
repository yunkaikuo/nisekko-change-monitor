"""LightGBM 像素分類：以 Hansen 森林損失為弱標籤，空間區塊切分驗證。"""
import math

import lightgbm as lgb
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score)

from config import BBOX, CRS, HANSEN, ML_CFG, ML_PARAMS

FEATURES = ["ndvi_b", "ndvi_a", "dndvi", "nbr_b", "nbr_a", "dnbr", "lc"]


def feature_stack(before, after, lc):
    nb, na = before["ndvi"].values, after["ndvi"].values
    bb, ba = before["nbr"].values, after["nbr"].values
    return np.stack([nb, na, na - nb, bb, ba, bb - ba, lc.astype("float32")],
                    axis=-1).astype("float32")


def hansen_tile(lon, lat):
    """Hansen 以 10x10 度網格的左上角命名，例如 50N_140E"""
    top = int(math.ceil(lat / 10.0) * 10)
    left = int(math.floor(lon / 10.0) * 10)
    return f"{abs(top):02d}{'N' if top >= 0 else 'S'}_{abs(left):03d}{'E' if left >= 0 else 'W'}"


def read_hansen(layer, transform, shape):
    """以 /vsicurl 讀取單一 Hansen 圖磚，重投影並對齊到我們的 20 m 網格"""
    lon0, lat1 = BBOX[0], BBOX[3]
    top = int(math.ceil(lat1 / 10.0) * 10)
    left = int(math.floor(lon0 / 10.0) * 10)
    assert BBOX[2] <= left + 10 and BBOX[1] >= top - 10, "AOI 跨越多個 Hansen 圖磚，需擴充程式"
    tile = hansen_tile(lon0, lat1)
    v = HANSEN["version"]
    url = f"/vsicurl/{HANSEN['base_url']}/Hansen_{v}_{layer}_{tile}.tif"
    print("讀取", url)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                      CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
        with rasterio.open(url) as src:
            with WarpedVRT(src, crs=CRS, transform=transform, width=shape[1],
                           height=shape[0], resampling=Resampling.nearest) as vrt:
                return vrt.read(1)


def block_ids(shape, blk):
    r = np.arange(shape[0])[:, None] // blk
    c = np.arange(shape[1])[None, :] // blk
    return r * ((shape[1] + blk - 1) // blk) + c


def train_eval(X, lossyear, tc, pos_years, domain, cfg=ML_CFG, params=ML_PARAMS):
    """正樣本：目標年間發生損失；負樣本：2024 前從未損失的森林像素。
    驗證以『空間區塊』切分，避免相鄰像素洩漏。"""
    rng = np.random.default_rng(cfg["seed"])
    H, W, F = X.shape
    # 訓練/驗證範圍必須與預測範圍(domain)一致，指標才有意義
    valid = np.isfinite(X).all(axis=-1) & (tc >= cfg["tc_min"]) & domain
    # 標籤清理：Hansen 標記損失但 2026 年已長回(NDVI 沒下降)的像素不當正樣本
    pos = (valid & np.isin(lossyear, pos_years)
           & (X[..., FEATURES.index("dndvi")] < cfg.get("pos_max_dndvi", -0.1)))
    neg = valid & (lossyear == 0)

    blocks = block_ids((H, W), cfg["block_px"])
    ub = np.unique(blocks)
    val_blocks = rng.choice(ub, size=max(1, int(len(ub) * cfg["val_frac"])), replace=False)
    is_val = np.isin(blocks, val_blocks)

    tr_pos = np.flatnonzero((pos & ~is_val).ravel())
    tr_neg = np.flatnonzero((neg & ~is_val).ravel())
    if len(tr_pos) < 100:
        raise SystemExit(f"訓練正樣本過少（{len(tr_pos)}），無法訓練")
    tr_pos = rng.permutation(tr_pos)[:cfg["pos_cap"]]
    tr_neg = rng.choice(tr_neg, min(len(tr_neg), len(tr_pos) * cfg["neg_ratio"]), replace=False)

    Xf = X.reshape(-1, F)
    idx = np.concatenate([tr_pos, tr_neg])
    y = np.r_[np.ones(len(tr_pos)), np.zeros(len(tr_neg))]
    model = lgb.LGBMClassifier(**params).fit(Xf[idx], y)

    vi = np.flatnonzero(((pos | neg) & is_val).ravel())
    yv = pos.ravel()[vi].astype(int)
    m = {"n_pos_train": int(len(tr_pos)), "n_neg_train": int(len(tr_neg)),
         "n_pos_val": int(yv.sum()), "n_val": int(len(vi)),
         "val_blocks": int(len(val_blocks)), "ap": None, "auc": None,
         "precision": None, "recall": None}
    thr = 0.5
    if yv.sum() >= 50 and yv.sum() < len(yv):
        s = model.predict_proba(Xf[vi])[:, 1]
        m["ap"] = round(float(average_precision_score(yv, s)), 3)
        m["auc"] = round(float(roc_auc_score(yv, s)), 3)
        p, r, t = precision_recall_curve(yv, s)
        f = (1.25 * p * r) / (0.25 * p + r + 1e-9)   # F0.5：偏重 precision
        i = int(np.nanargmax(f[:-1]))
        thr = float(t[i])
        m["precision"], m["recall"] = round(float(p[i]), 3), round(float(r[i]), 3)
    m["threshold"] = round(thr, 4)
    imp = dict(zip(FEATURES, model.booster_.feature_importance(importance_type="gain").round(1).tolist()))
    return model, thr, m, imp


def predict(model, X, domain, chunk=500_000):
    Xf = X.reshape(-1, X.shape[-1])
    out = np.zeros(Xf.shape[0], dtype="float32")
    idx = np.flatnonzero((domain & np.isfinite(X).all(axis=-1)).ravel())
    for s in range(0, len(idx), chunk):
        j = idx[s:s + chunk]
        out[j] = model.predict_proba(Xf[j])[:, 1]
    return out.reshape(X.shape[:2])

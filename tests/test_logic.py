"""不需網路的邏輯測試：以合成資料驗證 向量化、訓練、評估、閘門。
執行：python tests/test_logic.py"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import ml
import pipeline as P
from config import fingerprint

rng = np.random.default_rng(0)
H = W = 400
y = 4_000_000 - np.arange(H) * 20.0
x = 400_000 + np.arange(W) * 20.0

# 合成世界：整片森林；三塊「開發」與一塊「農田」
ndvi_b = rng.normal(0.8, 0.03, (H, W)).astype("float32")
ndvi_a = ndvi_b.copy()
lossyear = np.zeros((H, W), "uint8")
lc = np.full((H, W), 10, "uint8")
for r0, c0 in [(50, 50), (200, 300), (320, 100)]:
    ndvi_a[r0:r0 + 12, c0:c0 + 12] = 0.15
    lossyear[r0:r0 + 12, c0:c0 + 12] = 23
lc[100:140, 100:140] = 40                     # 農田
ndvi_a[100:140, 100:140] = 0.1                # 農田 NDVI 暴跌（輪作假警報）
nbr_b = ndvi_b * 0.9
nbr_a = ndvi_a * 0.9
before = xr.Dataset({"ndvi": (("y", "x"), ndvi_b), "nbr": (("y", "x"), nbr_b)}, coords={"y": y, "x": x})
after = xr.Dataset({"ndvi": (("y", "x"), ndvi_a), "nbr": (("y", "x"), nbr_a)}, coords={"y": y, "x": x})
tf = P.grid_transform(after)

# 1) 規則法：農田被遮掉，只剩 3 塊
mask = P.rules_mask(ndvi_b, ndvi_a, nbr_b, nbr_a, lc)
rules = P.vectorize(mask, tf, {"ndvi_before": ndvi_b, "ndvi_after": ndvi_a})
print("規則法斑塊：", len(rules)); assert len(rules) == 3

# 2) 農田若不遮罩會出現假警報（驗證遮罩有效）
no_lc = P.vectorize(P.rules_mask(ndvi_b, ndvi_a, nbr_b, nbr_a, np.full((H, W), 10)), tf, {"ndvi_before": ndvi_b})
assert len(no_lc) == 4

# 3) ML：訓練 + 預測 + 向量化
X = ml.feature_stack(before, after, lc)
tc = np.full((H, W), 80, "uint8")
cfg = {"tc_min": 30, "block_px": 50, "val_frac": 0.4, "neg_ratio": 10, "pos_cap": 100000, "seed": 1}
# 為了讓驗證集有足夠正樣本，加一些散布的損失像素
for r0, c0 in [(10, 340), (350, 350), (150, 20), (280, 200)]:
    ndvi_a[r0:r0 + 12, c0:c0 + 12] = 0.15; lossyear[r0:r0 + 12, c0:c0 + 12] = 23
after["ndvi"] = (("y", "x"), ndvi_a); after["nbr"] = (("y", "x"), ndvi_a * 0.9)
X = ml.feature_stack(before, after, lc)
model, thr, pix, imp = ml.train_eval(X, lossyear, tc, [23, 24], np.isin(lc, [10, 20]), cfg=cfg)
print("pixel metrics:", pix); assert pix["n_pos_train"] > 100
proba = ml.predict(model, X, np.isin(lc, [10, 20]))
mlg = P.vectorize((proba >= thr) & np.isin(lc, [10, 20]), tf, {"ndvi_before": ndvi_b, "prob": proba})
print("ML 斑塊：", len(mlg)); assert len(mlg) >= 3
P.mark_overlap(mlg, rules)

# 4) 人工標籤 + precision + 閘門
rules = P.vectorize(P.rules_mask(ndvi_b, ndvi_a, nbr_b, ndvi_a * 0.9, lc), tf, {"ndvi_before": ndvi_b, "ndvi_after": ndvi_a})
lab = pd.DataFrame({"lon": mlg.lon, "lat": mlg.lat, "label": 1})
hm = P.precision(mlg, lab); hr = P.precision(rules, lab)
print("ML 人工 precision:", hm, "規則:", hr); assert hm["precision"] == 1.0 and hm["matched"] == len(mlg)
g = P.gate(hr, hm, len(rules), len(mlg), pix)
print("gate:", g)
g2 = P.gate(hr, {"labeled": 5, "matched": 5, "precision": 1.0}, len(rules), len(mlg), pix)
assert not g2["passed"] and any("標籤不足" in r for r in g2["reasons"])
g3 = P.gate({"precision": 0.9}, {"labeled": 30, "matched": 30, "precision": 0.6}, 10, 10, pix)
assert not g3["passed"]

# 5) 工具
assert ml.hansen_tile(140.39, 43.09) == "50N_140E"
assert fingerprint({1: ["a", "b"]}) == fingerprint({1: ["b", "a"]})
print("ALL TESTS PASSED")

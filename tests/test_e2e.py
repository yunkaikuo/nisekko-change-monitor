"""端到端測試：以合成資料模擬 STAC/Hansen，跑完 pipeline.main + monitor.py。
執行：python tests/test_e2e.py"""
import json
import os
import runpy
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import xarray as xr

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))
import ml
import pipeline as P

rng = np.random.default_rng(0)
H = W = 400
y = 4_000_000 - np.arange(H) * 20.0
x = 400_000 + np.arange(W) * 20.0
ndvi_b = rng.normal(0.8, 0.03, (H, W)).astype("float32")
ndvi_a = ndvi_b.copy()
lossyear = np.zeros((H, W), "uint8")
for r in range(20, 380, 60):
    for c in range(20, 380, 60):
        ndvi_a[r:r + 12, c:c + 12] = 0.15
        lossyear[r:r + 12, c:c + 12] = 23
lc = np.full((H, W), 10, "uint8")
tc = np.full((H, W), 80, "uint8")
mk = lambda n: xr.Dataset({"ndvi": (("y", "x"), n), "nbr": (("y", "x"), n * 0.9)}, coords={"y": y, "x": x})
before, after = mk(ndvi_b), mk(ndvi_a)
stats = lambda: {"scenes": 20, "dates": 13, "item_ids": ["a", "b"], "cloud_mean": 10.0, "valid_ratio": 0.95}

P.Client = SimpleNamespace(open=lambda *a, **k: None)
P.configure_rio = lambda **k: None
P.composite = lambda cat, year: ((before if year == 2022 else after), stats())
P.landcover = lambda cat: (lc, ["wc1"])
ml.read_hansen = lambda layer, tf, shape: lossyear if layer == "lossyear" else tc
_orig = ml.train_eval
ml.train_eval = lambda *a, **k: _orig(*a, cfg={"tc_min": 30, "block_px": 50, "val_frac": 0.3,
                                               "neg_ratio": 10, "pos_cap": 100000, "seed": 1}, **k)

work = Path(tempfile.mkdtemp())
os.chdir(work)
(work / "prev").mkdir()
P.OUT, P.ART = Path("web/data"), Path("artifacts")
sys.argv = ["pipeline.py", "--base", "2022", "--current", "2026"]
P.main()
for f in ["changes_rules.geojson", "changes_ml.geojson", "manifest.json", "metrics.json", "summary.json"]:
    assert (work / "web/data" / f).exists(), f
assert (work / "mlflow.db").exists(), "MLflow SQLite 紀錄未產生"
m = json.loads((work / "web/data/metrics.json").read_text())
assert m["gate"]["passed"] is False and m["primary"] == "rules"   # 無標籤 -> 閘門不通過

# 補標籤後重跑：閘門應通過，ML 成為預設圖層
import pandas as pd
g = json.loads((work / "web/data/changes_ml.geojson").read_text())
pts = [(f["properties"]["lon"], f["properties"]["lat"]) for f in g["features"]]
Path("validation").mkdir(exist_ok=True)
pd.DataFrame({"lon": [p[0] for p in pts], "lat": [p[1] for p in pts], "label": 1}).to_csv("validation/labels.csv", index=False)
P.main()
m2 = json.loads((work / "web/data/metrics.json").read_text())
print("有標籤後的閘門:", m2["gate"])
assert m2["gate"]["passed"] is True and m2["primary"] == "ml"
Path("validation/labels.csv").unlink()
P.main()   # 還原為無標籤狀態，供 monitor 測試

# monitor
sys.argv = ["monitor.py"]
runpy.run_path(str(SRC / "monitor.py"), run_name="__main__")
assert (work / "web/data/history.json").exists() and (work / "alerts.md").exists()
print("E2E PASSED")

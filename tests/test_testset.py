import subprocess, sys, tempfile, os
from pathlib import Path
import geopandas as gpd, numpy as np, pandas as pd
from shapely.geometry import box
SRC = Path(__file__).resolve().parent.parent / "src"
d = Path(tempfile.mkdtemp()); os.chdir(d)
def patches(offsets):
    return gpd.GeoDataFrame({"id": range(len(offsets))},
        geometry=[box(140.5 + i*0.01, 42.8, 140.5 + i*0.01 + 0.002, 42.802) for i in offsets], crs=4326)
patches(range(0, 60)).to_file("ml.geojson", driver="GeoJSON")                    # ML：0..59
patches(list(range(40, 60)) + list(range(100, 130))).to_file("rules.geojson", driver="GeoJSON")  # 規則法：40..59 與 100..129
dev = pd.DataFrame({"lon": [140.5 + i*0.01 + 0.001 for i in range(10)], "lat": 42.801, "label": 1}); dev.to_csv("dev.csv", index=False)
run = lambda *a: subprocess.run([sys.executable, str(SRC/"testset.py"), *a], capture_output=True, text=True)
r = run("sample", "--ml", "ml.geojson", "--rules", "rules.geojson", "--dev", "dev.csv", "--n", "30", "--seed", "7", "--out", "t.csv")
print(r.stdout, r.stderr[-500:]); assert r.returncode == 0
t = pd.read_csv("t.csv"); assert len(t) == 30 and list(t.columns) == ["lon", "lat", "label"]
t2 = pd.read_csv("t.csv"); assert not ((t.lon < 140.6) & (t.lon > 140.5)).any(), "不應抽到已被開發標籤涵蓋的斑塊"
# 模擬人工標註：ML 範圍內(lon<141.1) 全標 1，規則法獨有(lon>=141.5)標 0，另留 3 筆空白
t["label"] = np.where(t.lon < 141.09, 1, 0).astype(float); t.loc[:2, "label"] = np.nan
t.to_csv("test_labels.csv", index=False)
r = run("eval", "--ml", "ml.geojson", "--rules", "rules.geojson", "--labels", "test_labels.csv")
print(r.stdout[:900], r.stderr[-500:]); assert r.returncode == 0 and '"precision"' in r.stdout
print("TESTSET OK")

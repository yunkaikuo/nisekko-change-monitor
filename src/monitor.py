"""監控：與門檻及上一次結果比較；有異常寫 alerts.md（由 workflow 開 Issue）。"""
import json
from pathlib import Path

M = Path("web/data/metrics.json")


def load(p, default):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


cur = load(M, None)
if cur is None:
    raise SystemExit("找不到 metrics.json")
prev = load("prev/metrics.json", None)
hist = load("prev/history.json", [])
if not isinstance(hist, list):
    hist = []

alerts = []
vr = min(v for v in cur["valid_ratio"].values() if v is not None)
if vr < 0.7:
    alerts.append(f"有效像素比例偏低（{vr}），雲／雪遮罩後可用資料不足")
if min(cur["dates"].values()) < 5:
    alerts.append(f"可用觀測日過少（{cur['dates']}），中位數合成不穩定")

same = prev and prev.get("years") == cur["years"]
if same and prev.get("patches"):
    ratio = cur["patches"] / prev["patches"]
    if ratio > 2 or ratio < 0.5:
        alerts.append(f"斑塊數與上次相比變動過大：{prev['patches']} -> {cur['patches']}")
if same:  # 模型漂移：驗證 AP 明顯下降
    ap_prev = ((prev.get("ml") or {}).get("pixel") or {}).get("ap")
    ap_cur = ((cur.get("ml") or {}).get("pixel") or {}).get("ap")
    if ap_prev is not None and ap_cur is not None and ap_cur < ap_prev - 0.1:
        alerts.append(f"模型驗證 AP 下降：{ap_prev} -> {ap_cur}")

v = cur.get("validation")
if v and v.get("precision") is not None and v["labeled"] >= 10 and v["precision"] < 0.7:
    alerts.append(f"預設圖層抽樣 precision 低於 0.7（{v['precision']}，n={v['matched']}）")

g = cur.get("gate") or {}
if g and not g.get("passed"):
    alerts.append("ML 未通過品質閘門，地圖預設使用規則法：" + "；".join(g.get("reasons", [])))

cur["alerts"] = alerts
M.write_text(json.dumps(cur, ensure_ascii=False, indent=2))

hist.append({
    "run_at": cur["run_at"], "fingerprint": cur["fingerprint"], "years": cur["years"],
    "pipeline_version": cur["pipeline_version"], "primary": cur.get("primary"),
    "gate_passed": g.get("passed"),
    "rules": {k: (cur.get("rules") or {}).get(k) for k in ("patches", "total_area_ha", "validation")},
    "ml": {"patches": (cur.get("ml") or {}).get("patches"),
           "total_area_ha": (cur.get("ml") or {}).get("total_area_ha"),
           "validation": (cur.get("ml") or {}).get("validation"),
           "pixel": (cur.get("ml") or {}).get("pixel")},
    "alerts": len(alerts)})
Path("web/data/history.json").write_text(json.dumps(hist[-60:], ensure_ascii=False, indent=2))

if alerts:
    Path("alerts.md").write_text(
        "## 管線監控警示\n\n" + "\n".join(f"- {x}" for x in alerts) +
        f"\n\n- 執行時間：{cur['run_at']}\n- 指紋：`{cur['fingerprint']}`\n")
    print("ALERTS:", alerts)
else:
    print("無警示")

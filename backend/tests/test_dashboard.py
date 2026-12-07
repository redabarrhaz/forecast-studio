from frontend.dashboard import headline_scores,forecast_export
import pandas as pd

def test_headline_precision_floor():
    m,h=headline_scores([100],[200]);assert h["Precision %"]==0

def test_forecast_export_columns():
    d=pd.DataFrame([{"timestamp":"2025-01-01","target":"calls","prediction":2,"q10":1,"q90":3,"closed":False,"day_type":"","adjustment":1}])
    e=forecast_export(d)
    assert list(e.columns)==["timestamp","target","prediction","min prediction","max prediction","closed","day type","holiday adjustment"]

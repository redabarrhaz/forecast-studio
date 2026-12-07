from backend.core import evaluate

def test_zero_volume_wape_is_none():
    r=evaluate([0,0],[1,1]);assert r["WAPE %"] is None

def test_empty_evaluate():
    r=evaluate([float('nan')],[3]);assert r["observations"]==0
    assert all(r[k] is None for k in ("MAE","RMSE","WAPE %","Bias"))

import pandas as pd, numpy as np, pytest
from backend.core import *

def test_missing_slots_and_closed_validation():
    cal=Calendar(weekdays=(0,1,2,3,4),open_hour=8,close_hour=12)
    idx=pd.date_range("2025-01-06 08:00",periods=9,freq="h",tz="UTC")
    df=pd.DataFrame({"calls":[1]*4+[0]*5},index=idx)
    prep,q=build_history(df.reset_index(),idx,["calls"],"1h",cal)
    assert len(prep) == 4
    assert prep["calls"].notna().sum() == 4

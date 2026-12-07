from pathlib import Path
import numpy as np, pandas as pd
import holidays

rng=np.random.default_rng(7)
idx=pd.date_range("2024-01-01","2025-12-31",freq="h",tz="Europe/Paris")
idx=idx[(idx.weekday<5)&(idx.hour>=8)&(idx.hour<19)]
hs=holidays.country_holidays("FR",years=range(2024,2026))
calls=[];handle=[]
for ts in idx:
    d=pd.Timestamp(ts).tz_localize(None).normalize()
    base=120+18*(ts.hour-8)+12*np.sin(2*np.pi*(ts.hour-8)/11)+rng.normal(0,8)
    factor=1.0
    if d in hs:
        factor=0
    else:
        prev=d-pd.Timedelta(days=1);nxt=d+pd.Timedelta(days=1)
        if prev in hs or nxt in hs:
            factor=0.55 if prev in hs and nxt.weekday()<5 else (0.88 if nxt in hs else 1.35)
    calls.append(base*factor if factor else 0)
    handle.append(5.5*(calls[-1]+rng.normal(0,2)) if calls[-1] else 0)
frame=pd.DataFrame({"timestamp":idx,"calls":np.maximum(calls,0),"handle_minutes":np.maximum(handle,0)})
Path("data").mkdir(exist_ok=True);frame.to_csv("data/hourly_test.csv",index=False)
print("Created data/hourly_test.csv")

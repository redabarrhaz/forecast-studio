from pathlib import Path
import numpy as np, pandas as pd

rng=np.random.default_rng(42)
idx=pd.date_range("2025-01-01",periods=14*48,freq="30min",tz="UTC")
daily=np.asarray(5*np.sin(2*np.pi*(np.asarray(idx.hour)*60+np.asarray(idx.minute))/1440),dtype=float)
trend=np.arange(len(idx))/len(idx)*8
calls=np.asarray(20+trend+daily+rng.normal(0,1.5,len(idx)),dtype=float)
handling=np.asarray(180+40*np.sin(2*np.pi*(np.asarray(idx.hour)*60+np.asarray(idx.minute))/1440)+rng.normal(0,10,len(idx)),dtype=float)
calls=calls.clip(0)
handling=handling.clip(0)
calls[np.array([200,201,612])]=np.nan
frame=pd.DataFrame({"timestamp":idx,"calls":calls,"handling_seconds":handling})
Path("data").mkdir(exist_ok=True);frame.to_csv("data/demo.csv",index=False)
print("Created data/demo.csv")

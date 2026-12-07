import argparse
from pathlib import Path
import numpy as np, pandas as np_pd, pandas as pd

p=argparse.ArgumentParser();p.add_argument("--clean",action="store_true");a=p.parse_args()
idx=pd.date_range("2022-01-03","2025-12-31",freq="B",tz="UTC")
rng=np.random.default_rng(123)
t=np.arange(len(idx));base=8000+18*t+800*np.sin(2*np.pi*t/260)
noise=0.05 if a.clean else 0.16
noisev=rng.normal(0,noise,len(idx));month=((idx.day<=3)|(idx.day>=28)).astype(float)*0.12
calls=base*(1+noisev+month)
frame=pd.DataFrame({"timestamp":idx,"calls":calls.clip(0),"revenue_eur":(calls*38).clip(0)})
Path("data").mkdir(exist_ok=True)
name="data/clean_test.csv" if a.clean else "data/stress_test.csv"
frame.to_csv(name,index=False)
print(f"Created {name}")

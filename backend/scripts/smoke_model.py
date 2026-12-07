import os
import numpy as np
from backend.model import LocalTimesFM

path=os.getenv("TIMESFM_MODEL_PATH","/models/google--timesfm-3.0-pytorch")
device=os.getenv("TIMESFM_DEVICE","cpu")
model=LocalTimesFM(path,device)
t=np.arange(128,dtype=np.float32)
context=10+np.sin(2*np.pi*t/24)
point,q10,q90=model.predict(context,12,nonnegative=True)
assert point.shape==(12,) and q10.shape==(12,) and q90.shape==(12,)
assert np.isfinite(point).all() and np.isfinite(q10).all() and np.isfinite(q90).all()
print("Local TimesFM inference passed.")

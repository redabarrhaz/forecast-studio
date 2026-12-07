import numpy as np, pandas as pd
from backend.forecasting import *

class Fake:
    max_context=64
    def predict(self,context,horizon,nonnegative):
        x=np.asarray(context,float)
        p=np.repeat(x[-1],horizon)
        return p,np.maximum(p-1,0),p+1

def test_capacity_and_checked_prediction():
    assert model_context_capacity(Fake())==64
    p,q1,q9=checked_prediction(Fake(),np.ones(16),3,True)
    assert p.shape==(3,) and q1.shape==(3,) and q9.shape==(3,)

def test_fallback_without_model_call():
    class NoCall(Fake):
        def predict(self,*a,**k):raise AssertionError("must not call model")
    s=pd.Series(np.arange(20,dtype=float))
    r=select_context(s,NoCall(),2,True,candidate_policies(20,64))
    assert r.status=="fallback"

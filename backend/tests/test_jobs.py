from pathlib import Path
import pandas as pd
from backend.jobs import save_job,list_jobs,load_job,delete_job
from backend.setups import save_setup,find_setup

def test_job_round_trip(tmp_path):
    result={"history":pd.DataFrame({"timestamp":["2025-01-01"],"calls":[2]}),"prepared":pd.DataFrame({"timestamp":["2025-01-01"],"calls":[2]}),"quality":pd.DataFrame(),"test":pd.DataFrame(),"future":pd.DataFrame(),"metrics":{},"selection_summary":pd.DataFrame(),"selection_candidates":pd.DataFrame(),"validation_folds":pd.DataFrame(),"day_effects":pd.DataFrame()}
    jid=save_job(tmp_path,result,{"filename":"a.csv","targets":["calls"]})
    assert load_job(tmp_path,jid)["meta"]["id"]==jid
    assert list_jobs(tmp_path)[0]["id"]==jid

def test_setup_hash(tmp_path):
    p=save_setup(tmp_path,"a.csv",["timestamp","calls"],{"time_column":"timestamp","targets":["calls"]})
    assert p.parent==tmp_path
    assert len(p.stem)==24
    assert find_setup(tmp_path,"a.csv",["timestamp","calls"]) is not None

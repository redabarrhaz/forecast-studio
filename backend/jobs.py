from pathlib import Path
import re, json, shutil, zipfile, hashlib
from datetime import datetime, timezone
import pandas as pd

MAX_JOBS=500
ID_RE=re.compile(r"^\d{8}-\d{6}-[0-9a-f]{6}$")
TABLES=("history","prepared","quality","test","future","metrics","selection_summary","selection_candidates","validation_folds","day_effects")

def _validate_id(job_id):
    if not isinstance(job_id,str) or not ID_RE.match(job_id):raise ValueError("Invalid job ID")
    return job_id

def _atomic_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name("."+path.name+".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,default=str),encoding="utf-8")
    tmp.replace(path)

def save_job(directory,result,meta):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    now=datetime.now(timezone.utc)
    job_id=now.strftime("%Y%m%d-%H%M%S-")+hashlib.sha1(str(now.timestamp()).encode()).hexdigest()[:6]
    root=directory/f".{job_id}.tmp";root.mkdir(parents=True,exist_ok=True)
    try:
        for name in TABLES:
            obj=result.get(name)
            if name=="metrics":
                pd.DataFrame(obj).to_parquet(root/f"{name}.parquet",index=False)
            elif isinstance(obj,pd.DataFrame):obj.to_parquet(root/f"{name}.parquet",index=True)
            else:pd.DataFrame([obj] if isinstance(obj,(dict,str)) else obj or []).to_parquet(root/f"{name}.parquet",index=False)
        closed=result.get("closed")
        if isinstance(closed,pd.DataFrame):closed.to_parquet(root/"closed.parquet",index=True)
        elif closed is not None:pd.Series(closed).to_frame("closed").to_parquet(root/"closed.parquet",index=True)
        else:pd.DataFrame(columns=["closed"]).to_parquet(root/"closed.parquet",index=False)
        _atomic_json(root/"job.json",{**meta,"id":job_id,"created_at":now.isoformat()})
        root.replace(directory/job_id)
    finally:
        if root.exists():shutil.rmtree(root)
    return job_id

def list_jobs(directory):
    directory=Path(directory)
    if not directory.exists():return []
    jobs=[]
    for p in directory.iterdir():
        if not p.is_dir() or not ID_RE.match(p.name):continue
        try:
            meta=json.loads((p/"job.json").read_text(encoding="utf-8"));jobs.append(meta)
        except Exception:continue
    jobs.sort(key=lambda m:m.get("created_at",""),reverse=True)
    return jobs[:MAX_JOBS]

def load_job(directory,job_id):
    job_id=_validate_id(job_id);root=Path(directory)/job_id
    if not root.is_dir():raise ValueError("Saved job not found")
    meta=json.loads((root/"job.json").read_text(encoding="utf-8"));tables={}
    for name in TABLES:
        path=root/f"{name}.parquet"
        tables[name]=pd.read_parquet(path) if path.exists() else pd.DataFrame()
    cp=root/"closed.parquet";closed=pd.read_parquet(cp) if cp.exists() else pd.DataFrame()
    return {"meta":meta,"tables":tables,"closed":closed}

def delete_job(directory,job_id):
    job_id=_validate_id(job_id);root=Path(directory)/job_id
    if root.is_dir():shutil.rmtree(root)

def job_archive(directory,job_id):
    job_id=_validate_id(job_id);root=Path(directory)/job_id
    if not root.is_dir():raise ValueError("Saved job not found")
    target=Path(directory)/f"forecast-{job_id}.zip"
    with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED) as z:
        for p in root.iterdir():
            z.write(p,p.name)
    return target

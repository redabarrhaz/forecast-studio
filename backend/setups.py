from pathlib import Path
import hashlib,json
from datetime import datetime,timezone

def _name(filename):
    return hashlib.sha256(str(filename).encode("utf-8")).hexdigest()[:24]+".json"

def save_setup(directory,filename,columns,values):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    path=directory/_name(filename)
    data={"filename":filename,"columns":list(columns),"saved_at":datetime.now(timezone.utc).isoformat(),"values":values}
    tmp=path.with_name("."+path.name+".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,default=str),encoding="utf-8");tmp.replace(path)
    return path

def delete_setup(directory,filename):
    path=Path(directory)/_name(filename)
    if path.exists():path.unlink()

def fits(setup,columns):
    cols=set(columns);time_col=setup.get("values",{}).get("time_column")
    targets=list(setup.get("values",{}).get("targets",[]))
    return bool(time_col in cols) and all(t in cols for t in targets)

def find_setup(directory,filename,columns=None):
    directory=Path(directory)
    exact=directory/_name(filename)
    if exact.exists():
        data=json.loads(exact.read_text(encoding="utf-8"));
        if columns is None or set(data.get("columns",[]))==set(columns):return data
    matches=[]
    if directory.exists():
        for p in directory.glob("*.json"):
            try:
                d=json.loads(p.read_text(encoding="utf-8"))
                if columns is not None and fits(d,columns):matches.append(d)
            except Exception:continue
    if matches:return max(matches,key=lambda d:d.get("saved_at",""))
    return None

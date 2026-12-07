import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend.service import app_config, inspect_data, prepare_history, run_forecast
from backend.jobs import (
    delete_job,
    job_archive,
    list_jobs,
    load_job,
)
from backend.setups import delete_setup, find_setup, save_setup


SETUPS_DIR = os.environ.get("SETUPS_DIR", "/app/data/setups")
JOBS_DIR = os.environ.get("JOBS_DIR", "/app/data/jobs")

app = FastAPI(title="Forecast Studio API", version="1.0.0")


class ForecastRequest(BaseModel):
    filename: str
    signature: str
    history: list[dict]
    prepared: list[dict]
    quality: list[dict]
    settings: dict
    frequency: str
    horizon: int
    configuration: dict


class PreparationRequest(BaseModel):
    data: list[dict]
    time_column: str
    targets: list[str]
    date_format: str
    timezone: str
    frequency: str
    calendar: dict
    settings: dict


class InspectionRequest(BaseModel):
    data: list[dict]
    time_column: str
    timezone: str
    date_format: str


class SetupRequest(BaseModel):
    filename: str
    columns: list[str]
    values: dict


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/config")
def get_config():
    return app_config()


@app.post("/api/inspection")
def inspect_uploaded_data(request: InspectionRequest):
    try:
        return inspect_data(request)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/forecasts")
def create_forecast(request: ForecastRequest):
    try:
        return run_forecast(request)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/preparations")
def create_preparation(request: PreparationRequest):
    try:
        return prepare_history(request)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/jobs")
def get_jobs():
    try:
        return list_jobs(JOBS_DIR)
    except OSError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    try:
        job = load_job(JOBS_DIR, job_id)
        return {
            "meta": job["meta"],
            "tables": {
                name: frame.to_json(orient="split", date_format="iso", default_handler=str)
                for name, frame in job["tables"].items()
            },
            "closed": job["closed"].to_json(
                orient="split", date_format="iso", default_handler=str
            ),
        }
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/jobs/{job_id}/archive")
def get_job_archive(job_id: str):
    try:
        archive = job_archive(JOBS_DIR, job_id)
        return FileResponse(
            archive,
            media_type="application/zip",
            filename=Path(archive).name,
        )
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.delete("/api/jobs/{job_id}")
def remove_job(job_id: str):
    try:
        delete_job(JOBS_DIR, job_id)
        return {"deleted": True}
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/setups")
def get_setup(
    filename: str = Query(...),
    columns: str | None = Query(default=None),
):
    try:
        selected_columns = json.loads(columns) if columns is not None else None
        return find_setup(SETUPS_DIR, filename, selected_columns)
    except OSError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/setups")
def put_setup(request: SetupRequest):
    try:
        path = save_setup(
            SETUPS_DIR, request.filename, request.columns, request.values
        )
        return {"saved": True, "path": path.name}
    except OSError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/setups")
def remove_setup(filename: str = Query(...)):
    try:
        delete_setup(SETUPS_DIR, filename)
        return {"deleted": True}
    except OSError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

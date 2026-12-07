# Forecast Studio

Local offline contact-centre forecasting with Google TimesFM 3.0 on CPU.

The application is split into a Streamlit frontend and a FastAPI backend. The
frontend keeps the existing setup and results experience; forecasting, model
loading, saved runs, and saved setups are handled by the backend API. Forecast
logic, domain modules, utility scripts, and tests live in `backend/`. The
frontend depends on it only through the HTTP API.

## Prerequisites
- Docker Desktop with Compose
- A host copy of the TimesFM 3.0 checkpoint:
  `models/google--timesfm-3.0-pytorch/`
  containing `config.json` and `*.safetensors`.
- Set `TIMESFM_HOST_PATH` in `.env` if the model is mounted elsewhere.

## Download the model
```powershell
python -m pip install -r requirements.txt
python backend/scripts/download_timesfm.py
```

The script downloads `google/timesfm-3.0-pytorch` to `models/google--timesfm-3.0-pytorch/`.
For a gated or private repository, set `$env:HF_TOKEN = "<token>"` before running it.
Use `python backend/scripts/download_timesfm.py --help` for custom destination and revision options.

## Run
```powershell
docker compose up --build
```
Open http://localhost:8601.

The backend API is available at http://localhost:8000, with interactive
documentation at http://localhost:8000/docs.

## Tests
```powershell
docker compose run --rm backend python -m pytest -q -p no:cacheprovider backend/tests
```

## Model smoke test
```powershell
docker compose run --rm backend python backend/scripts/smoke_model.py
```

## Samples
```powershell
docker compose run --rm backend python backend/scripts/make_demo.py
docker compose run --rm backend python backend/scripts/make_hourly_test.py
docker compose run --rm backend python backend/scripts/make_stress_test.py
docker compose run --rm backend python backend/scripts/make_stress_test.py --clean
```

## Environment
- `APP_ENV` UI environment label
- `BACKEND_URL` API base URL used by the Streamlit frontend
- `TIMESFM_DEVICE` defaults to `cpu`
- `TIMESFM_MODEL_PATH` model mount path
- `TIMESFM_HOST_PATH` host model directory
- `SETUPS_DIR` setup JSON directory
- `JOBS_DIR` saved forecast directory

## Troubleshooting
- Ensure the model files exist in the mounted checkpoint directory.
- If Docker cannot bind the model directory, update `TIMESFM_HOST_PATH` in `.env`.
- Upload CSVs with a real text encoding and an explicit, regular timestamp interval.
- Closed or operating-slot data must contain zero for nonnegative targets and may be empty for continuous targets.

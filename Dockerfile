FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HOME=/tmp/huggingface STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6,<3"
COPY requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt
COPY frontend /app/frontend
COPY frontend/.streamlit /app/.streamlit
COPY backend /app/backend
RUN groupadd -g 10001 appgroup && useradd -m -u 10001 -g appgroup appuser && mkdir -p /app/data && chown -R appuser:appgroup /app/data
USER appuser
EXPOSE 8000 8501
CMD ["uvicorn", "backend.main:app", "--host=0.0.0.0", "--port=8000"]

FROM python:3.13-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    APP_ENV=production \
    API_HOST=0.0.0.0 \
    API_PORT=8000

WORKDIR /app

RUN apt-get update && apt-get install --no-install-recommends -y build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src

RUN python -m pip install --upgrade pip && python -m pip install --no-cache-dir .

COPY Data_Ingestion ./Data_Ingestion
COPY data ./data

RUN mkdir -p /app/data/chroma /app/data/raw /app/data/processed

EXPOSE 8000 8501

CMD ["python", "-m", "devquery_ai"]

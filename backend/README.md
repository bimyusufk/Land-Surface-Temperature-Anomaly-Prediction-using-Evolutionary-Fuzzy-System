# Backend API

FastAPI backend that serves numerical outputs for the Kamojang LST project. Modelling is limited to Random Forest and EFS.

## What it exposes

- EDA summary
- Preprocessing summary
- Modeling metrics for H1, H3, and H7 using Random Forest and EFS only
- Anomaly detection summary
- Combined dashboard payload for the frontend

## Run locally

```bash
uvicorn backend.main:app --reload
```

## Main endpoints

- `GET /health`
- `GET /api/v1/eda/summary`
- `GET /api/v1/preprocessing/summary`
- `GET /api/v1/dataset/info`
- `GET /api/v1/timeseries/history?window=150`
- `GET /api/v1/anomalies/summary`
- `GET /api/v1/modeling/metrics?horizon=H1`
- `GET /api/v1/modeling/best?horizon=H1`
- `GET /api/v1/modeling/compare`
- `GET /api/v1/realtime/predictions`
- `GET /api/v1/dashboard/summary`

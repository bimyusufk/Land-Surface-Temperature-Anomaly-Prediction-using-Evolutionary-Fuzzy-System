from __future__ import annotations

from typing import Literal
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.services import (
    anomaly_summary,
    compare_horizons,
    dataset_info,
    dashboard_summary,
    eda_summary,
    evaluate_horizon_cached,
    get_adapter,
    history_window,
    preprocessing_summary,
    realtime_predictions,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = PROJECT_ROOT / 'frontend' / 'dist'
if not FRONTEND_DIR.exists():
    FRONTEND_DIR = PROJECT_ROOT / 'frontend'

app = FastAPI(
    title='LST Kamojang API',
    version='0.1.0',
    description='Numerical API for EDA, preprocessing, anomaly detection, and modelling on Kamojang LST data.',
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        'http://localhost:5173',
        'http://127.0.0.1:5173',
        'http://localhost:3000',
        'http://127.0.0.1:3000',
    ],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)

if FRONTEND_DIR.exists():
    assets_dir = FRONTEND_DIR / 'assets'
    if assets_dir.exists():
        app.mount('/assets', StaticFiles(directory=assets_dir), name='assets')
    else:
        app.mount('/frontend', StaticFiles(directory=FRONTEND_DIR), name='frontend')


@app.on_event('startup')
def startup_event() -> None:
    get_adapter()


@app.get('/')
def root() -> FileResponse:
    index_path = FRONTEND_DIR / 'index.html'
    if not index_path.exists():
        raise HTTPException(status_code=404, detail='Frontend not found')
    return FileResponse(index_path)


@app.get('/health')
def health() -> dict:
    return {
        'status': 'ok',
        'raw_table_ready': get_adapter().table_exists('raw_observations'),
        'processed_table_ready': get_adapter().table_exists('processed_observations'),
    }


@app.get('/api/v1/eda/summary')
def get_eda_summary() -> dict:
    return eda_summary()


@app.get('/api/v1/preprocessing/summary')
def get_preprocessing_summary() -> dict:
    return preprocessing_summary()


@app.get('/api/v1/dataset/info')
def get_dataset_info() -> dict:
    return dataset_info()


@app.get('/api/v1/timeseries/history')
def get_history_window(window: int = 180) -> dict:
    return history_window(window)


@app.get('/api/v1/anomalies/summary')
def get_anomaly_summary() -> dict:
    return anomaly_summary()


@app.get('/api/v1/modeling/metrics')
def get_modeling_metrics(horizon: Literal['H1', 'H3', 'H7'] = 'H1') -> dict:
    return evaluate_horizon_cached(horizon)


@app.get('/api/v1/modeling/best')
def get_best_model(horizon: Literal['H1', 'H3', 'H7'] = 'H1') -> dict:
    result = evaluate_horizon_cached(horizon)
    return {
        'horizon': horizon,
        'best_model': result['best_model'],
        'best_metrics': result['best_metrics'],
        'samples': result['samples'],
    }


@app.get('/api/v1/modeling/compare')
def get_modeling_compare() -> dict:
    return compare_horizons()


@app.get('/api/v1/realtime/predictions')
def get_realtime_predictions() -> dict:
    return realtime_predictions()


@app.get('/api/v1/dashboard/summary')
def get_dashboard_summary() -> dict:
    return dashboard_summary()


@app.get('/{full_path:path}')
def spa_fallback(full_path: str) -> FileResponse:
    if full_path.startswith('api/') or full_path.startswith('frontend/') or full_path == 'health':
        raise HTTPException(status_code=404, detail='Not found')

    index_path = FRONTEND_DIR / 'index.html'
    if not index_path.exists():
        raise HTTPException(status_code=404, detail='Frontend not found')
    return FileResponse(index_path)

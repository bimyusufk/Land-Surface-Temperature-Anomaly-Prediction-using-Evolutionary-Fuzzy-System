from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neighbors import LocalOutlierFactor

from database.adapter import SQLiteAdapter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_CSV_PATH = PROJECT_ROOT / 'dataset' / 'LST-Kamojang-2010-2026-MOD11A1-061-results.csv'
PROCESSED_CSV_PATH = PROJECT_ROOT / 'lst_kamojang_preprocessed.csv'
SQLITE_PATH = PROJECT_ROOT / 'database' / 'sqlite' / 'kamojang.sqlite'

FEATURES = [
    'LST_Day_lag1',
    'LST_Day_lag7',
    'LST_Night_final',
    'DTD_final',
    'LST_Day_roll7',
    'LST_Day_roll30',
    'LST_Day_diff1',
    'Month',
    'DOY',
]

HORIZONS: dict[str, str] = {
    'H1': 'LST_Day_H1',
    'H3': 'LST_Day_H3',
    'H7': 'LST_Day_H7',
}

BASE_REGRESSORS = {
    'Random Forest': RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=5,
        random_state=42,
    ),
}

MODEL_ORDER = ['Random Forest', 'EFS']

EFS_CONFIGS = {
    'H1': {
        'fuzzy_features': ['LST_Day_lag1', 'DTD_final', 'LST_Day_roll7'],
        'max_rules': 12,
        'n_init_rules': 6,
        'learning_rate': 0.08,
        'activation_threshold': 0.25,
    },
    'H3': {
        'fuzzy_features': ['LST_Day_lag1', 'LST_Day_lag7', 'DTD_final', 'LST_Day_roll7'],
        'max_rules': 14,
        'n_init_rules': 7,
        'learning_rate': 0.07,
        'activation_threshold': 0.24,
    },
    'H7': {
        'fuzzy_features': ['LST_Day_lag7', 'LST_Day_roll30', 'DTD_final', 'DOY'],
        'max_rules': 16,
        'n_init_rules': 8,
        'learning_rate': 0.06,
        'activation_threshold': 0.22,
    },
}

class EvolvingFuzzySystem:
    def __init__(
        self,
        feature_names,
        fuzzy_features=None,
        max_rules=12,
        n_init_rules=6,
        learning_rate=0.08,
        activation_threshold=0.25,
    ):
        self.feature_names = list(feature_names)
        self.fuzzy_features = list(fuzzy_features) if fuzzy_features is not None else [
            'LST_Day_lag1',
            'DTD_final',
            'LST_Day_roll7',
        ]
        self.max_rules = max_rules
        self.n_init_rules = n_init_rules
        self.learning_rate = learning_rate
        self.activation_threshold = activation_threshold
        self.rules_ = []
        self.center_mean_ = None
        self.center_scale_ = None
        self.global_mean_ = None

    def _frame(self, X):
        return pd.DataFrame(X, columns=self.feature_names)

    def _standardize(self, frame):
        values = frame[self.fuzzy_features].astype(float).values
        if self.center_mean_ is None or self.center_scale_ is None:
            self.center_mean_ = values.mean(axis=0)
            self.center_scale_ = values.std(axis=0)
            self.center_scale_ = np.where(self.center_scale_ < 1e-6, 1.0, self.center_scale_)
        return (values - self.center_mean_) / self.center_scale_

    def _build_rule(self, center_vec, spread_vec, target, support=1):
        return {
            'center': np.array(center_vec, dtype=float),
            'spread': np.array(spread_vec, dtype=float),
            'consequent': float(target),
            'support': int(support),
        }

    def _activation(self, z_row, rule):
        spread = np.where(rule['spread'] < 0.35, 0.35, rule['spread'])
        z = (z_row - rule['center']) / spread
        return float(np.exp(-0.5 * np.sum(z ** 2)))

    def fit(self, X, y):
        frame = self._frame(X)
        self.global_mean_ = float(np.mean(y))
        self.rules_ = []
        self.center_mean_ = None
        self.center_scale_ = None
        z = self._standardize(frame)
        y = np.asarray(y, dtype=float)

        n_clusters = int(min(self.max_rules, max(4, min(self.n_init_rules, len(frame) // 80 or 1))))
        if len(frame) >= n_clusters:
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            labels = kmeans.fit_predict(z)
            for cluster_id in range(n_clusters):
                cluster_mask = labels == cluster_id
                if not np.any(cluster_mask):
                    continue
                cluster_y = y[cluster_mask]
                center = kmeans.cluster_centers_[cluster_id]
                spread = np.std(z[cluster_mask], axis=0)
                spread = np.where(spread < 0.35, 0.35, spread)
                self.rules_.append(self._build_rule(center, spread, np.mean(cluster_y), support=int(cluster_mask.sum())))
        else:
            center = np.mean(z, axis=0)
            spread = np.std(z, axis=0)
            spread = np.where(spread < 0.35, 0.35, spread)
            self.rules_.append(self._build_rule(center, spread, self.global_mean_, support=len(frame)))

        for idx, z_row in enumerate(z):
            target = float(y[idx])
            activations = np.array([self._activation(z_row, rule) for rule in self.rules_], dtype=float)
            best_idx = int(np.argmax(activations)) if len(activations) else 0
            best_activation = float(activations[best_idx]) if len(activations) else 0.0

            if best_activation < self.activation_threshold and len(self.rules_) < self.max_rules:
                spread = np.std(z, axis=0)
                spread = np.where(spread < 0.35, 0.35, spread)
                self.rules_.append(self._build_rule(z_row, spread, target, support=1))
                continue

            rule = self.rules_[best_idx]
            support = rule['support']
            influence = best_activation / (best_activation + 1.0)
            rule['consequent'] = (1 - self.learning_rate * influence) * rule['consequent'] + self.learning_rate * influence * target
            rule['center'] = (1 - self.learning_rate * influence) * rule['center'] + self.learning_rate * influence * z_row
            deviation = np.abs(z_row - rule['center'])
            rule['spread'] = np.maximum((1 - 0.02 * influence) * rule['spread'] + 0.02 * influence * deviation, 0.35)
            rule['support'] = support + 1

        return self

    def predict(self, X):
        frame = self._frame(X)
        z = (frame[self.fuzzy_features].astype(float).values - self.center_mean_) / self.center_scale_
        predictions = []
        for idx, _ in frame.iterrows():
            z_row = z[idx]
            if not self.rules_:
                predictions.append(self.global_mean_)
                continue

            activations = np.array([self._activation(z_row, rule) for rule in self.rules_], dtype=float)
            if np.allclose(activations.sum(), 0.0):
                predictions.append(self.global_mean_)
                continue

            consequents = np.array([rule['consequent'] for rule in self.rules_], dtype=float)
            predictions.append(float(np.dot(activations, consequents) / activations.sum()))

        return np.array(predictions, dtype=float)


@lru_cache(maxsize=1)
def get_adapter() -> SQLiteAdapter:
    adapter = SQLiteAdapter(
        SQLITE_PATH,
        raw_csv_path=RAW_CSV_PATH,
        processed_csv_path=PROCESSED_CSV_PATH,
    )
    adapter.ensure_database()
    return adapter


@lru_cache(maxsize=1)
def load_raw_frame() -> pd.DataFrame:
    frame = get_adapter().load_frame('raw_observations')
    if 'Date' in frame.columns:
        frame['Date'] = pd.to_datetime(frame['Date'], errors='coerce')
        frame = frame.sort_values('Date').reset_index(drop=True)
    return frame


@lru_cache(maxsize=1)
def load_processed_frame() -> pd.DataFrame:
    frame = get_adapter().load_frame('processed_observations')
    if 'Date' in frame.columns:
        frame['Date'] = pd.to_datetime(frame['Date'], errors='coerce')
        frame = frame.sort_values('Date').reset_index(drop=True)
    return frame


def _safe_date(value) -> str | None:
    if pd.isna(value):
        return None
    return pd.Timestamp(value).date().isoformat()


def _metrics(y_true, y_pred) -> dict:
    return {
        'MAE': float(mean_absolute_error(y_true, y_pred)),
        'RMSE': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'R2': float(r2_score(y_true, y_pred)),
        'MAPE': float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-8))) * 100),
    }


def _metrics_observed(y_true, y_pred, src_array) -> dict:
    mask = np.asarray(src_array) == 'observed'
    n_obs = int(mask.sum())
    if n_obs < 5:
        return {'MAE': None, 'RMSE': None, 'R2': None, 'MAPE': None, 'n_obs': n_obs}

    y_t = np.asarray(y_true)[mask]
    y_p = np.asarray(y_pred)[mask]
    metrics = _metrics(y_t, y_p)
    metrics['n_obs'] = n_obs
    return metrics


def eda_summary() -> dict:
    raw = load_raw_frame()
    processed = load_processed_frame()

    date_series = pd.to_datetime(raw['Date'], errors='coerce') if 'Date' in raw.columns else pd.Series(dtype='datetime64[ns]')
    qc_day_col = 'MOD11A1_061_QC_Day' if 'MOD11A1_061_QC_Day' in raw.columns else None
    qc_night_col = 'MOD11A1_061_QC_Night' if 'MOD11A1_061_QC_Night' in raw.columns else None

    return {
        'raw_records': int(len(raw)),
        'raw_date_min': _safe_date(date_series.min()) if not date_series.empty else None,
        'raw_date_max': _safe_date(date_series.max()) if not date_series.empty else None,
        'raw_unique_categories': int(raw['Category'].nunique()) if 'Category' in raw.columns else None,
        'raw_unique_tiles': int(raw['MODIS_Tile'].nunique()) if 'MODIS_Tile' in raw.columns else None,
        'raw_missing_day_values': int(raw['MOD11A1_061_LST_Day_1km'].isna().sum()) if 'MOD11A1_061_LST_Day_1km' in raw.columns else None,
        'raw_missing_night_values': int(raw['MOD11A1_061_LST_Night_1km'].isna().sum()) if 'MOD11A1_061_LST_Night_1km' in raw.columns else None,
        'raw_qc_day_non_null': int(raw[qc_day_col].notna().sum()) if qc_day_col else None,
        'raw_qc_night_non_null': int(raw[qc_night_col].notna().sum()) if qc_night_col else None,
        'processed_records': int(len(processed)),
        'processed_date_min': _safe_date(processed['Date'].min()) if 'Date' in processed.columns else None,
        'processed_date_max': _safe_date(processed['Date'].max()) if 'Date' in processed.columns else None,
        'observed_rows': int((processed['Day_source'] == 'observed').sum()) if 'Day_source' in processed.columns else None,
        'interpolated_rows': int((processed['Day_source'] != 'observed').sum()) if 'Day_source' in processed.columns else None,
    }


def eda_distributions() -> dict:
    frame = load_processed_frame()
    if frame.empty:
        return {'day': [], 'night': []}

    day_series = frame['LST_Day_final'].dropna().astype(float) if 'LST_Day_final' in frame.columns else pd.Series(dtype=float)
    night_series = frame['LST_Night_final'].dropna().astype(float) if 'LST_Night_final' in frame.columns else pd.Series(dtype=float)

    return {
        'day': {
            'min': float(day_series.min()) if not day_series.empty else None,
            'q1': float(day_series.quantile(0.25)) if not day_series.empty else None,
            'median': float(day_series.median()) if not day_series.empty else None,
            'q3': float(day_series.quantile(0.75)) if not day_series.empty else None,
            'max': float(day_series.max()) if not day_series.empty else None,
            'mean': float(day_series.mean()) if not day_series.empty else None,
            'std': float(day_series.std()) if not day_series.empty else None,
            'values': [float(v) for v in day_series.tolist()],
        },
        'night': {
            'min': float(night_series.min()) if not night_series.empty else None,
            'q1': float(night_series.quantile(0.25)) if not night_series.empty else None,
            'median': float(night_series.median()) if not night_series.empty else None,
            'q3': float(night_series.quantile(0.75)) if not night_series.empty else None,
            'max': float(night_series.max()) if not night_series.empty else None,
            'mean': float(night_series.mean()) if not night_series.empty else None,
            'std': float(night_series.std()) if not night_series.empty else None,
            'values': [float(v) for v in night_series.tolist()],
        },
    }


def eda_monthly_cloud_map() -> dict:
    frame = load_processed_frame()
    if frame.empty or 'Date' not in frame.columns:
        return {'years': [], 'months': [], 'heatmap': []}

    monthly = frame.copy()
    monthly['Date'] = pd.to_datetime(monthly['Date'], errors='coerce')
    monthly = monthly.dropna(subset=['Date'])
    monthly['year'] = monthly['Date'].dt.year
    monthly['month'] = monthly['Date'].dt.month

    if 'Day_source' in monthly.columns:
        monthly['cloud_ratio'] = np.where(monthly['Day_source'] == 'observed', 0.0, 1.0)
    else:
        monthly['cloud_ratio'] = 0.0

    grouped = monthly.groupby(['year', 'month'], as_index=False).agg(
        cloud_ratio=('cloud_ratio', 'mean'),
        observed_days=('cloud_ratio', lambda values: int((values == 0).sum())),
        interpolated_days=('cloud_ratio', lambda values: int((values == 1).sum())),
        total_days=('cloud_ratio', 'size'),
    )

    heatmap = []
    for year in sorted(grouped['year'].unique()):
        year_row = {'year': int(year), 'values': [None] * 12}
        year_data = grouped[grouped['year'] == year]
        for row in year_data.itertuples(index=False):
            year_row['values'][int(row.month) - 1] = {
                'cloud_ratio': float(row.cloud_ratio),
                'observed_days': int(row.observed_days),
                'interpolated_days': int(row.interpolated_days),
                'total_days': int(row.total_days),
            }
        heatmap.append(year_row)

    return {
        'years': [int(year) for year in sorted(grouped['year'].unique())],
        'months': ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'],
        'heatmap': heatmap,
    }


def eda_notebook_summary() -> dict:
    frame = load_processed_frame()
    if frame.empty or 'Date' not in frame.columns:
        return {
            'months': ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'],
            'monthly_valid': {'day': [], 'night': []},
            'monthly_boxplot': [],
            'distribution': eda_distributions(),
            'cloud_map': eda_monthly_cloud_map(),
            'dtd_scatter': {'points': [], 'mean': None, 'std': None, 'upper_2sigma': None, 'lower_2sigma': None},
        }

    notebook = frame.copy()
    notebook['Date'] = pd.to_datetime(notebook['Date'], errors='coerce')
    notebook = notebook.dropna(subset=['Date'])
    notebook['month'] = notebook['Date'].dt.month

    monthly_valid = notebook.groupby('month', as_index=False).agg(
        day_valid=('LST_Day_clean', lambda values: int(pd.Series(values).notna().sum())) if 'LST_Day_clean' in notebook.columns else ('Date', 'size'),
        night_valid=('LST_Night_clean', lambda values: int(pd.Series(values).notna().sum())) if 'LST_Night_clean' in notebook.columns else ('Date', 'size'),
        observed_days=('Day_source', lambda values: int((pd.Series(values) == 'observed').sum())) if 'Day_source' in notebook.columns else ('Date', 'size'),
        interpolated_days=('Day_source', lambda values: int((pd.Series(values) != 'observed').sum())) if 'Day_source' in notebook.columns else ('Date', 'size'),
        total_days=('Date', 'size'),
    )

    monthly_boxplot = []
    for month in range(1, 13):
        month_values = notebook.loc[notebook['month'] == month, 'LST_Day_final'].dropna().astype(float) if 'LST_Day_final' in notebook.columns else pd.Series(dtype=float)
        if month_values.empty:
            monthly_boxplot.append({
                'month': month,
                'values': [],
            })
            continue

        monthly_boxplot.append({
            'month': month,
            'values': [float(value) for value in month_values.tolist()],
        })

    dtd_frame = notebook[['Date', 'DTD_final', 'Day_source']].dropna(subset=['DTD_final']).copy() if 'DTD_final' in notebook.columns else pd.DataFrame(columns=['Date', 'DTD_final', 'Day_source'])
    if not dtd_frame.empty:
        dtd_frame = dtd_frame.sort_values('Date').reset_index(drop=True)
    dtd_observed = dtd_frame[dtd_frame['Day_source'] == 'observed'] if 'Day_source' in dtd_frame.columns else dtd_frame
    dtd_mean = float(dtd_observed['DTD_final'].mean()) if not dtd_observed.empty else None
    dtd_std = float(dtd_observed['DTD_final'].std()) if not dtd_observed.empty else None
    upper_2sigma = float(dtd_mean + 2 * dtd_std) if dtd_mean is not None and dtd_std is not None else None
    lower_2sigma = float(dtd_mean - 2 * dtd_std) if dtd_mean is not None and dtd_std is not None else None

    dtd_points = []
    for row in dtd_frame.itertuples(index=False):
        dtd_value = float(row.DTD_final)
        is_outlier = bool(upper_2sigma is not None and lower_2sigma is not None and (dtd_value > upper_2sigma or dtd_value < lower_2sigma))
        dtd_points.append({
            'date': _safe_date(row.Date),
            'year': int(pd.Timestamp(row.Date).year),
            'dtd': dtd_value,
            'source': getattr(row, 'Day_source', None),
            'is_observed': getattr(row, 'Day_source', None) == 'observed',
            'is_outlier': is_outlier,
        })

    return {
        'months': ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'],
        'monthly_valid': {
            'day': [int(value) for value in monthly_valid.sort_values('month')['day_valid'].tolist()],
            'night': [int(value) for value in monthly_valid.sort_values('month')['night_valid'].tolist()],
            'observed': [int(value) for value in monthly_valid.sort_values('month')['observed_days'].tolist()],
            'interpolated': [int(value) for value in monthly_valid.sort_values('month')['interpolated_days'].tolist()],
            'total': [int(value) for value in monthly_valid.sort_values('month')['total_days'].tolist()],
        },
        'monthly_boxplot': monthly_boxplot,
        'distribution': eda_distributions(),
        'cloud_map': eda_monthly_cloud_map(),
        'dtd_scatter': {
            'points': dtd_points,
            'mean': dtd_mean,
            'std': dtd_std,
            'upper_2sigma': upper_2sigma,
            'lower_2sigma': lower_2sigma,
            'year_min': int(dtd_points[0]['year']) if dtd_points else None,
            'year_max': int(dtd_points[-1]['year']) if dtd_points else None,
        },
    }


def preprocessing_summary() -> dict:
    frame = load_processed_frame()
    available_targets = {name: int(frame[col].notna().sum()) for name, col in HORIZONS.items() if col in frame.columns}
    feature_completeness = {feature: int(frame[feature].notna().sum()) for feature in FEATURES if feature in frame.columns}

    return {
        'rows': int(len(frame)),
        'date_min': _safe_date(frame['Date'].min()) if 'Date' in frame.columns else None,
        'date_max': _safe_date(frame['Date'].max()) if 'Date' in frame.columns else None,
        'feature_columns': FEATURES,
        'target_columns': list(HORIZONS.values()),
        'feature_completeness': feature_completeness,
        'target_coverage': available_targets,
        'observed_rows': int((frame['Day_source'] == 'observed').sum()) if 'Day_source' in frame.columns else None,
        'non_observed_rows': int((frame['Day_source'] != 'observed').sum()) if 'Day_source' in frame.columns else None,
        'train_ready_rows': int(frame[FEATURES + list(HORIZONS.values())].dropna().shape[0]) if set(FEATURES + list(HORIZONS.values())).issubset(frame.columns) else None,
    }


def dataset_info() -> dict:
    raw = load_raw_frame()
    processed = load_processed_frame()

    raw_date_min = pd.to_datetime(raw['Date'], errors='coerce').min() if 'Date' in raw.columns else pd.NaT
    raw_date_max = pd.to_datetime(raw['Date'], errors='coerce').max() if 'Date' in raw.columns else pd.NaT
    processed_date_max = pd.to_datetime(processed['Date'], errors='coerce').max() if 'Date' in processed.columns else pd.NaT

    return {
        'title': 'LST Kamojang 2010-2026',
        'description': 'Daily MODIS MOD11A1.061 land surface temperature dataset for Kamojang geothermal monitoring, designed for historical EDA, causal preprocessing, anomaly detection, and H+1/H+3/H+7 forecasting.',
        'location': {
            'name': 'Kamojang Geothermal Area',
            'latitude': -7.1217,
            'longitude': 107.7942,
        },
        'period': {
            'raw_start': _safe_date(raw_date_min),
            'raw_end': _safe_date(raw_date_max),
            'latest_available': _safe_date(processed_date_max),
        },
        'sources': [
            'dataset/LST-Kamojang-2010-2026-MOD11A1-061-results.csv',
            'lst_kamojang_preprocessed.csv',
            'dataset/LST-Kamojang-2018-2024-request.json',
        ],
        'product': 'MODIS Terra MOD11A1.061',
        'target_horizons': list(HORIZONS.keys()),
        'feature_columns': FEATURES,
        'raw_records': int(len(raw)),
        'processed_records': int(len(processed)),
    }


def history_window(window: int = 180) -> dict:
    frame = load_processed_frame()
    if frame.empty:
        return {'window': window, 'points': []}

    cols = ['Date', 'LST_Day_final', 'LST_Night_final', 'DTD_final', 'LST_Day_anomaly_score', 'Day_source']
    available_cols = [col for col in cols if col in frame.columns]
    history = frame[available_cols].dropna(subset=['Date']).copy()
    history = history.tail(window)

    return {
        'window': int(window),
        'points': [
            {
                'date': _safe_date(row.Date),
                'day': float(row.LST_Day_final) if pd.notna(getattr(row, 'LST_Day_final', None)) else None,
                'night': float(row.LST_Night_final) if pd.notna(getattr(row, 'LST_Night_final', None)) else None,
                'dtd': float(row.DTD_final) if pd.notna(getattr(row, 'DTD_final', None)) else None,
                'score': float(row.LST_Day_anomaly_score) if pd.notna(getattr(row, 'LST_Day_anomaly_score', None)) else None,
                'source': getattr(row, 'Day_source', None),
            }
            for row in history.itertuples(index=False)
        ],
    }


def _extract_rf_feature_importance(model, horizon: str) -> list:
    """Extract feature importance from Random Forest model."""
    if not hasattr(model, 'feature_importances_'):
        return []

    importances = model.feature_importances_
    feature_importance_pairs = sorted(
        zip(FEATURES, importances),
        key=lambda x: x[1],
        reverse=True,
    )
    return [
        {
            'feature': feat,
            'importance': float(imp),
            'importance_pct': float(imp * 100),
        }
        for feat, imp in feature_importance_pairs[:8]
    ]


def _extract_efs_fuzzy_rules(model, horizon: str) -> list:
    """Extract fuzzy rules from EFS model as human-readable conditions."""
    if not hasattr(model, 'rules_') or not model.rules_:
        return []

    rules_list = []
    for rule_idx, rule in enumerate(model.rules_[:6]):
        fuzzy_features = model.fuzzy_features if hasattr(model, 'fuzzy_features') else FEATURES[:3]
        center = rule.get('center', np.array([]))
        spread = rule.get('spread', np.array([]))
        support = rule.get('support', 0)
        consequent = rule.get('consequent', 0)

        conditions = []
        for feat_idx, feat_name in enumerate(fuzzy_features[:len(center)]):
            feat_center = float(center[feat_idx]) if feat_idx < len(center) else 0
            feat_spread = float(spread[feat_idx]) if feat_idx < len(spread) else 0.5
            conditions.append(f"{feat_name} ≈ {feat_center:.2f} ±{feat_spread:.2f}")

        rules_list.append({
            'rule_id': int(rule_idx),
            'conditions': ' AND '.join(conditions),
            'consequent_value': float(consequent),
            'support': int(support),
        })

    return rules_list


def _horizon_frame(horizon: Literal['H1', 'H3', 'H7']) -> pd.DataFrame:
    frame = load_processed_frame()
    target_col = HORIZONS[horizon]
    required_columns = FEATURES + [target_col, 'Date', 'Day_source']
    frame = frame[required_columns].dropna().copy()
    frame = frame.sort_values('Date').reset_index(drop=True)
    return frame


def _build_models(horizon: Literal['H1', 'H3', 'H7']):
    regressors = {name: clone(model) for name, model in BASE_REGRESSORS.items()}
    regressors['EFS'] = EvolvingFuzzySystem(FEATURES, **EFS_CONFIGS[horizon])
    return regressors


def _fit_model_for_horizon(horizon: Literal['H1', 'H3', 'H7'], model_name: str):
    frame = _horizon_frame(horizon)
    target_col = HORIZONS[horizon]
    x_all = frame[FEATURES].values
    y_all = frame[target_col].values
    model = EvolvingFuzzySystem(FEATURES, **EFS_CONFIGS[horizon]) if model_name == 'EFS' else clone(BASE_REGRESSORS['Random Forest'])
    model.fit(x_all, y_all)
    return model, frame


def realtime_predictions() -> dict:
    processed = load_processed_frame()
    latest_feature_frame = processed.dropna(subset=FEATURES).sort_values('Date').reset_index(drop=True)
    if latest_feature_frame.empty:
        return {'latest_available': None, 'predictions': {}}

    latest_row = latest_feature_frame.iloc[-1]
    latest_input = latest_row[FEATURES].values.reshape(1, -1)
    latest_date = pd.Timestamp(latest_row['Date'])
    is_observed = getattr(latest_row, 'Day_source', None) == 'observed'

    predictions = {}
    for horizon in HORIZONS:
        horizon_results = evaluate_horizon_cached(horizon)
        horizon_pred = {}
        for model_name in MODEL_ORDER:
            model, frame = _fit_model_for_horizon(horizon, model_name)
            predicted_value = float(model.predict(latest_input)[0])
            model_metrics = horizon_results['results'][model_name]
            horizon_pred[model_name] = {
                'predicted_value': predicted_value,
                'predicted_for_date': _safe_date(latest_date + pd.Timedelta(days=int(horizon[1:]))),
                'reference_date': _safe_date(latest_date),
                'training_rows': int(len(frame)),
                'quality': {
                    'MAE_obs': float(model_metrics['obs_MAE']),
                    'RMSE_obs': float(model_metrics['obs_RMSE']),
                    'R2_obs': float(model_metrics['obs_R2']),
                },
            }

        predictions[horizon] = horizon_pred

    return {
        'latest_available': _safe_date(latest_date),
        'is_observed': is_observed,
        'data_source': 'observed' if is_observed else 'interpolated',
        'feature_snapshot': {feature: float(latest_row[feature]) for feature in FEATURES},
        'predictions': predictions,
    }


def evaluate_horizon(horizon: Literal['H1', 'H3', 'H7']) -> dict:
    frame = _horizon_frame(horizon)
    target_col = HORIZONS[horizon]

    x_all = frame[FEATURES].values
    y_all = frame[target_col].values
    split_idx = int(len(frame) * 0.80)

    x_train = x_all[:split_idx]
    x_test = x_all[split_idx:]
    y_train = y_all[:split_idx]
    y_test = y_all[split_idx:]
    src_test = frame['Day_source'].iloc[split_idx:].values
    dates_test = frame['Date'].iloc[split_idx:].tolist()

    regressors = _build_models(horizon)
    results = {}
    predictions = {}

    for name, model in regressors.items():
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)

        full_metrics = _metrics(y_test, y_pred)
        observed_metrics = _metrics_observed(y_test, y_pred, src_test)
        full_metrics['obs_MAE'] = observed_metrics['MAE']
        full_metrics['obs_RMSE'] = observed_metrics['RMSE']
        full_metrics['obs_R2'] = observed_metrics['R2']
        full_metrics['obs_MAPE'] = observed_metrics['MAPE']
        full_metrics['n_obs'] = observed_metrics['n_obs']

        results[name] = full_metrics
        predictions[name] = [float(value) for value in y_pred]

    best_model = min(results.keys(), key=lambda model_name: results[model_name]['obs_MAE'])
    
    # Extract explanations for each trained model
    explanations = {
        'Random Forest': {
            'feature_importance': _extract_rf_feature_importance(regressors['Random Forest'], horizon),
        },
        'EFS': {
            'fuzzy_rules': _extract_efs_fuzzy_rules(regressors['EFS'], horizon),
        },
    }
    
    return {
        'horizon': horizon,
        'samples': {
            'train': int(split_idx),
            'test': int(len(frame) - split_idx),
            'observed_test': int((src_test == 'observed').sum()),
        },
        'best_model': best_model,
        'best_metrics': results[best_model],
        'results': results,
        'predictions': predictions,
        'dates_test': [_safe_date(value) for value in dates_test],
        'explanations': explanations,
    }


@lru_cache(maxsize=3)
def evaluate_horizon_cached(horizon: Literal['H1', 'H3', 'H7']) -> dict:
    return evaluate_horizon(horizon)


def compare_horizons() -> dict:
    payload = {horizon: evaluate_horizon_cached(horizon) for horizon in HORIZONS}
    return {
        'horizons': payload,
        'winner_by_horizon': {
            horizon: data['best_model']
            for horizon, data in payload.items()
        },
    }


def anomaly_summary() -> dict:
    frame = load_processed_frame()
    observed = frame[frame['Day_source'] == 'observed'].dropna(subset=FEATURES).copy()
    x_obs = observed[FEATURES].values

    if len(x_obs) < 10:
        return {
            'observed_rows': int(len(x_obs)),
            'if_anomalies': 0,
            'lof_anomalies': 0,
            'high_confidence_anomalies': 0,
            'if_rate': 0.0,
            'lof_rate': 0.0,
            'high_confidence_rate': 0.0,
        }

    iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
    iso_labels = iso.fit_predict(x_obs)

    lof = LocalOutlierFactor(n_neighbors=20, contamination=0.05)
    lof_labels = lof.fit_predict(x_obs)

    if_count = int((iso_labels == -1).sum())
    lof_count = int((lof_labels == -1).sum())
    high_confidence_count = int(((iso_labels == -1) & (lof_labels == -1)).sum())

    return {
        'observed_rows': int(len(x_obs)),
        'if_anomalies': if_count,
        'lof_anomalies': lof_count,
        'high_confidence_anomalies': high_confidence_count,
        'if_rate': float(if_count / len(x_obs) * 100),
        'lof_rate': float(lof_count / len(x_obs) * 100),
        'high_confidence_rate': float(high_confidence_count / len(x_obs) * 100),
    }


def realtime_history_7days() -> dict:
    """
    Get 7-day temperature history for the overview time-series chart.
    Returns list of daily records with temperature, source (observed/interpolated) flag.
    """
    processed = load_processed_frame()
    latest_date = pd.Timestamp(processed['Date'].max())
    start_date = latest_date - pd.Timedelta(days=7)
    
    history = processed[(processed['Date'] >= start_date) & (processed['Date'] <= latest_date)].copy()
    history = history.sort_values('Date')
    
    records = []
    for _, row in history.iterrows():
        records.append({
            'date': _safe_date(row['Date']),
            'lst_day': float(row['LST_Day_final']) if pd.notna(row.get('LST_Day_final')) else None,
            'lst_night': float(row['LST_Night_final']) if pd.notna(row.get('LST_Night_final')) else None,
            'dtd': float(row['DTD_final']) if pd.notna(row.get('DTD_final')) else None,
            'is_observed': bool(row.get('Day_source') == 'observed'),
        })
    
    return {
        'period_days': 7,
        'records': records,
        'count': len(records),
    }


def system_health_status() -> dict:
    """
    Evaluate current system health status.
    Returns: {status: 'NORMAL'|'CAUTION'|'CRITICAL', reasons: [...], confidence: 0-100}
    """
    realtime = realtime_predictions()
    distributions = eda_distributions()
    anomalies = anomaly_summary()
    preprocessing = preprocessing_summary()
    
    day = distributions.get('day', {})
    q1 = float(day.get('q1', 0))
    q3 = float(day.get('q3', 0))
    day_min = float(day.get('min', 0))
    day_max = float(day.get('max', 0))
    
    reasons = []
    status_score = 100  # Start at 100, subtract for each issue
    
    # Check 1: Current temperature outside historical extremes
    try:
        processed = load_processed_frame()
        if not processed.empty:
            latest_row = processed.iloc[-1]
            current_lst = float(latest_row.get('LST_Day_final', 0))
            if day_min > 0 and day_max > 0:
                if current_lst < day_min or current_lst > day_max:
                    reasons.append(f"Temperature {current_lst:.1f}°C outside historical range (min: {day_min:.1f}°C, max: {day_max:.1f}°C)")
                    status_score -= 20
                elif (current_lst < q1 or current_lst > q3) and q1 > 0 and q3 > 0:
                    # Cooler or warmer than typical (outside Q1-Q3) but still within bounds
                    side = "cooler than typical" if current_lst < q1 else "warmer than typical"
                    reasons.append(f"Temperature {current_lst:.1f}°C {side} (Q1-Q3 normal band: {q1:.1f}°C–{q3:.1f}°C)")
                    status_score -= 5  # Lighter penalty
    except (ValueError, TypeError, AttributeError, KeyError):
        pass
    
    # Check 2: Data source (observed vs interpolated)
    if not realtime.get('is_observed', False):
        reasons.append("Latest data point is interpolated, confidence reduced")
        status_score -= 15
    
    # Check 3: Overall interpolation ratio
    if preprocessing.get('non_observed_rows', 0) > 0:
        total = preprocessing.get('train_ready_rows', 1)
        interp_ratio = (preprocessing.get('non_observed_rows', 0) / total * 100) if total > 0 else 0
        if interp_ratio > 75:
            reasons.append(f"High interpolation ratio: {interp_ratio:.1f}% (>75%)")
            status_score -= 10
    
    # Check 4: Recent anomalies
    if anomalies.get('high_confidence_anomalies', 0) > 0:
        reasons.append(f"{anomalies['high_confidence_anomalies']} high-confidence anomalies detected")
        status_score -= 25
    
    # Determine status level
    if status_score >= 80:
        status = 'NORMAL'
    elif status_score >= 50:
        status = 'CAUTION'
    else:
        status = 'CRITICAL'
    
    return {
        'status': status,
        'status_score': int(status_score),
        'reasons': reasons,
        'confidence': int(max(0, min(100, status_score + 20))),  # Confidence 20-100
    }


def dashboard_summary() -> dict:
    return {
        'dataset': dataset_info(),
        'eda': eda_summary(),
        'eda_distribution': eda_distributions(),
        'eda_cloud_map': eda_monthly_cloud_map(),
        'eda_notebook': eda_notebook_summary(),
        'preprocessing': preprocessing_summary(),
        'anomalies': anomaly_summary(),
        'modeling': compare_horizons(),
        'realtime': realtime_predictions(),
        'realtime_history_7days': realtime_history_7days(),
        'system_status': system_health_status(),
    }

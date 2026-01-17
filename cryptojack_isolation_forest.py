import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, classification_report
import mlflow

def load_features(csv_path, feature_cols):
    features = pd.read_csv(csv_path)
    if 'timestamp' in features.columns:
        features['timestamp'] = pd.to_datetime(features['timestamp'], errors='coerce')
    if 'miner_id_grp' not in features.columns:
        raise ValueError('Falta columna obligatoria: miner_id_grp')
    feat_cols = [c for c in feature_cols if c in features.columns]
    if len(feat_cols) == 0:
        raise ValueError('Ninguna columna de FEATURE_COLS existe en el CSV.')
    X = features[feat_cols].copy()
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
    return features, X, feat_cols

def scale_features(X, scaler_type):
    if scaler_type == 'robust':
        scaler = RobustScaler()
    else:
        scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled

def fit_isolation_forest(X_scaled, n_estimators, contamination, random_state):
    iso = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1
    )
    iso.fit(X_scaled)
    return iso

def predict_anomalies(features, iso, best_q):
    features['iso_score'] = iso.score_samples(features[[c for c in features.columns if c != 'iso_score']])
    thr = np.quantile(features['iso_score'], best_q)
    features['traffic_type_iso_raw'] = np.where(features['iso_score'] <= thr, 'cryptojacking', 'normal')
    return features, thr

def postprocess_persistence(features, use_persistence, min_windows_persistent, use_consecutive_persistence, min_consecutive_jumps, window_seconds):
    features['traffic_type_iso'] = features['traffic_type_iso_raw']
    if use_persistence:
        sus = (
            features[features['traffic_type_iso'] == 'cryptojacking']
            .groupby('miner_id_grp')
            .size()
        )
        persistent_ids = sus[sus >= min_windows_persistent].index
        features.loc[~features['miner_id_grp'].isin(persistent_ids), 'traffic_type_iso'] = 'normal'
        if use_consecutive_persistence and ('timestamp' in features.columns):
            tmp = features[features['traffic_type_iso'] == 'cryptojacking'].copy()
            tmp = tmp.dropna(subset=['timestamp']).sort_values(['miner_id_grp', 'timestamp'])
            tmp['prev_ts'] = tmp.groupby('miner_id_grp')['timestamp'].shift(1)
            tmp['gap_s'] = (tmp['timestamp'] - tmp['prev_ts']).dt.total_seconds()
            tmp['is_consecutive'] = tmp['gap_s'].notna() & (tmp['gap_s'] <= window_seconds)
            consec_jumps = tmp.groupby('miner_id_grp')['is_consecutive'].sum()
            persistent_consec_ids = consec_jumps[consec_jumps >= min_consecutive_jumps].index
            features.loc[~features['miner_id_grp'].isin(persistent_consec_ids), 'traffic_type_iso'] = 'normal'
    return features

def evaluate(features):
    if 'label' in features.columns:
        y_true = features['label'].map({'normal': 0, 'miner': 1}).astype(int)
        y_pred = (features['traffic_type_iso'] == 'cryptojacking').astype(int)
        cm = confusion_matrix(y_true, y_pred)
        report = classification_report(y_true, y_pred, zero_division=0, target_names=['normal','miner'])
        return cm, report
    else:
        return None, 'No hay columna label, se omite evaluación.'

def export_results(features, feat_cols, thr, out_dir, csv_path, scaler, n_estimators, contamination, random_state, best_q, use_persistence, min_windows_persistent, use_consecutive_persistence, min_consecutive_jumps, window_seconds):
    pred_path = out_dir / 'predictions_windows_iso.csv'
    features.to_csv(pred_path, index=False)
    miner_summary = (
        features.groupby('miner_id_grp')
        .agg(
            windows=('miner_id_grp', 'count'),
            iso_crypto=('traffic_type_iso', lambda s: int((s == 'cryptojacking').sum())),
            min_ts=('timestamp', 'min') if 'timestamp' in features.columns else ('miner_id_grp','count'),
            max_ts=('timestamp', 'max') if 'timestamp' in features.columns else ('miner_id_grp','count'),
        )
        .sort_values('iso_crypto', ascending=False)
    )
    sum_path = out_dir / 'summary_by_miner_iso.csv'
    miner_summary.to_csv(sum_path)
    meta = {
        'CSV_PATH': csv_path,
        'feat_cols_used': feat_cols,
        'SCALER': scaler,
        'iso': {
            'n_estimators': n_estimators,
            'contamination': contamination,
            'random_state': random_state,
            'BEST_Q': best_q,
            'threshold': float(thr),
        },
        'persistence': {
            'USE_PERSISTENCE': use_persistence,
            'MIN_WINDOWS_PERSISTENT': min_windows_persistent,
            'USE_CONSECUTIVE_PERSISTENCE': use_consecutive_persistence,
            'MIN_CONSECUTIVE_JUMPS': min_consecutive_jumps,
            'WINDOW_SECONDS': window_seconds,
        }
    }
    meta_path = out_dir / 'run_metadata_iso.json'
    meta_path.write_text(json.dumps(meta, indent=2), encoding='utf-8')
    return pred_path, sum_path, meta_path

if __name__ == "__main__":
    # Configuración
    CSV_PATH = 'features_all_sources_120s.csv'
    OUT_DIR = Path('out_iso')
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    WINDOW_SECONDS = 120
    FEATURE_COLS = [
        'event_rate_per_s',
        'pool_domain_hits',
        'pool_domain_ratio',
        'unique_domains',
        'unique_ips',
        'dns_query',
        'dns_response',
        'tls_handshake'
    ]
    SCALER = 'standard'
    N_ESTIMATORS = 400
    CONTAMINATION = 'auto'
    RANDOM_STATE = 42
    BEST_Q = 0.25
    USE_PERSISTENCE = True
    MIN_WINDOWS_PERSISTENT = 3
    USE_CONSECUTIVE_PERSISTENCE = True
    MIN_CONSECUTIVE_JUMPS = 2

    features, X, feat_cols = load_features(CSV_PATH, FEATURE_COLS)
    X_scaled = scale_features(X, SCALER)
    iso = fit_isolation_forest(X_scaled, N_ESTIMATORS, CONTAMINATION, RANDOM_STATE)
    features, thr = predict_anomalies(features, iso, BEST_Q)
    features = postprocess_persistence(features, USE_PERSISTENCE, MIN_WINDOWS_PERSISTENT, USE_CONSECUTIVE_PERSISTENCE, MIN_CONSECUTIVE_JUMPS, WINDOW_SECONDS)
    cm, report = evaluate(features)
    pred_path, sum_path, meta_path = export_results(features, feat_cols, thr, OUT_DIR, CSV_PATH, SCALER, N_ESTIMATORS, CONTAMINATION, RANDOM_STATE, BEST_Q, USE_PERSISTENCE, MIN_WINDOWS_PERSISTENT, USE_CONSECUTIVE_PERSISTENCE, MIN_CONSECUTIVE_JUMPS, WINDOW_SECONDS)
    print('[OK] Saved:', pred_path)
    print('[OK] Saved:', sum_path)
    print('[OK] Saved:', meta_path)
    if cm is not None:
        print('Confusion matrix:\n', cm)
        print(report)
    else:
        print(report)
    mlflow.start_run()
    mlflow.log_param('n_estimators', N_ESTIMATORS)
    mlflow.log_param('contamination', CONTAMINATION)
    mlflow.log_param('best_q', BEST_Q)
    mlflow.log_metric('threshold', thr)
    mlflow.log_artifact(str(pred_path))
    mlflow.log_artifact(str(sum_path))
    mlflow.log_artifact(str(meta_path))
    mlflow.end_run()

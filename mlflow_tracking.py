"""Catat eksperimen BAF yang SUDAH ada ke MLflow tanpa retraining.

Jalankan dari root proyek: python mlflow_tracking.py
Sumber data: reports/model_comparison_dev.csv dan reports/metrics.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEV_METRICS = {
    'TPR': 'tpr', 'FPR': 'fpr', 'fraud_precision': 'fraud_precision',
    'roc_auc': 'roc_auc', 'TP': 'tp', 'FP': 'fp', 'FN': 'fn', 'TN': 'tn',
    'n': 'samples', 'fraud_n': 'fraud_samples', 'fraud_rate': 'fraud_rate',
}


def prepare_runs(root: Path = ROOT) -> tuple[list[dict], dict]:
    """Validasi laporan dan siapkan data untuk dicatat, tanpa MLflow/training."""
    report_file = root / 'reports' / 'metrics.json'
    comparison_file = root / 'reports' / 'model_comparison_dev.csv'
    if not report_file.is_file() or not comparison_file.is_file():
        raise FileNotFoundError('Butuh reports/metrics.json dan reports/model_comparison_dev.csv.')

    report = json.loads(report_file.read_text(encoding='utf-8'))
    with comparison_file.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError('model_comparison_dev.csv tidak memiliki baris model.')

    selected = report['model_selected_on_dev']
    max_fpr = float(report['max_fpr'])
    if sum(row['model'] == selected for row in rows) != 1:
        raise ValueError('Model terpilih tidak tepat satu pada perbandingan development.')
    if abs(float(report['dev']['threshold']) - float(report['final_month3']['threshold'])) > 1e-10:
        raise ValueError('Threshold development dan final berbeda; jangan ubah threshold dengan data final.')

    runs = []
    for row in rows:
        model = row['model']
        threshold = float(row['threshold'])
        if float(row['FPR']) > max_fpr + 1e-10:
            raise ValueError(f'FPR development {model} melebihi batas {max_fpr}.')
        is_selected = model == selected
        if is_selected and abs(threshold - float(report['dev']['threshold'])) > 1e-10:
            raise ValueError('Threshold model terpilih tidak sesuai metrics.json.')

        metrics = {f'dev_{dst}': float(row[src]) for src, dst in DEV_METRICS.items()}
        metrics['training_seconds'] = float(row['training_seconds'])
        if is_selected:
            metrics.update({f'final_{dst}': float(report['final_month3'][src])
                            for src, dst in DEV_METRICS.items()})

        runs.append({
            'run_name': f'BAF_{model}_historical',
            'is_selected': is_selected,
            'params': {
                'model': model,
                'source_dataset': report['source'],
                'train_months': ','.join(map(str, report['split']['train_months'])),
                'dev_month': str(report['split']['dev_month']),
                'final_month': str(report['split']['final_month']),
                'max_dev_fpr': max_fpr,
                'threshold_selected_on_dev': threshold,
                'selected_for_deployment': is_selected,
            },
            'metrics': metrics,
        })
    return runs, report


def publish_runs(root: Path = ROOT, tracking_uri: str | None = None) -> None:
    """Simpan run historis ke tracking store MLflow lokal/yang ditentukan."""
    try:
        import mlflow
    except ImportError as exc:
        raise SystemExit('MLflow belum terpasang. Jalankan: python -m pip install -r requirements-mlflow.txt') from exc

    runs, report = prepare_runs(root)
    uri = tracking_uri or (root / 'mlruns').resolve().as_uri()
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment('BAF Fraud Detection - Kasus A')

    for entry in runs:
        with mlflow.start_run(run_name=entry['run_name']):
            mlflow.set_tags({
                'project': 'BAF Kasus A',
                'tracking_mode': 'historical_backfill',
                'new_training_performed': 'false',
                'selection_split': 'development_month_2',
                'final_split_usage': 'evaluation_only_not_tuning',
                'is_selected': str(entry['is_selected']).lower(),
            })
            mlflow.log_params(entry['params'])
            mlflow.log_metrics(entry['metrics'])

            if entry['is_selected']:
                for name in ('metrics.json', 'model_comparison_dev.csv',
                             'roc_at_fpr_5_diagnostic.json', 'roc_dev_vs_final.png'):
                    path = root / 'reports' / name
                    if path.is_file():
                        mlflow.log_artifact(str(path), artifact_path='reports')
                model_path = root / 'models' / 'baf_model.joblib'
                if model_path.is_file():
                    mlflow.log_param('model_sha256', hashlib.sha256(model_path.read_bytes()).hexdigest())
                    mlflow.log_artifact(str(model_path), artifact_path='model_joblib')
                mlflow.set_tag('final_fpr_within_limit', str(report['final_fpr_within_limit']).lower())
            print(f"MLflow run tercatat: {entry['run_name']}")
    print(f'Experiment: BAF Fraud Detection - Kasus A | Tracking URI: {uri}')
    print('Catatan: data final hanya dievaluasi; tidak digunakan untuk memilih model/threshold.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Catat eksperimen BAF lama ke MLflow tanpa retraining')
    parser.add_argument('--tracking-uri', default=None, help='Opsional: URI server MLflow')
    args = parser.parse_args()
    publish_runs(ROOT, args.tracking_uri)

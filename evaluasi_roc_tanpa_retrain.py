"""Evaluasi diagnostik ROC pada FPR 5% tanpa melatih atau men-tuning ulang model.

Fungsi file ini:
- memuat model dan threshold operasional yang sudah tersimpan;
- menghitung TPR pada target FPR 5% dan ROC-AUC untuk data development bulan 2
  serta data final bulan 3;
- memastikan hasil pada threshold operasional tetap konsisten dengan laporan
  eksperimen sebelumnya; dan
- menyimpan hasil evaluasi tambahan dalam format JSON dan Markdown di folder
  ``reports``.

Catatan penting:
Evaluasi ROC pada bulan 3 menggunakan label final hanya untuk analisis
retrospektif. Hasil tersebut tidak boleh digunakan untuk memilih threshold baru
atau sebagai dasar keputusan operasional karena threshold harus tetap ditentukan
dari data development bulan 2.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from baf_pipeline import FPR_LIMIT, load_data, make_splits, score_split


def roc_at_fpr(y_true, scores, target_fpr=FPR_LIMIT):
    """Return ROC interpolation + best empirical TPR <= FPR target, diagnostics only."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if len(y_true) != len(scores) or len(np.unique(y_true)) != 2:
        raise ValueError('ROC membutuhkan skor sesuai label dan kedua kelas 0/1.')
    fpr, tpr, _ = roc_curve(y_true, scores, drop_intermediate=False)
    # Gabungkan FPR berulang (segmen ROC vertikal) memakai TPR terbesar pada FPR itu.
    unique_fpr, indices = np.unique(fpr, return_index=True)
    max_tpr_at_fpr = np.maximum.reduceat(tpr, indices)
    return {
        'tpr_at_fpr_5_roc_interpolated': float(np.interp(target_fpr, unique_fpr, max_tpr_at_fpr)),
        'tpr_at_fpr_le_5_empirical_best': float(np.max(tpr[fpr <= target_fpr + 1e-12])),
        'roc_auc': float(roc_auc_score(y_true, scores)),
    }


def _check_same_as_original(stage, current, recorded):
    for key in ('n', 'TP', 'FP', 'FN', 'TN'):
        if key in recorded and int(current[key]) != int(recorded[key]):
            raise RuntimeError(
                f'Data/skor {stage} berbeda dari eksperimen terdahulu: '
                f'{key} sekarang={current[key]}, lama={recorded[key]}. '
                'Jangan gabungkan metrik sebelum penyebabnya jelas.'
            )
    if 'threshold' in recorded and not np.isclose(
        current['threshold'], recorded['threshold'], rtol=0, atol=1e-10
    ):
        raise RuntimeError(f'Threshold {stage} tidak cocok dengan hasil yang tersimpan.')


def main(root=Path(__file__).resolve().parent):
    root = Path(root)
    model_path = root / 'models' / 'baf_model.joblib'
    metrics_path = root / 'reports' / 'metrics.json'
    if not model_path.is_file() or not metrics_path.is_file():
        raise FileNotFoundError('Butuh models/baf_model.joblib dan reports/metrics.json yang sudah ada.')

    # Hanya muat model tersimpan (harus file buatan sendiri, joblib tidak aman untuk sumber asing).
    saved = joblib.load(model_path)
    with metrics_path.open(encoding='utf-8') as f:
        previous = json.load(f)
    threshold = float(saved['threshold'])
    if not np.isclose(threshold, float(previous['dev']['threshold']), atol=1e-10, rtol=0):
        raise RuntimeError('Threshold pada artifact dan laporan tidak sama.')

    print('Membaca Base.csv dan membentuk split asli (tanpa training)...', flush=True)
    splits = make_splits(load_data(root / 'data' / 'Base.csv'))
    model = saved['pipeline']
    feature_cols = saved['feature_columns']
    results = {}
    for stage, X, y, recorded in (
        ('development_month2', splits.X_dev, splits.y_dev, previous['dev']),
        ('final_month3', splits.X_test, splits.y_test, previous['final_month3']),
    ):
        scores = model.predict_proba(X[feature_cols])[:, 1]
        operational = score_split(y, scores, threshold)
        _check_same_as_original(stage, operational, recorded)
        diagnostics = roc_at_fpr(y, scores)
        results[stage] = {'operational_fixed_threshold': operational, 'roc_diagnostic': diagnostics}
        print(f'\n[{stage}]')
        print(f'  Operasional (threshold dev tetap): TPR={operational["TPR"]:.2%}, '
              f'FPR={operational["FPR"]:.2%}')
        print(f'  ROC TPR @ FPR 5% (interpolasi): '
              f'{diagnostics["tpr_at_fpr_5_roc_interpolated"]:.2%}')
        print(f'  ROC TPR terbaik @ FPR <=5% (empiris): '
              f'{diagnostics["tpr_at_fpr_le_5_empirical_best"]:.2%}')

    output = {
        'source_model': str(model_path.relative_to(root)),
        'model_selected_on_dev': previous.get('model_selected_on_dev'),
        'operational_threshold_chosen_on_dev': threshold,
        'target_fpr': FPR_LIMIT,
        'development_month2': results['development_month2'],
        'final_month3': results['final_month3'],
        'warning': ('ROC TPR@5% pada bulan 3 dihitung RETROSPEKTIF hanya untuk pelaporan. '
                    'Tidak membuktikan threshold operasional memenuhi FPR<=5%; '
                    'jangan memilih threshold baru berdasarkan bulan 3.'),
    }
    report_dir = root / 'reports'
    json_path = report_dir / 'roc_at_fpr_5_diagnostic.json'
    markdown_path = report_dir / 'ROC_AT_FPR_5_TAMBAHAN.md'
    json_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding='utf-8')

    dev_o, final_o = (results[k]['operational_fixed_threshold'] for k in
                      ('development_month2', 'final_month3'))
    dev_r, final_r = (results[k]['roc_diagnostic'] for k in
                      ('development_month2', 'final_month3'))
    pass_status = 'MEMENUHI' if final_o['FPR'] <= FPR_LIMIT else 'MELAMPAUI'
    report = f'''# Tambahan evaluasi ROC pada FPR 5% — BAF Base (bulan 0–3)

Model: **{output['model_selected_on_dev']}**. Threshold operasional: **{threshold:.6f}**, dipilih di development bulan 2 dan **tidak diubah** pada bulan 3.

| Jenis evaluasi | Development (bulan 2) | Final (bulan 3) |
|---|---:|---:|
| TPR operasional (threshold tetap) | {dev_o['TPR']:.2%} | {final_o['TPR']:.2%} |
| FPR operasional (threshold tetap) | {dev_o['FPR']:.2%} | {final_o['FPR']:.2%} |
| TPR@FPR 5% — interpolasi ROC (diagnostik) | {dev_r['tpr_at_fpr_5_roc_interpolated']:.2%} | {final_r['tpr_at_fpr_5_roc_interpolated']:.2%} |
| TPR terbaik dengan FPR ≤5% — titik empiris ROC (diagnostik) | {dev_r['tpr_at_fpr_le_5_empirical_best']:.2%} | {final_r['tpr_at_fpr_le_5_empirical_best']:.2%} |
| ROC-AUC | {dev_r['roc_auc']:.4f} | {final_r['roc_auc']:.4f} |

**Status batas FPR 5% pada final dengan threshold operasional tetap: {pass_status}.**

**Penting:** Dua baris TPR ROC merupakan analisis kemampuan diskriminasi secara retrospektif, bukan performa operasional pada threshold yang sudah dibekukan. Khusus bulan 3, jangan menggunakan hasil ROC tersebut untuk memilih threshold baru dan kemudian mengklaim lolos validasi independen. Tidak ada training atau tuning ulang dalam skrip ini.
'''
    markdown_path.write_text(report, encoding='utf-8')
    print(f'\nKonsistensi dengan metrics.json lama: PASS')
    print(f'File baru: {json_path}')
    print(f'File baru: {markdown_path}')
    print(f'FPR final (threshold dev tetap): {final_o["FPR"]:.2%} -> {pass_status}')


if __name__ == '__main__':
    main()

"""Bank Account Fraud (BAF) Base, bulan 0-3; evaluasi kronologis yang mencegah kebocoran data.

Jalankan: python train.py
Atau gunakan notebook yang disertakan. Semua metrik yang dilaporkan berasal dari hasil aktual.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')  # Menyimpan grafik; dapat digunakan di notebook dan skrip tanpa antarmuka.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, precision_score,
                             roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 42
FPR_LIMIT = 0.05


@dataclass
class DataSplits:
    X_train: pd.DataFrame
    X_dev: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_dev: pd.Series
    y_test: pd.Series
    num_cols: list[str]
    cat_cols: list[str]
    feature_cols: list[str]
    dropped_constant_cols: list[str]
    duplicates_removed_dev: int
    duplicates_removed_test: int


def load_data(csv_path: str | Path) -> pd.DataFrame:
    """Memuat dan memvalidasi data BAF untuk bulan 0 sampai 3."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Tidak menemukan {path}. Unduh 'Base.csv' (bukan Variant) dari Kaggle, "
            "lalu taruh di folder data/Base.csv."
        )
    df = pd.read_csv(path, low_memory=False)
    # Contoh resmi terkadang mengekspor indeks dataframe sebagai kolom tambahan.
    idx_cols = [c for c in df if c.startswith('Unnamed:')]
    if idx_cols:
        df = df.drop(columns=idx_cols)
    required = {'fraud_bool', 'month'}
    if not required.issubset(df.columns):
        raise ValueError(f"Kolom wajib tidak ditemukan: {sorted(required - set(df.columns))}. "
                         "Periksa apakah ini benar file Base.csv.")
    df['month'] = pd.to_numeric(df['month'], errors='raise')
    df = df[df['month'].isin([0, 1, 2, 3])].copy()
    if df.empty or set(df['month'].unique()) != {0, 1, 2, 3}:
        raise ValueError('Harus tersedia bulan 0, 1, 2, dan 3 setelah filter. Periksa dataset.')
    if df['fraud_bool'].isna().any() or not set(df['fraud_bool'].unique()).issubset({0, 1}):
        raise ValueError('fraud_bool harus berisi 0 atau 1 tanpa nilai kosong.')
    df['fraud_bool'] = df['fraud_bool'].astype(int)
    return df


def audit_data(df: pd.DataFrame, reports_dir: Path) -> pd.DataFrame:
    """Mengaudit kualitas data dan menyimpan ringkasan serta grafik laporan."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    by_month = df.groupby('month', sort=True)['fraud_bool'].agg(
        count='size', fraud_cases='sum', fraud_rate='mean').reset_index()
    by_month.to_csv(reports_dir / 'fraud_per_month.csv', index=False)
    missing = df.isna().sum().sort_values(ascending=False).rename('missing_count')
    missing.to_csv(reports_dir / 'missing_by_column.csv')
    # Nilai -1 dapat menjadi penanda data kosong di BAF; laporkan tanpa langsung mengimputasinya.
    neg1 = {c: int((df[c] == -1).sum())
            for c in df.select_dtypes(include='number').columns}
    pd.Series(neg1, name='minus_one_count').sort_values(ascending=False).to_csv(
        reports_dir / 'minus_one_sentinels.csv')
    by_month.assign(fraud_rate_pct=by_month['fraud_rate'] * 100).to_string(
        reports_dir / 'monthly_audit.txt', index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(by_month['month'].astype(str), by_month['fraud_rate'] * 100)
    ax.set(xlabel='Bulan', ylabel='Fraud rate (%)', title='Fraud rate per bulan (0–3)')
    fig.tight_layout()
    fig.savefig(reports_dir / 'fraud_rate_by_month.png', dpi=160)
    plt.close(fig)
    print('\n=== DATA AUDIT ===')
    print('Baris/kolom (bulan 0–3):', df.shape)
    print('Distribusi target:', df['fraud_bool'].value_counts().to_dict())
    print('Duplikat baris penuh:', int(df.duplicated().sum()))
    print('Fraud per bulan:\n', by_month.to_string(index=False))
    print('Top missing value:\n', missing.head(8).to_string())
    return by_month


def _convert_types(x: pd.DataFrame, numeric: list[str], category: list[str]) -> pd.DataFrame:
    """Menyeragamkan tipe kolom numerik dan kategorikal sebelum pemodelan."""
    x = x.copy()
    for c in numeric:
        x[c] = pd.to_numeric(x[c], errors='coerce')
    for c in category:
        x[c] = x[c].fillna('__MISSING__').astype(str)
    return x


def make_splits(df: pd.DataFrame) -> DataSplits:
    """Membagi data secara kronologis serta mencegah kebocoran antarperiode."""
    train = df[df['month'].isin([0, 1])]
    dev = df[df['month'] == 2]
    test = df[df['month'] == 3]
    # Buang target, kolom waktu, kolom ID baris, dan fitur yang konstan pada data latih.
    excluded = {'fraud_bool', 'month', 'index', 'id'}
    cols = [c for c in df.columns if c not in excluded and not c.startswith('Unnamed:')]
    constants = [c for c in cols if train[c].nunique(dropna=False) <= 1]
    cols = [c for c in cols if c not in constants]
    if not cols:
        raise ValueError('Tidak ada fitur setelah membuang kolom konstan.')
    numeric = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    category = [c for c in cols if c not in numeric]

    X_train = _convert_types(train[cols], numeric, category)
    X_dev = _convert_types(dev[cols], numeric, category)
    X_test = _convert_types(test[cols], numeric, category)
    y_train = train['fraud_bool'].copy()
    y_dev = dev['fraud_bool'].copy()
    y_test = test['fraud_bool'].copy()
    for name, y in [('train', y_train), ('dev', y_dev), ('test', y_test)]:
        if y.nunique() != 2:
            raise ValueError(f'Split {name} hanya memiliki satu kelas. Tidak bisa menghitung ROC.')

    # Hapus pengulangan fitur yang SAMA PERSIS antarbagian tanpa menggunakan label.
    # Tindakan ini mengubah populasi evaluasi; jumlahnya dicantumkan dalam laporan.
    hashes_tr = pd.util.hash_pandas_object(X_train, index=False)
    hashes_dev = pd.util.hash_pandas_object(X_dev, index=False)
    hashes_te = pd.util.hash_pandas_object(X_test, index=False)
    leak_dev = hashes_dev.isin(set(hashes_tr))
    leak_test = hashes_te.isin(set(hashes_tr) | set(hashes_dev))
    n_dev, n_test = int(leak_dev.sum()), int(leak_test.sum())
    if n_dev:
        X_dev, y_dev = X_dev.loc[~leak_dev], y_dev.loc[~leak_dev]
    if n_test:
        X_test, y_test = X_test.loc[~leak_test], y_test.loc[~leak_test]
    if min(len(X_train), len(X_dev), len(X_test)) == 0:
        raise ValueError('Ada split kosong setelah audit duplikasi lintas periode.')
    print('\n=== TEMPORAL SPLIT / LEAKAGE AUDIT ===')
    for name, X, y in [('train (0–1)', X_train, y_train),
                       ('dev (2)', X_dev, y_dev), ('final (3)', X_test, y_test)]:
        print(f'{name}: n={len(X):,}, fraud={int(y.sum()):,}, rate={y.mean():.3%}')
    print('Fitur konstan (dibuang):', constants)
    print('Duplikat fitur lintas periode dibuang dari dev/test:', n_dev, n_test)
    print('Fitur numerik:', len(numeric), 'kategorikal:', len(category))
    return DataSplits(X_train, X_dev, X_test, y_train, y_dev, y_test,
                      numeric, category, cols, constants, n_dev, n_test)


def build_models(s: DataSplits) -> dict[str, Pipeline]:
    """Menyusun pipeline Logistic Regression dan HistGradientBoosting."""
    # Model dasar logistik: data numerik berskala dan kategori dengan enkode OneHot.
    prep_lr = ColumnTransformer([
        ('num', Pipeline([('impute', SimpleImputer(strategy='median')),
                          ('scale', StandardScaler())]), s.num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), s.cat_cols),
    ])
    logistic = Pipeline([
        ('prep', prep_lr),
        ('model', LogisticRegression(solver='liblinear', max_iter=450,
                                     class_weight='balanced', random_state=SEED))
    ])
    # HistGradientBoosting: pemisahan kategorikal langsung pada kategori yang dienkode secara ordinal.
    prep_gb = ColumnTransformer([
        ('num', SimpleImputer(strategy='median'), s.num_cols),
        ('cat', Pipeline([
            ('impute', SimpleImputer(strategy='most_frequent')),
            ('ordinal', OrdinalEncoder(handle_unknown='use_encoded_value',
                                       unknown_value=-1))
        ]), s.cat_cols),
    ])
    categorical_mask = ([False] * len(s.num_cols)) + ([True] * len(s.cat_cols))
    boosting = Pipeline([
        ('prep', prep_gb),
        ('model', HistGradientBoostingClassifier(
            max_iter=120, max_leaf_nodes=15, learning_rate=0.08,
            l2_regularization=0.05, class_weight='balanced',
            categorical_features=categorical_mask, random_state=SEED))
    ])
    return {'LogisticRegression': logistic, 'HistGradientBoosting': boosting}


def find_threshold(y_true: pd.Series, scores: np.ndarray,
                   max_fpr: float = FPR_LIMIT) -> tuple[float, float, float]:
    """Memilih threshold dengan TPR tertinggi tanpa melewati batas FPR."""
    fpr, tpr, thresholds = roc_curve(y_true, scores, drop_intermediate=False)
    allowed = np.flatnonzero(fpr <= max_fpr + 1e-12)
    chosen = allowed[np.argmax(tpr[allowed])]  # Jika seri, pilih yang pertama agar FPR lebih rendah.
    threshold = float(thresholds[chosen])
    if not np.isfinite(threshold):
        threshold = float(np.nextafter(np.max(scores), np.inf))
    pred = np.asarray(scores) >= threshold
    # Gunakan tingkat operasional yang tepat, bukan tingkat ROC hasil interpolasi.
    fp = int(((np.asarray(y_true) == 0) & pred).sum())
    tp = int(((np.asarray(y_true) == 1) & pred).sum())
    actual_fpr = fp / int((np.asarray(y_true) == 0).sum())
    actual_tpr = tp / int((np.asarray(y_true) == 1).sum())
    assert actual_fpr <= max_fpr + 1e-12, 'Threshold selection breached FPR limit.'
    return threshold, actual_tpr, actual_fpr


def score_split(y_true: pd.Series, scores: np.ndarray, threshold: float) -> dict:
    """Menghitung metrik klasifikasi pada satu bagian data."""
    pred = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = map(int, confusion_matrix(y_true, pred, labels=[0, 1]).ravel())
    return {
        'n': len(y_true), 'fraud_n': int(np.asarray(y_true).sum()),
        'fraud_rate': float(np.mean(y_true)),
        'TP': tp, 'FP': fp, 'TN': tn, 'FN': fn,
        'TPR': float(tp / (tp + fn)) if tp + fn else 0.0,
        'FPR': float(fp / (fp + tn)) if fp + tn else 0.0,
        'fraud_precision': float(precision_score(y_true, pred, zero_division=0)),
        'roc_auc': float(roc_auc_score(y_true, scores)),
        'threshold': float(threshold),
    }


def train_candidates(s: DataSplits) -> tuple[dict[str, Pipeline], pd.DataFrame]:
    """Melatih seluruh kandidat model dan mengevaluasinya pada data pengembangan."""
    trained = {}
    metrics_rows = []
    for name, model in build_models(s).items():
        print(f'\nTraining: {name} ...', flush=True)
        start = time.perf_counter()
        model.fit(s.X_train, s.y_train)
        fit_secs = time.perf_counter() - start
        dev_scores = model.predict_proba(s.X_dev)[:, 1]
        threshold, dev_tpr, dev_fpr = find_threshold(s.y_dev, dev_scores)
        m = score_split(s.y_dev, dev_scores, threshold)
        trained[name] = model
        metrics_rows.append({'model': name, 'training_seconds': round(fit_secs, 1), **m})
        print(f'  dev TPR={dev_tpr:.2%}, FPR={dev_fpr:.2%}, threshold={threshold:.6f},'
              f' ROC-AUC={m["roc_auc"]:.4f}; train={fit_secs:.1f}s')
    table = pd.DataFrame(metrics_rows)
    return trained, table


def finalize(s: DataSplits, trained: dict[str, Pipeline], dev_results: pd.DataFrame,
             models_dir: Path, reports_dir: Path) -> dict:
    """Memilih model terbaik, menguji data final, lalu menyimpan model dan laporan."""
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    dev_results.to_csv(reports_dir / 'model_comparison_dev.csv', index=False)
    ranked = dev_results.sort_values(
        ['TPR', 'FPR', 'roc_auc'], ascending=[False, True, False])
    winner = ranked.iloc[0]
    name = str(winner['model'])
    threshold = float(winner['threshold'])
    model = trained[name]
    # JANGAN melatih ulang atau menyetel model menggunakan data bulan ke-3.
    test_scores = model.predict_proba(s.X_test)[:, 1]
    final = score_split(s.y_test, test_scores, threshold)
    dev = {k: (v.item() if isinstance(v, np.generic) else v)
           for k, v in winner.to_dict().items()}
    output = {
        'source': 'BAF Base.csv', 'months': [0, 1, 2, 3],
        'split': {'train_months': [0, 1], 'dev_month': 2, 'final_month': 3},
        'primary_metric': 'operational TPR with FPR <= 5% (threshold selected on dev)',
        'max_fpr': FPR_LIMIT, 'model_selected_on_dev': name,
        'dev': dev, 'final_month3': final,
        'final_fpr_within_limit': bool(final['FPR'] <= FPR_LIMIT),
        'dropped_constant_features': s.dropped_constant_cols,
        'cross_period_exact_duplicates_removed': {
            'dev': s.duplicates_removed_dev, 'final': s.duplicates_removed_test},
        'caveat': ('Month-3 FPR is an observed result, not guaranteed to be <= 5%. '
                   'Never adjust threshold using month-3 results.'),
    }
    artifact = {
        'pipeline': model, 'threshold': threshold,
        'feature_columns': s.feature_cols, 'numeric_columns': s.num_cols,
        'categorical_columns': s.cat_cols, 'selected_model': name,
        'training_months': [0, 1], 'decision_month': 2, 'seed': SEED,
    }
    model_path = models_dir / 'baf_model.joblib'
    joblib.dump(artifact, model_path, compress=3)
    reloaded = joblib.load(model_path)
    head = s.X_test.iloc[:min(300, len(s.X_test))]
    original_proba = model.predict_proba(head)[:, 1]
    loaded_proba = reloaded['pipeline'].predict_proba(
        head[reloaded['feature_columns']])[:, 1]
    assert np.allclose(original_proba, loaded_proba, rtol=1e-9, atol=1e-12)
    assert np.array_equal(original_proba >= threshold,
                          loaded_proba >= reloaded['threshold'])
    output['model_reload_test'] = 'PASS (probabilities and decisions identical)'

    # Visual ROC: kurva final hanya untuk laporan, JANGAN digunakan untuk memilih threshold.
    plt.figure(figsize=(7, 5))
    for title, y, X in [('Development (month 2)', s.y_dev, s.X_dev),
                        ('Final (month 3)', s.y_test, s.X_test)]:
        sc = model.predict_proba(X)[:, 1]
        fpr, tpr, _ = roc_curve(y, sc)
        plt.plot(fpr, tpr, label=title)
    plt.axvline(FPR_LIMIT, linestyle='--', label='FPR limit 5%')
    plt.xlim(0, 0.20); plt.ylim(0, 1)
    plt.xlabel('FPR'); plt.ylabel('TPR'); plt.title(f'ROC near operational region: {name}')
    plt.legend(); plt.tight_layout()
    plt.savefig(reports_dir / 'roc_dev_vs_final.png', dpi=160)
    plt.close()
    with (reports_dir / 'metrics.json').open('w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False, allow_nan=False)
    statement = ('MEMENUHI' if output['final_fpr_within_limit'] else 'MELAMPAUI')
    summary = '# Hasil Aktual — BAF Base (bulan 0–3)\n\n'
    summary += f'''Model terbaik pada bulan 2: **{name}**.\n\n'''
    summary += f'''Threshold ditetapkan pada bulan 2: **{threshold:.6f}**.\n\n'''
    summary += f'''| Evaluasi | TPR | FPR | TP | FP | FN | TN |\n|---|---:|---:|---:|---:|---:|---:|\n'''
    summary += (f'''| Development (bulan 2) | {dev['TPR']:.2%} | {dev['FPR']:.2%} | {dev['TP']} | {dev['FP']} | {dev['FN']} | {dev['TN']} |\n''')
    summary += (f'''| Final (bulan 3) | {final['TPR']:.2%} | {final['FPR']:.2%} | {final['TP']} | {final['FP']} | {final['FN']} | {final['TN']} |\n\n''')
    summary += (f'''Batas FPR <= 5% pada data final: **{statement}**.\n\n''')
    summary += ('Data final tidak dipakai untuk tuning. Jika FPR final > 5%, hasil tetap harus dilaporkan dan tidak boleh mengubah threshold setelah melihat bulan 3.\n\n')
    summary += (f'''Reload test: {output['model_reload_test']}.\n''')
    (reports_dir / 'HASIL_AKTUAL.md').write_text(summary, encoding='utf-8')
    print('\n=== EVALUASI FINAL (BULAN 3, JANGAN TUNING DI SINI) ===')
    print('Terpilih:', name, '| threshold:', round(threshold, 6))
    print('TPR:', f"{final['TPR']:.2%}", 'FPR:', f"{final['FPR']:.2%}")
    print('TP/FP/FN/TN:', final['TP'], final['FP'], final['FN'], final['TN'])
    print('Status FPR 5%:', statement)
    print('Reload model:', output['model_reload_test'])
    print('Hasil tersimpan:', reports_dir.resolve())
    return output


def run_all(root: str | Path = '.') -> dict:
    """Menjalankan seluruh alur pemuatan data, pelatihan, hingga evaluasi final."""
    root = Path(root)
    df = load_data(root / 'data' / 'Base.csv')
    audit_data(df, root / 'reports')
    split = make_splits(df)
    trained, comparison = train_candidates(split)
    print('\n=== PERBANDINGAN MODEL (HANYA DEVELOPMENT) ===')
    print(comparison[['model', 'TPR', 'FPR', 'roc_auc', 'training_seconds']].to_string(index=False))
    return finalize(split, trained, comparison, root / 'models', root / 'reports')

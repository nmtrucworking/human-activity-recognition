#!/usr/bin/env python3
"""
Reproducible controlled experimental pipeline for UCI-HAR (Topic 18).

Implements:
1. 2x2 factorial design (A: Original, B: Standardized, C: Selection Only,
   D: Standardized + Selection) for KNN and Random Forest with 5-fold
   StratifiedGroupKFold (leak-free by subject).
2. Fixed-hyperparameter 2x2 ablation to isolate preprocessing effects from
   hyperparameter tuning.
3. Feature selection method comparison (ANOVA F-test, Correlation Filter,
   Mutual Information) and expanded feature count k-sweep
   k in {15, 30, 60, 100, 120, 180, 250, 350, 450, 561}.
4. Rigorous computational cost benchmark protocol (repeated fit/predict
   timings with median/IQR, per-sample latency, peak RAM via tracemalloc,
   serialized model size, hardware & environment metadata).
5. Subject-level generalization analysis, subject-cluster bootstrap 95% CIs,
   and evidence-based error analysis on misclassified windows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import time
import tracemalloc
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
N_SPLITS = 5
LABELS = {
    1: "WALKING",
    2: "WALKING_UPSTAIRS",
    3: "WALKING_DOWNSTAIRS",
    4: "SITTING",
    5: "STANDING",
    6: "LAYING",
}
LABEL_VI = {
    "WALKING": "Đi bộ",
    "WALKING_UPSTAIRS": "Lên cầu thang",
    "WALKING_DOWNSTAIRS": "Xuống cầu thang",
    "SITTING": "Ngồi",
    "STANDING": "Đứng",
    "LAYING": "Nằm",
}
VARIANTS = ["original", "standardized", "selection_only", "scaled_selected"]
VARIANT_CODES = {
    "original": "A",
    "standardized": "B",
    "selection_only": "C",
    "scaled_selected": "D",
}
VARIANT_DISPLAY = {
    "original": "A: Gốc (561)",
    "standardized": "B: Chuẩn hóa (561)",
    "selection_only": "C: Chọn biến (không chuẩn hóa)",
    "scaled_selected": "D: Chuẩn hóa + Chọn biến",
}
K_SWEEP = [15, 30, 60, 100, 120, 180, 250, 350, 450, 561]
CORR_THRESHOLDS = [0.80, 0.85, 0.90, 0.95, 0.98, 0.99]

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs" / "training"
FIG_DIR = OUTPUT_DIR / "figures"
MODEL_DIR = OUTPUT_DIR / "models"
REPORT_FIG_DIR = ROOT / "reports" / "papers" / "figures"


class CorrelationThresholdSelector(BaseEstimator, TransformerMixin):
    """Leak-free correlation filter that removes redundant features |r| > threshold.

    When two features exceed the absolute Pearson correlation threshold on the
    training fold, the feature with the higher univariate ANOVA F-score is kept.
    """

    def __init__(self, threshold: float = 0.95):
        self.threshold = threshold

    def fit(self, X: Any, y: Any = None) -> "CorrelationThresholdSelector":
        X_arr = np.asarray(X, dtype=np.float64)
        n_features = X_arr.shape[1]
        if y is not None:
            scores, _ = f_classif(X_arr, y)
            scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            scores = np.var(X_arr, axis=0)

        order = np.argsort(-scores, kind="mergesort")
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.abs(np.corrcoef(X_arr, rowvar=False))
        corr = np.nan_to_num(corr, nan=0.0)

        kept: list[int] = []
        for idx in order:
            if not kept:
                kept.append(int(idx))
                continue
            if np.all(corr[idx, kept] <= self.threshold):
                kept.append(int(idx))

        kept.sort()
        self.selected_indices_ = np.array(kept, dtype=int)
        self.support_mask_ = np.zeros(n_features, dtype=bool)
        self.support_mask_[self.selected_indices_] = True
        self.n_features_in_ = n_features
        return self

    def transform(self, X: Any) -> Any:
        if isinstance(X, pd.DataFrame):
            return X.iloc[:, self.selected_indices_]
        return np.asarray(X)[:, self.selected_indices_]

    def get_support(self, indices: bool = False) -> np.ndarray:
        if indices:
            return self.selected_indices_.copy()
        return self.support_mask_.copy()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def get_hardware_info() -> dict[str, Any]:
    cpu_model = platform.processor() or platform.machine()
    ram_gb = None
    if platform.system() == "Darwin":
        try:
            cpu_model = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
        except Exception:
            pass
        try:
            mem_bytes = int(
                subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
            )
            ram_gb = round(mem_bytes / (1024**3), 2)
        except Exception:
            pass
    return {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "cpu_model": cpu_model,
        "logical_cores": os.cpu_count(),
        "ram_gb": ram_gb,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "joblib": joblib.__version__,
        "random_state": RANDOM_STATE,
    }


def load_data() -> tuple[
    pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame, np.ndarray, np.ndarray, list[str]
]:
    feature_info = pd.read_csv(
        DATA_DIR / "features.txt", sep=r"\s+", header=None, names=["id", "name"]
    )
    feature_names = [f"f{i:03d}_{name}" for i, name in zip(feature_info.id, feature_info.name)]

    X_train = pd.read_csv(DATA_DIR / "train/X_train.txt", sep=r"\s+", header=None)
    X_train.columns = feature_names
    y_train = pd.read_csv(DATA_DIR / "train/y_train.txt", header=None).iloc[:, 0].to_numpy()
    subjects_train = (
        pd.read_csv(DATA_DIR / "train/subject_train.txt", header=None).iloc[:, 0].to_numpy()
    )

    X_test = pd.read_csv(DATA_DIR / "test/X_test.txt", sep=r"\s+", header=None)
    X_test.columns = feature_names
    y_test = pd.read_csv(DATA_DIR / "test/y_test.txt", header=None).iloc[:, 0].to_numpy()
    subjects_test = (
        pd.read_csv(DATA_DIR / "test/subject_test.txt", header=None).iloc[:, 0].to_numpy()
    )

    assert X_train.shape == (7352, 561)
    assert X_test.shape == (2947, 561)
    assert np.intersect1d(subjects_train, subjects_test).size == 0
    assert np.isfinite(X_train.to_numpy()).all()
    assert np.isfinite(X_test.to_numpy()).all()
    assert set(y_train) == set(LABELS) and set(y_test) == set(LABELS)
    return X_train, y_train, subjects_train, X_test, y_test, subjects_test, feature_names


def build_factorial_search(
    family: str, variant: str, cv_splits: list[tuple[np.ndarray, np.ndarray]]
) -> GridSearchCV:
    use_scaler = variant in ("standardized", "scaled_selected")
    use_selection = variant in ("selection_only", "scaled_selected")

    scaler = StandardScaler() if use_scaler else "passthrough"
    selector = SelectKBest(score_func=f_classif) if use_selection else "passthrough"

    if family == "KNN":
        clf = KNeighborsClassifier(metric="euclidean", algorithm="brute", n_jobs=1)
        param_grid: dict[str, Any] = {
            "classifier__n_neighbors": [3, 7, 15],
            "classifier__weights": ["uniform", "distance"],
        }
    elif family == "RandomForest":
        clf = RandomForestClassifier(
            n_estimators=150,
            max_features="sqrt",
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
        param_grid = {
            "classifier__max_depth": [None, 20],
            "classifier__min_samples_leaf": [1, 2],
        }
    else:
        raise ValueError(f"Unknown family: {family}")

    if use_selection:
        param_grid["selection__k"] = [60, 120, 250, 350]

    pipe = Pipeline(
        [
            ("scaler", scaler),
            ("selection", selector),
            ("classifier", clf),
        ]
    )
    return GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring={"f1_macro": "f1_macro", "accuracy": "accuracy"},
        refit="f1_macro",
        cv=cv_splits,
        n_jobs=-1,
        return_train_score=False,
    )


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def benchmark_pipeline(
    pipe: Pipeline,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    model_path: Path,
    fit_repeats: int = 5,
    predict_repeats: int = 15,
) -> dict[str, Any]:
    """Single-threaded deterministic benchmark of fit time, predict time, RAM, and disk size."""
    # Ensure n_jobs=1 on classifier for deterministic single-thread benchmark
    bench_pipe = clone(pipe)
    if hasattr(bench_pipe.named_steps["classifier"], "n_jobs"):
        bench_pipe.named_steps["classifier"].n_jobs = 1

    # Warm-up fit
    warm = clone(bench_pipe)
    warm.fit(X_train, y_train)
    _ = warm.predict(X_test[:64])

    fit_times: list[float] = []
    fit_peaks_mb: list[float] = []
    fitted_pipe = None
    for _ in range(fit_repeats):
        est = clone(bench_pipe)
        tracemalloc.start()
        t0 = time.perf_counter()
        est.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        fit_times.append(elapsed)
        fit_peaks_mb.append(peak / (1024**2))
        fitted_pipe = est

    assert fitted_pipe is not None
    # Warm-up predict
    _ = fitted_pipe.predict(X_test)

    pred_times: list[float] = []
    pred_peaks_mb: list[float] = []
    for _ in range(predict_repeats):
        tracemalloc.start()
        t0 = time.perf_counter()
        _ = fitted_pipe.predict(X_test)
        elapsed = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        pred_times.append(elapsed)
        pred_peaks_mb.append(peak / (1024**2))

    fit_arr = np.array(fit_times)
    pred_arr = np.array(pred_times)
    size_bytes = model_path.stat().st_size

    return {
        "fit_median_s": float(np.median(fit_arr)),
        "fit_iqr_s": float(np.percentile(fit_arr, 75) - np.percentile(fit_arr, 25)),
        "fit_mean_s": float(np.mean(fit_arr)),
        "fit_std_s": float(np.std(fit_arr, ddof=1)),
        "fit_peak_ram_mb": float(np.median(fit_peaks_mb)),
        "predict_median_ms": float(np.median(pred_arr) * 1000.0),
        "predict_iqr_ms": float((np.percentile(pred_arr, 75) - np.percentile(pred_arr, 25)) * 1000.0),
        "predict_mean_ms": float(np.mean(pred_arr) * 1000.0),
        "predict_std_ms": float(np.std(pred_arr, ddof=1) * 1000.0),
        "latency_per_window_ms": float(np.median(pred_arr) * 1000.0 / len(X_test)),
        "predict_peak_ram_mb": float(np.median(pred_peaks_mb)),
        "model_size_kb": float(size_bytes / 1024.0),
        "fit_repeats": fit_repeats,
        "predict_repeats": predict_repeats,
        "n_jobs": 1,
    }


def subject_cluster_bootstrap(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    subjects: np.ndarray,
    n_boot: int = 1000,
    seed: int = RANDOM_STATE,
) -> dict[str, float]:
    """Cluster bootstrap resampling test subjects with replacement."""
    rng = np.random.default_rng(seed)
    unique_subjs = np.unique(subjects)
    subj_indices = {s: np.where(subjects == s)[0] for s in unique_subjs}

    accs = np.empty(n_boot, dtype=np.float64)
    f1s = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sampled = rng.choice(unique_subjs, size=len(unique_subjs), replace=True)
        idx = np.concatenate([subj_indices[s] for s in sampled])
        accs[b] = accuracy_score(y_true[idx], y_pred[idx])
        f1s[b] = f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0)

    return {
        "boot_acc_mean": float(np.mean(accs)),
        "boot_acc_ci_low": float(np.percentile(accs, 2.5)),
        "boot_acc_ci_high": float(np.percentile(accs, 97.5)),
        "boot_f1_mean": float(np.mean(f1s)),
        "boot_f1_ci_low": float(np.percentile(f1s, 2.5)),
        "boot_f1_ci_high": float(np.percentile(f1s, 97.5)),
        "n_boot": n_boot,
    }


def paired_subject_bootstrap_diff(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    subjects: np.ndarray,
    n_boot: int = 1000,
    seed: int = RANDOM_STATE,
) -> dict[str, float]:
    """Cluster bootstrap 95% CI for F1_macro(B) - F1_macro(A) across subjects."""
    rng = np.random.default_rng(seed)
    unique_subjs = np.unique(subjects)
    subj_indices = {s: np.where(subjects == s)[0] for s in unique_subjs}

    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sampled = rng.choice(unique_subjs, size=len(unique_subjs), replace=True)
        idx = np.concatenate([subj_indices[s] for s in sampled])
        f1_a = f1_score(y_true[idx], pred_a[idx], average="macro", zero_division=0)
        f1_b = f1_score(y_true[idx], pred_b[idx], average="macro", zero_division=0)
        diffs[b] = f1_b - f1_a

    obs_diff = float(
        f1_score(y_true, pred_b, average="macro", zero_division=0)
        - f1_score(y_true, pred_a, average="macro", zero_division=0)
    )
    return {
        "delta_f1_macro": obs_diff,
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "prob_positive": float(np.mean(diffs > 0.0)),
    }


def run_fixed_hp_ablation(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    fixed_k: int = 250,
) -> pd.DataFrame:
    """Isolate StandardScaler and Feature Selection effects with fixed hyperparameters."""
    rows = []
    for family in ["KNN", "RandomForest"]:
        for variant in VARIANTS:
            use_scaler = variant in ("standardized", "scaled_selected")
            use_selection = variant in ("selection_only", "scaled_selected")
            if family == "KNN":
                clf = KNeighborsClassifier(
                    n_neighbors=15, weights="distance", metric="euclidean", algorithm="brute", n_jobs=1
                )
            else:
                clf = RandomForestClassifier(
                    n_estimators=150,
                    max_depth=20,
                    min_samples_leaf=1,
                    max_features="sqrt",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                )
            pipe = Pipeline(
                [
                    ("scaler", StandardScaler() if use_scaler else "passthrough"),
                    (
                        "selection",
                        SelectKBest(score_func=f_classif, k=fixed_k) if use_selection else "passthrough",
                    ),
                    ("classifier", clf),
                ]
            )
            fold_f1s = []
            for tr_idx, val_idx in cv_splits:
                est = clone(pipe)
                est.fit(X_train[tr_idx], y_train[tr_idx])
                p_val = est.predict(X_train[val_idx])
                fold_f1s.append(f1_score(y_train[val_idx], p_val, average="macro", zero_division=0))

            pipe.fit(X_train, y_train)
            p_test = pipe.predict(X_test)
            m = evaluate_predictions(y_test, p_test)
            rows.append(
                {
                    "family": family,
                    "variant": variant,
                    "code": VARIANT_CODES[variant],
                    "n_features": fixed_k if use_selection else X_train.shape[1],
                    "cv_f1_mean": float(np.mean(fold_f1s)),
                    "cv_f1_std": float(np.std(fold_f1s, ddof=1)),
                    "test_accuracy": m["accuracy"],
                    "test_f1_macro": m["f1_macro"],
                    "test_precision_macro": m["precision_macro"],
                    "test_recall_macro": m["recall_macro"],
                }
            )
    return pd.DataFrame(rows)


def run_feature_selection_study(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare ANOVA F-test, Mutual Information, and Correlation Filter across k & thresholds."""
    print("[Study] Computing fold-wise ANOVA & Mutual Information rankings (leak-free, parallel)...")
    fold_rankings: dict[str, list[np.ndarray]] = {"ANOVA": [], "MutualInfo": []}
    for tr_idx, _ in cv_splits:
        f_scores, _ = f_classif(X_train[tr_idx], y_train[tr_idx])
        f_scores = np.nan_to_num(f_scores, nan=0.0)
        fold_rankings["ANOVA"].append(np.argsort(-f_scores, kind="mergesort"))

    def _compute_mi_rank(X_sub: np.ndarray, y_sub: np.ndarray) -> np.ndarray:
        mi = mutual_info_classif(X_sub, y_sub, random_state=RANDOM_STATE)
        mi = np.nan_to_num(mi, nan=0.0)
        return np.argsort(-mi, kind="mergesort")

    t0 = time.perf_counter()
    mi_tasks = [(X_train[tr_idx], y_train[tr_idx]) for tr_idx, _ in cv_splits] + [(X_train, y_train)]
    mi_results = joblib.Parallel(n_jobs=-1)(
        joblib.delayed(_compute_mi_rank)(Xs, ys) for Xs, ys in mi_tasks
    )
    fold_rankings["MutualInfo"] = list(mi_results[:-1])

    f_full, _ = f_classif(X_train, y_train)
    f_full = np.nan_to_num(f_full, nan=0.0)
    full_rankings = {
        "ANOVA": np.argsort(-f_full, kind="mergesort"),
        "MutualInfo": mi_results[-1],
    }
    print(f"  Parallel MI (5 folds + full train) computed in {time.perf_counter() - t0:.1f}s")

    sweep_rows = []
    for method in ["ANOVA", "MutualInfo"]:
        for k in K_SWEEP:
            for family in ["KNN", "RandomForest"]:
                if family == "KNN":
                    cv_clf_factory = lambda: KNeighborsClassifier(
                        n_neighbors=15, weights="distance", metric="euclidean", algorithm="brute", n_jobs=-1
                    )
                    bench_clf_factory = lambda: KNeighborsClassifier(
                        n_neighbors=15, weights="distance", metric="euclidean", algorithm="brute", n_jobs=1
                    )
                else:
                    cv_clf_factory = lambda: RandomForestClassifier(
                        n_estimators=150,
                        max_depth=20,
                        min_samples_leaf=1,
                        max_features="sqrt",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    )
                    bench_clf_factory = lambda: RandomForestClassifier(
                        n_estimators=150,
                        max_depth=20,
                        min_samples_leaf=1,
                        max_features="sqrt",
                        random_state=RANDOM_STATE,
                        n_jobs=1,
                    )

                fold_f1s = []
                for f_idx, (tr_idx, val_idx) in enumerate(cv_splits):
                    cols = fold_rankings[method][f_idx][:k]
                    clf = cv_clf_factory()
                    clf.fit(X_train[tr_idx][:, cols], y_train[tr_idx])
                    p_val = clf.predict(X_train[val_idx][:, cols])
                    fold_f1s.append(f1_score(y_train[val_idx], p_val, average="macro", zero_division=0))

                # Full train fit (multi-core fit, single-threaded predict timing)
                cols_full = full_rankings[method][:k]
                clf_full = cv_clf_factory()
                t0 = time.perf_counter()
                clf_full.fit(X_train[:, cols_full], y_train)
                fit_s = time.perf_counter() - t0
                if hasattr(clf_full, "n_jobs"):
                    clf_full.n_jobs = 1

                p_times = []
                y_pred = None
                for _ in range(5):
                    t0 = time.perf_counter()
                    y_pred = clf_full.predict(X_test[:, cols_full])
                    p_times.append((time.perf_counter() - t0) * 1000.0)
                assert y_pred is not None
                m = evaluate_predictions(y_test, y_pred)

                tmp_path = MODEL_DIR / "_tmp_sweep.joblib"
                joblib.dump(clf_full, tmp_path)
                size_kb = tmp_path.stat().st_size / 1024.0
                tmp_path.unlink(missing_ok=True)

                sweep_rows.append(
                    {
                        "method": method,
                        "family": family,
                        "k": k,
                        "cv_f1_mean": float(np.mean(fold_f1s)),
                        "cv_f1_std": float(np.std(fold_f1s, ddof=1)),
                        "test_accuracy": m["accuracy"],
                        "test_f1_macro": m["f1_macro"],
                        "fit_s": float(fit_s),
                        "predict_median_ms": float(np.median(p_times)),
                        "model_size_kb": float(size_kb),
                    }
                )

    # Correlation filter sweep
    print("[Study] Running CorrelationThresholdSelector across thresholds...")
    corr_rows = []
    for thr in CORR_THRESHOLDS:
        for family in ["KNN", "RandomForest"]:
            if family == "KNN":
                clf_factory = lambda: KNeighborsClassifier(
                    n_neighbors=15, weights="distance", metric="euclidean", algorithm="brute", n_jobs=-1
                )
            else:
                clf_factory = lambda: RandomForestClassifier(
                    n_estimators=150,
                    max_depth=20,
                    min_samples_leaf=1,
                    max_features="sqrt",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                )

            fold_f1s = []
            fold_ks = []
            for tr_idx, val_idx in cv_splits:
                sel = CorrelationThresholdSelector(threshold=thr)
                X_tr_sel = sel.fit_transform(X_train[tr_idx], y_train[tr_idx])
                X_va_sel = sel.transform(X_train[val_idx])
                fold_ks.append(X_tr_sel.shape[1])
                clf = clf_factory()
                clf.fit(X_tr_sel, y_train[tr_idx])
                p_val = clf.predict(X_va_sel)
                fold_f1s.append(f1_score(y_train[val_idx], p_val, average="macro", zero_division=0))

            pipe_corr = Pipeline(
                [("selection", CorrelationThresholdSelector(threshold=thr)), ("classifier", clf_factory())]
            )
            t0 = time.perf_counter()
            pipe_corr.fit(X_train, y_train)
            fit_s = time.perf_counter() - t0
            if hasattr(pipe_corr.named_steps["classifier"], "n_jobs"):
                pipe_corr.named_steps["classifier"].n_jobs = 1
            n_kept = int(pipe_corr.named_steps["selection"].get_support().sum())

            p_times = []
            y_pred = None
            for _ in range(5):
                t0 = time.perf_counter()
                y_pred = pipe_corr.predict(X_test)
                p_times.append((time.perf_counter() - t0) * 1000.0)
            assert y_pred is not None
            m = evaluate_predictions(y_test, y_pred)

            tmp_path = MODEL_DIR / "_tmp_corr.joblib"
            joblib.dump(pipe_corr, tmp_path)
            size_kb = tmp_path.stat().st_size / 1024.0
            tmp_path.unlink(missing_ok=True)

            corr_rows.append(
                {
                    "method": "CorrelationFilter",
                    "threshold": thr,
                    "family": family,
                    "n_features_full": n_kept,
                    "n_features_cv_mean": float(np.mean(fold_ks)),
                    "cv_f1_mean": float(np.mean(fold_f1s)),
                    "cv_f1_std": float(np.std(fold_f1s, ddof=1)),
                    "test_accuracy": m["accuracy"],
                    "test_f1_macro": m["f1_macro"],
                    "fit_s": float(fit_s),
                    "predict_median_ms": float(np.median(p_times)),
                    "model_size_kb": float(size_kb),
                }
            )

    return pd.DataFrame(sweep_rows), pd.DataFrame(corr_rows)


def build_error_evidence(
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    experiment_name: str,
) -> pd.DataFrame:
    """Compare key physical feature medians for correctly vs misclassified windows."""
    # Map clean names to unique column names
    target_suffixes = [
        "tGravityAcc-mean()-X",
        "tGravityAcc-mean()-Y",
        "tGravityAcc-mean()-Z",
        "tBodyAccMag-mean()",
        "tBodyAccJerkMag-mean()",
        "fBodyAcc-meanFreq()-X",
        "angle(X,gravityMean)",
        "angle(Y,gravityMean)",
    ]
    col_map = {}
    for suf in target_suffixes:
        matches = [c for c in X_test.columns if c.endswith("_" + suf)]
        if matches:
            col_map[suf] = matches[0]

    pairs = [
        (4, 5, "SITTING", "STANDING"),
        (5, 4, "STANDING", "SITTING"),
        (3, 2, "WALKING_DOWNSTAIRS", "WALKING_UPSTAIRS"),
        (2, 1, "WALKING_UPSTAIRS", "WALKING"),
    ]
    rows = []
    for actual_id, pred_id, actual_name, pred_name in pairs:
        mask_err = (y_test == actual_id) & (y_pred == pred_id)
        mask_ok_actual = (y_test == actual_id) & (y_pred == actual_id)
        mask_ok_pred = (y_test == pred_id) & (y_pred == pred_id)
        if mask_err.sum() == 0:
            continue
        for suf, col in col_map.items():
            rows.append(
                {
                    "experiment": experiment_name,
                    "actual": actual_name,
                    "predicted": pred_name,
                    "n_errors": int(mask_err.sum()),
                    "feature": suf,
                    "median_correct_actual": float(X_test.loc[mask_ok_actual, col].median()),
                    "median_misclassified": float(X_test.loc[mask_err, col].median()),
                    "median_correct_predicted": float(X_test.loc[mask_ok_pred, col].median()),
                }
            )
    return pd.DataFrame(rows)


def generate_figures(
    test_df: pd.DataFrame,
    cv_df: pd.DataFrame,
    sweep_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    subject_df: pd.DataFrame,
    matrices: dict[str, np.ndarray],
    champion_ids: dict[str, str],
) -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    palette = {"KNN": "#2563EB", "RandomForest": "#059669"}

    # 1. Test comparison (2x2 factorial)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    for ax, metric, title, ylabel in zip(
        axes,
        ["accuracy", "f1_macro"],
        ["Độ chính xác (Accuracy) trên tập kiểm tra", "F1 trung bình vĩ mô trên tập kiểm tra"],
        ["Độ chính xác (tỷ lệ)", "F1 trung bình vĩ mô (tỷ lệ)"],
    ):
        piv = test_df.pivot(index="variant", columns="family", values=metric).reindex(VARIANTS)
        piv.index = [VARIANT_DISPLAY[v] for v in piv.index]
        piv.plot.bar(ax=ax, color=[palette[c] for c in piv.columns], rot=14, width=0.68)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Cấu hình đối chứng (nhân tố 2×2)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0.84, 0.96)
        ax.legend(title="Mô hình")
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    fig.savefig(FIG_DIR / "01_test_comparison.png", dpi=220)
    plt.close(fig)

    # 2. Grouped CV comparison
    fig, ax = plt.subplots(figsize=(9.5, 4.8), layout="constrained")
    x = np.arange(len(VARIANTS))
    width = 0.35
    for idx, family in enumerate(["KNN", "RandomForest"]):
        sub = cv_df[cv_df["family"] == family].set_index("variant").reindex(VARIANTS)
        offset = -width / 2 if idx == 0 else width / 2
        bars = ax.bar(
            x + offset,
            sub["cv_f1_mean"],
            width,
            yerr=sub["cv_f1_std"],
            capsize=4,
            label=family,
            color=palette[family],
            alpha=0.9,
        )
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=3)
    ax.set_xticks(x)
    ax.set_xticklabels([VARIANT_DISPLAY[v] for v in VARIANTS], rotation=12, ha="right")
    ax.set_xlabel("Cấu hình đối chứng (nhân tố 2×2)")
    ax.set_ylabel("F1 trung bình vĩ mô (5-fold theo đối tượng)")
    ax.set_title("Kết quả kiểm định chéo phân tầng theo đối tượng (Trung bình ± Độ lệch chuẩn)", fontweight="bold")
    ax.set_ylim(0.82, 0.98)
    ax.legend(title="Mô hình")
    fig.savefig(FIG_DIR / "02_grouped_cv.png", dpi=220)
    plt.close(fig)

    # 3 & 4. Confusion matrices (counts & percent) + individual report figures
    vi_short = ["Đi bộ", "Lên thang", "Xuống thang", "Ngồi", "Đứng", "Nằm"]
    for normalized, fname in [(False, "03_confusion_counts.png"), (True, "04_confusion_percent.png")]:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained")
        for ax, (family, exp_name) in zip(axes, champion_ids.items()):
            mat = matrices[exp_name]
            vals = mat / mat.sum(axis=1, keepdims=True) * 100.0 if normalized else mat
            fmt = ".1f" if normalized else "d"
            sns.heatmap(
                vals,
                annot=True,
                fmt=fmt,
                cmap="Blues",
                xticklabels=vi_short,
                yticklabels=vi_short,
                ax=ax,
                cbar=True,
            )
            ax.set_title(f"{exp_name} ({'Tỷ lệ % theo lớp thực' if normalized else 'Số cửa sổ'})", fontweight="bold")
            ax.set_xlabel("Hoạt động dự đoán")
            ax.set_ylabel("Hoạt động thực tế")
        fig.savefig(FIG_DIR / fname, dpi=220)
        plt.close(fig)

    # Individual normalized confusion matrices for LaTeX report
    for family, report_name in [("KNN", "confusion-knn.png"), ("RandomForest", "confusion-rf.png")]:
        exp_name = champion_ids[family]
        mat = matrices[exp_name]
        pct = mat / mat.sum(axis=1, keepdims=True) * 100.0
        fig, ax = plt.subplots(figsize=(6.8, 5.4), layout="constrained")
        annot = np.empty_like(mat, dtype=object)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                annot[i, j] = f"{mat[i, j]}\n({pct[i, j]:.1f}%)"
        sns.heatmap(
            pct,
            annot=annot,
            fmt="",
            cmap="Blues",
            xticklabels=vi_short,
            yticklabels=vi_short,
            ax=ax,
            vmin=0,
            vmax=100,
            cbar_kws={"label": "Tỷ lệ trong lớp thực tế (%)"},
        )
        ax.set_title(f"Ma trận nhầm lẫn trên tập kiểm tra ({exp_name})", fontweight="bold")
        ax.set_xlabel("Hoạt động dự đoán")
        ax.set_ylabel("Hoạt động thực tế")
        fig.savefig(REPORT_FIG_DIR / report_name, dpi=220)
        plt.close(fig)

    # 5. Per-subject Macro-F1
    fig, ax = plt.subplots(figsize=(10.5, 4.8), layout="constrained")
    champ_sub = subject_df[subject_df["experiment"].isin(champion_ids.values())]
    piv_s = champ_sub.pivot(index="subject", columns="family", values="f1_macro")
    piv_s.index = [f"Người {int(s):02d}" for s in piv_s.index]
    piv_s.plot.bar(ax=ax, color=[palette[c] for c in piv_s.columns], width=0.7, rot=0)
    ax.set_title("Chỉ số F1 trung bình vĩ mô theo từng đối tượng trong tập kiểm tra", fontweight="bold")
    ax.set_xlabel("Mã định danh đối tượng kiểm tra")
    ax.set_ylabel("F1 trung bình vĩ mô (tỷ lệ)")
    ax.set_ylim(0.75, 1.03)
    ax.legend(title="Mô hình được chọn")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=7.5, padding=2)
    fig.savefig(FIG_DIR / "06_per_subject_f1.png", dpi=220)
    shutil.copy2(FIG_DIR / "06_per_subject_f1.png", REPORT_FIG_DIR / "per-subject-f1.png")
    plt.close(fig)

    # 6. Feature count k-sweep trade-off curve (Macro-F1 & Predict Latency)
    method_vi = {"ANOVA": "Kiểm định F (ANOVA)", "MutualInfo": "Thông tin tương hỗ"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    for method, ls in [("ANOVA", "-"), ("MutualInfo", "--")]:
        for family, marker in [("KNN", "o"), ("RandomForest", "s")]:
            sub = sweep_df[(sweep_df["method"] == method) & (sweep_df["family"] == family)].sort_values("k")
            axes[0].plot(
                sub["k"],
                sub["test_f1_macro"],
                linestyle=ls,
                marker=marker,
                color=palette[family],
                label=f"{family} — {method_vi[method]}",
                linewidth=1.8,
            )
            axes[1].plot(
                sub["k"],
                sub["predict_median_ms"],
                linestyle=ls,
                marker=marker,
                color=palette[family],
                label=f"{family} — {method_vi[method]}",
                linewidth=1.8,
            )
    for family, marker in [("KNN", "^"), ("RandomForest", "D")]:
        csub = corr_df[corr_df["family"] == family].sort_values("n_features_full")
        axes[0].scatter(
            csub["n_features_full"],
            csub["test_f1_macro"],
            marker=marker,
            s=55,
            edgecolors="black",
            color=palette[family],
            zorder=5,
            label=f"{family} — Bộ lọc tương quan",
        )
    axes[0].set_title("Quan hệ giữa số lượng đặc trưng và F1 trung bình vĩ mô", fontweight="bold")
    axes[0].set_xlabel("Số lượng đặc trưng được giữ lại (k)")
    axes[0].set_ylabel("F1 trung bình vĩ mô trên tập kiểm tra")
    axes[0].set_ylim(0.74, 0.95)
    axes[0].legend(fontsize=8, ncol=1)

    axes[1].set_title("Quan hệ giữa số lượng đặc trưng và thời gian dự đoán", fontweight="bold")
    axes[1].set_xlabel("Số lượng đặc trưng được giữ lại (k)")
    axes[1].set_ylabel("Thời gian dự đoán trung vị trên 2.947 cửa sổ (ms)")
    axes[1].legend(fontsize=8)

    fig.savefig(FIG_DIR / "07_k_sweep_tradeoff.png", dpi=220)
    shutil.copy2(FIG_DIR / "07_k_sweep_tradeoff.png", REPORT_FIG_DIR / "k-sweep-tradeoff.png")
    plt.close(fig)

    # Copy EDA figures expected by LaTeX report
    eda_fig_dir = ROOT / "outputs" / "eda" / "figures"
    copy_map = {
        eda_fig_dir / "01_class_distribution.png": REPORT_FIG_DIR / "class-distribution.png",
        eda_fig_dir / "06_correlation.png": REPORT_FIG_DIR / "correlation.png",
        eda_fig_dir / "05_iqr_outliers.png": REPORT_FIG_DIR / "iqr-outliers.png",
        eda_fig_dir / "09_pca_variance.png": REPORT_FIG_DIR / "pca-variance.png",
        FIG_DIR / "01_test_comparison.png": REPORT_FIG_DIR / "test-comparison-2x2.png",
        FIG_DIR / "02_grouped_cv.png": REPORT_FIG_DIR / "grouped-cv-2x2.png",
    }
    for src, dst in copy_map.items():
        if src.exists():
            shutil.copy2(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing Stage 1 & 2 factorial artifacts if all 8 models and CSVs exist.",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_FIG_DIR.mkdir(parents=True, exist_ok=True)

    hw_info = get_hardware_info()
    print("=== UCI-HAR Reproducible Experiment Suite ===")
    print(json.dumps(hw_info, indent=2))

    X_train, y_train, subjects_train, X_test, y_test, subjects_test, feature_names = load_data()
    X_train_np = X_train.to_numpy(dtype=np.float64)
    X_test_np = X_test.to_numpy(dtype=np.float64)

    # Save feature_names.json
    (OUTPUT_DIR / "feature_names.json").write_text(
        json.dumps(feature_names, indent=2), encoding="utf-8"
    )

    # 1. StratifiedGroupKFold (5 folds by subject)
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS)
    cv_splits = list(sgkf.split(X_train_np, y_train, groups=subjects_train))
    cv_folds_info = []
    for fold_idx, (tr_idx, val_idx) in enumerate(cv_splits, start=1):
        tr_subjs = sorted(int(s) for s in np.unique(subjects_train[tr_idx]))
        val_subjs = sorted(int(s) for s in np.unique(subjects_train[val_idx]))
        assert set(tr_subjs).isdisjoint(val_subjs), f"Subject leakage in fold {fold_idx}"
        counts = {str(k): int(np.sum(y_train[val_idx] == k)) for k in range(1, 7)}
        cv_folds_info.append(
            {
                "fold": fold_idx,
                "train_subjects": tr_subjs,
                "validation_subjects": val_subjs,
                "n_train_rows": int(len(tr_idx)),
                "n_val_rows": int(len(val_idx)),
                "validation_class_counts": counts,
            }
        )
    (OUTPUT_DIR / "cv_subjects.json").write_text(
        json.dumps(cv_folds_info, indent=2), encoding="utf-8"
    )

    # 2. 2x2 Factorial Grid Search (8 configs)
    can_resume = (
        args.resume
        and (OUTPUT_DIR / "cv_results.csv").exists()
        and (OUTPUT_DIR / "test_results.csv").exists()
        and (OUTPUT_DIR / "computational_benchmark.csv").exists()
        and (OUTPUT_DIR / "subject_metrics.csv").exists()
        and (OUTPUT_DIR / "selection_before_test.json").exists()
        and all((MODEL_DIR / f"{f}_{v}.joblib").exists() for f in ["KNN", "RandomForest"] for v in VARIANTS)
    )

    if can_resume:
        print("\n[1-2/5] Resuming from verified Stage 1 & 2 artifacts on disk...")
        cv_df = pd.read_csv(OUTPUT_DIR / "cv_results.csv")
        test_df = pd.read_csv(OUTPUT_DIR / "test_results.csv")
        bench_df = pd.read_csv(OUTPUT_DIR / "computational_benchmark.csv")
        subject_df = pd.read_csv(OUTPUT_DIR / "subject_metrics.csv")
        selection_before_test = json.loads(
            (OUTPUT_DIR / "selection_before_test.json").read_text(encoding="utf-8")
        )
        family_champions = selection_before_test["family_champions"]
        overall_champion = selection_before_test["overall_champion"]

        dummy = DummyClassifier(strategy="most_frequent")
        dummy.fit(X_train_np, y_train)
        dummy_metrics = evaluate_predictions(y_test, dummy.predict(X_test_np))

        preds_map = {}
        matrices = {}
        loaded_pipes = {}
        for fam in ["KNN", "RandomForest"]:
            for var in VARIANTS:
                exp_name = f"{fam}_{var}"
                pipe = joblib.load(MODEL_DIR / f"{exp_name}.joblib")
                loaded_pipes[exp_name] = pipe
                yp = pipe.predict(X_test_np)
                preds_map[exp_name] = yp
                matrices[exp_name] = confusion_matrix(y_test, yp, labels=list(range(1, 7)))

        test_rows = test_df.to_dict(orient="records")
        for family in ["KNN", "RandomForest"]:
            for variant in ["selection_only", "scaled_selected"]:
                exp_name = f"{family}_{variant}"
                sel = loaded_pipes[exp_name].named_steps["selection"]
                mask = sel.get_support()
                df_sel = pd.DataFrame(
                    {
                        "feature": np.array(feature_names)[mask],
                        "anova_f": sel.scores_[mask],
                        "p_value": sel.pvalues_[mask],
                    }
                ).sort_values("anova_f", ascending=False)
                df_sel.to_csv(OUTPUT_DIR / f"selected_features_{exp_name}.csv", index=False)
    else:
        print("\n[1/5] Running 2x2 factorial GridSearchCV (8 configs x 5 folds)...")
        searches: dict[str, GridSearchCV] = {}
        cv_rows = []
        cv_fold_rows = []
        for family in ["KNN", "RandomForest"]:
            for variant in VARIANTS:
                exp_name = f"{family}_{variant}"
                t0 = time.perf_counter()
                search = build_factorial_search(family, variant, cv_splits)
                search.fit(X_train_np, y_train)
                gs_seconds = time.perf_counter() - t0
                searches[exp_name] = search

                best_idx = search.best_index_
                best_params = search.best_params_
                n_feat = int(best_params.get("selection__k", X_train_np.shape[1]))
                cv_f1_mean = float(search.cv_results_["mean_test_f1_macro"][best_idx])
                cv_f1_std = float(search.cv_results_["std_test_f1_macro"][best_idx])
                cv_acc_mean = float(search.cv_results_["mean_test_accuracy"][best_idx])
                cv_acc_std = float(search.cv_results_["std_test_accuracy"][best_idx])

                pd.DataFrame(search.cv_results_).to_csv(OUTPUT_DIR / f"grid_{exp_name}.csv", index=False)

                for f_i in range(N_SPLITS):
                    cv_fold_rows.append(
                        {
                            "experiment": exp_name,
                            "family": family,
                            "variant": variant,
                            "code": VARIANT_CODES[variant],
                            "fold": f_i + 1,
                            "f1_macro": float(search.cv_results_[f"split{f_i}_test_f1_macro"][best_idx]),
                            "accuracy": float(search.cv_results_[f"split{f_i}_test_accuracy"][best_idx]),
                        }
                    )

                cv_rows.append(
                    {
                        "experiment": exp_name,
                        "family": family,
                        "variant": variant,
                        "code": VARIANT_CODES[variant],
                        "n_features": n_feat,
                        "best_params": json.dumps(best_params, sort_keys=True),
                        "cv_f1_mean": cv_f1_mean,
                        "cv_f1_std": cv_f1_std,
                        "cv_acc_mean": cv_acc_mean,
                        "cv_acc_std": cv_acc_std,
                        "gridsearch_seconds": float(gs_seconds),
                    }
                )
                print(
                    f"  {exp_name:30s} | k={n_feat:3d} | CV F1={cv_f1_mean:.4f}±{cv_f1_std:.4f} | "
                    f"GS={gs_seconds:.1f}s | {best_params}"
                )

        cv_df = pd.DataFrame(cv_rows)
        cv_df.to_csv(OUTPUT_DIR / "cv_results.csv", index=False)
        pd.DataFrame(cv_fold_rows).to_csv(OUTPUT_DIR / "cv_folds.csv", index=False)

        def pick_champion(df: pd.DataFrame) -> str:
            ordered = df.sort_values(
                by=["cv_f1_mean", "n_features", "experiment"], ascending=[False, True, True]
            )
            return str(ordered.iloc[0]["experiment"])

        family_champions = {
            fam: pick_champion(cv_df[cv_df["family"] == fam]) for fam in ["KNN", "RandomForest"]
        }
        overall_champion = pick_champion(cv_df)
        selection_before_test = {
            "criterion": "mean 5-fold StratifiedGroupKFold macro-F1; tie: fewer features then experiment ID",
            "family_champions": family_champions,
            "overall_champion": overall_champion,
            "experiments": cv_df[
                ["experiment", "code", "n_features", "best_params", "cv_f1_mean", "cv_f1_std"]
            ].to_dict(orient="records"),
        }
        (OUTPUT_DIR / "selection_before_test.json").write_text(
            json.dumps(selection_before_test, indent=2), encoding="utf-8"
        )
        print(f"  -> Champions (selected before test): {family_champions}, overall={overall_champion}")

        print("\n[2/5] Evaluating on test set & running single-threaded computational benchmarks...")
        dummy = DummyClassifier(strategy="most_frequent")
        dummy.fit(X_train_np, y_train)
        dummy_pred = dummy.predict(X_test_np)
        dummy_metrics = evaluate_predictions(y_test, dummy_pred)

        test_rows = []
        bench_rows = []
        subject_rows = []
        error_pair_rows = []
        matrices = {}
        preds_map = {}

        for row in cv_rows:
            exp_name = row["experiment"]
            family = row["family"]
            variant = row["variant"]
            best_pipe = searches[exp_name].best_estimator_

            model_path = MODEL_DIR / f"{exp_name}.joblib"
            joblib.dump(best_pipe, model_path)
            if exp_name == overall_champion:
                joblib.dump(best_pipe, MODEL_DIR / "chosen_model.joblib")

            reloaded = joblib.load(model_path)
            y_pred = best_pipe.predict(X_test_np)
            y_pred_reloaded = reloaded.predict(X_test_np)
            assert np.array_equal(y_pred, y_pred_reloaded), f"Reload mismatch for {exp_name}"
            preds_map[exp_name] = y_pred

            m = evaluate_predictions(y_test, y_pred)
            boot = subject_cluster_bootstrap(y_test, y_pred, subjects_test, n_boot=1000)
            bench = benchmark_pipeline(best_pipe, X_train_np, y_train, X_test_np, model_path, fit_repeats=3)

            mat = confusion_matrix(y_test, y_pred, labels=list(range(1, 7)))
            matrices[exp_name] = mat
            pd.DataFrame(
                mat, index=[LABELS[i] for i in range(1, 7)], columns=[LABELS[i] for i in range(1, 7)]
            ).to_csv(OUTPUT_DIR / f"confusion_{exp_name}.csv")

            rep = classification_report(
                y_test,
                y_pred,
                labels=list(range(1, 7)),
                target_names=[LABELS[i] for i in range(1, 7)],
                output_dict=True,
                zero_division=0,
            )
            pd.DataFrame(rep).T.to_csv(OUTPUT_DIR / f"classification_report_{exp_name}.csv")

            for s in sorted(np.unique(subjects_test)):
                smask = subjects_test == s
                sm = evaluate_predictions(y_test[smask], y_pred[smask])
                subject_rows.append(
                    {
                        "experiment": exp_name,
                        "family": family,
                        "variant": variant,
                        "code": VARIANT_CODES[variant],
                        "subject": int(s),
                        "n_windows": int(smask.sum()),
                        "accuracy": sm["accuracy"],
                        "f1_macro": sm["f1_macro"],
                    }
                )

            if exp_name in family_champions.values():
                for i in range(6):
                    for j in range(6):
                        if i != j and mat[i, j] > 0:
                            error_pair_rows.append(
                                {
                                    "family": family,
                                    "experiment": exp_name,
                                    "actual": LABELS[i + 1],
                                    "predicted": LABELS[j + 1],
                                    "count": int(mat[i, j]),
                                    "actual_class_total": int(mat[i].sum()),
                                    "rate_in_actual_class": float(mat[i, j] / mat[i].sum()),
                                }
                            )

            test_rows.append(
                {
                    "experiment": exp_name,
                    "family": family,
                    "variant": variant,
                    "code": VARIANT_CODES[variant],
                    "n_features": row["n_features"],
                    "cv_f1_mean": row["cv_f1_mean"],
                    "cv_f1_std": row["cv_f1_std"],
                    "accuracy": m["accuracy"],
                    "precision_macro": m["precision_macro"],
                    "recall_macro": m["recall_macro"],
                    "f1_macro": m["f1_macro"],
                    "f1_weighted": m["f1_weighted"],
                    "boot_f1_ci_low": boot["boot_f1_ci_low"],
                    "boot_f1_ci_high": boot["boot_f1_ci_high"],
                    "boot_acc_ci_low": boot["boot_acc_ci_low"],
                    "boot_acc_ci_high": boot["boot_acc_ci_high"],
                    "fit_median_s": bench["fit_median_s"],
                    "predict_median_ms": bench["predict_median_ms"],
                    "model_size_kb": bench["model_size_kb"],
                    "is_family_champion": exp_name == family_champions[family],
                    "is_overall_champion": exp_name == overall_champion,
                }
            )
            bench_rows.append(
                {
                    "experiment": exp_name,
                    "family": family,
                    "variant": variant,
                    "code": VARIANT_CODES[variant],
                    "n_features": row["n_features"],
                    "f1_macro": m["f1_macro"],
                    **bench,
                }
            )
            print(
                f"  {exp_name:30s} | Acc={m['accuracy']:.4f} | F1={m['f1_macro']:.4f} "
                f"[{boot['boot_f1_ci_low']:.4f}, {boot['boot_f1_ci_high']:.4f}] | "
                f"Fit={bench['fit_median_s']:.3f}s | Pred={bench['predict_median_ms']:.2f}ms | "
                f"Size={bench['model_size_kb']:.1f}KB"
            )

        test_df = pd.DataFrame(test_rows)
        bench_df = pd.DataFrame(bench_rows)
        subject_df = pd.DataFrame(subject_rows)
        error_df = pd.DataFrame(error_pair_rows).sort_values(
            by=["family", "count"], ascending=[True, False]
        )

        test_df.to_csv(OUTPUT_DIR / "test_results.csv", index=False)
        bench_df.to_csv(OUTPUT_DIR / "computational_benchmark.csv", index=False)
        subject_df.to_csv(OUTPUT_DIR / "subject_metrics.csv", index=False)
        error_df.to_csv(OUTPUT_DIR / "confusion_error_pairs.csv", index=False)

        for family in ["KNN", "RandomForest"]:
            for variant in ["selection_only", "scaled_selected"]:
                exp_name = f"{family}_{variant}"
                sel = searches[exp_name].best_estimator_.named_steps["selection"]
                mask = sel.get_support()
                df_sel = pd.DataFrame(
                    {
                        "feature": np.array(feature_names)[mask],
                        "anova_f": sel.scores_[mask],
                        "p_value": sel.pvalues_[mask],
                    }
                ).sort_values("anova_f", ascending=False)
                df_sel.to_csv(OUTPUT_DIR / f"selected_features_{exp_name}.csv", index=False)

    # Save paired bootstrap factorial contrasts (B-A, C-A, D-B, D-C, D-A)
    contrast_rows = []
    for family in ["KNN", "RandomForest"]:
        for label, v1, v2 in [
            ("B - A (Scaling only)", "original", "standardized"),
            ("C - A (Selection only)", "original", "selection_only"),
            ("D - B (Selection after scaling)", "standardized", "scaled_selected"),
            ("D - C (Scaling after selection)", "selection_only", "scaled_selected"),
            ("D - A (Scaling + Selection)", "original", "scaled_selected"),
        ]:
            diff_stats = paired_subject_bootstrap_diff(
                y_test, preds_map[f"{family}_{v1}"], preds_map[f"{family}_{v2}"], subjects_test
            )
            contrast_rows.append({"family": family, "contrast": label, **diff_stats})
    contrast_df = pd.DataFrame(contrast_rows)
    contrast_df.to_csv(OUTPUT_DIR / "factorial_contrasts_bootstrap.csv", index=False)

    # Save test predictions for champions
    pd.DataFrame(
        {
            "subject": subjects_test,
            "y_true": y_test,
            "y_pred_overall_champion": preds_map[overall_champion],
            "y_pred_knn_champion": preds_map[family_champions["KNN"]],
            "y_pred_rf_champion": preds_map[family_champions["RandomForest"]],
        }
    ).to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    # 4. Fixed-hyperparameter 2x2 ablation (P1)
    print("\n[3/5] Running fixed-hyperparameter 2x2 ablation (k=250)...")
    fixed_hp_df = run_fixed_hp_ablation(X_train_np, y_train, X_test_np, y_test, cv_splits, fixed_k=250)
    fixed_hp_df.to_csv(OUTPUT_DIR / "fixed_hp_ablation.csv", index=False)
    print(fixed_hp_df.to_string(index=False))

    # 5. Feature selection method comparison & k-sweep (P1)
    print("\n[4/5] Running feature selection method comparison (ANOVA, MI, Correlation Filter) & k-sweep...")
    sweep_df, corr_df = run_feature_selection_study(X_train_np, y_train, X_test_np, y_test, cv_splits)
    sweep_df.to_csv(OUTPUT_DIR / "feature_selection_k_sweep.csv", index=False)
    corr_df.to_csv(OUTPUT_DIR / "correlation_filter_results.csv", index=False)

    # 6. Evidence-based error analysis on champions
    print("\n[5/5] Building evidence-based error analysis & generating publication figures...")
    err_ev_dfs = [
        build_error_evidence(X_test, y_test, preds_map[family_champions[fam]], family_champions[fam])
        for fam in ["KNN", "RandomForest"]
    ]
    pd.concat(err_ev_dfs, ignore_index=True).to_csv(
        OUTPUT_DIR / "error_feature_evidence.csv", index=False
    )

    generate_figures(
        test_df=test_df,
        cv_df=cv_df,
        sweep_df=sweep_df,
        corr_df=corr_df,
        subject_df=subject_df,
        matrices=matrices,
        champion_ids=family_champions,
    )

    # Write comprehensive training receipt
    sources = [
        "data/features.txt",
        "data/train/X_train.txt",
        "data/train/y_train.txt",
        "data/train/subject_train.txt",
        "data/test/X_test.txt",
        "data/test/y_test.txt",
        "data/test/subject_test.txt",
    ]
    receipt = {
        "environment": hw_info,
        "cv_strategy": f"StratifiedGroupKFold(n_splits={N_SPLITS})",
        "sources_sha256": {s: sha256_file(ROOT / s) for s in sources},
        "cv_folds": cv_folds_info,
        "selection_before_test": selection_before_test,
        "dummy_test": dummy_metrics,
        "test_metrics": test_rows,
        "saved_model_reload_matches": True,
        "test_rows": int(len(y_test)),
        "test_subjects": int(len(np.unique(subjects_test))),
    }
    (OUTPUT_DIR / "training_receipt.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )
    print("\n=== ALL EXPERIMENTS COMPLETED SUCCESSFULLY ===")


if __name__ == "__main__":
    main()

"""Automated unit & integrity tests for the UCI-HAR ML experimental pipeline."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_har_experiments import (  # noqa: E402
    CorrelationThresholdSelector,
    LABELS,
    N_SPLITS,
    load_data,
)


class TestCorrelationThresholdSelector(unittest.TestCase):
    def test_removes_exact_duplicate_and_highly_correlated_features(self) -> None:
        rng = np.random.default_rng(42)
        n = 200
        y = np.array([0] * 100 + [1] * 100)
        f0 = rng.normal(0, 1, n) + y * 2.0  # informative
        f1 = f0.copy()  # exact duplicate (r = 1.0)
        f2 = f0 * 0.995 + rng.normal(0, 0.01, n)  # |r| > 0.99
        f3 = rng.normal(0, 1, n)  # independent
        X = np.column_stack([f0, f1, f2, f3])

        sel = CorrelationThresholdSelector(threshold=0.95)
        X_out = sel.fit_transform(X, y)
        self.assertEqual(X_out.shape, (n, 2))
        self.assertEqual(int(sel.get_support().sum()), 2)

    def test_dataframe_transform_preserves_columns(self) -> None:
        rng = np.random.default_rng(7)
        X = pd.DataFrame(
            {
                "a": rng.normal(size=50),
                "b": rng.normal(size=50),
            }
        )
        X["c"] = X["a"] * 2.0
        y = (X["a"] > 0).astype(int).to_numpy()
        sel = CorrelationThresholdSelector(threshold=0.95).fit(X, y)
        Xt = sel.transform(X)
        self.assertIsInstance(Xt, pd.DataFrame)
        self.assertEqual(Xt.shape, (50, 2))


class TestUCIHARDataAndLeakage(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        (
            cls.X_train,
            cls.y_train,
            cls.subjects_train,
            cls.X_test,
            cls.y_test,
            cls.subjects_test,
            cls.feature_names,
        ) = load_data()

    def test_shapes_and_no_subject_overlap(self) -> None:
        self.assertEqual(self.X_train.shape, (7352, 561))
        self.assertEqual(self.X_test.shape, (2947, 561))
        self.assertEqual(len(set(self.feature_names)), 561)
        self.assertEqual(np.intersect1d(self.subjects_train, self.subjects_test).size, 0)
        self.assertEqual(set(self.y_train), set(LABELS.keys()))
        self.assertEqual(set(self.y_test), set(LABELS.keys()))

    def test_stratified_group_kfold_zero_leakage(self) -> None:
        sgkf = StratifiedGroupKFold(n_splits=N_SPLITS)
        splits = list(sgkf.split(self.X_train, self.y_train, groups=self.subjects_train))
        self.assertEqual(len(splits), N_SPLITS)
        for tr_idx, val_idx in splits:
            tr_subjs = set(self.subjects_train[tr_idx])
            val_subjs = set(self.subjects_train[val_idx])
            self.assertTrue(tr_subjs.isdisjoint(val_subjs))
            self.assertEqual(set(self.y_train[val_idx]), set(LABELS.keys()))

    def test_pipeline_joblib_roundtrip_consistency(self) -> None:
        X_tr = self.X_train.iloc[:300, :20].to_numpy()
        y_tr = self.y_train[:300]
        X_te = self.X_test.iloc[:50, :20].to_numpy()

        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("selection", CorrelationThresholdSelector(threshold=0.95)),
                ("classifier", KNeighborsClassifier(n_neighbors=5)),
            ]
        )
        pipe.fit(X_tr, y_tr)
        pred_before = pipe.predict(X_te)

        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "pipe.joblib"
            joblib.dump(pipe, p)
            reloaded = joblib.load(p)
            pred_after = reloaded.predict(X_te)

        np.testing.assert_array_equal(pred_before, pred_after)


if __name__ == "__main__":
    unittest.main()

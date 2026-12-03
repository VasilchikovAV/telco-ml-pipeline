"""Normalize raw Telco records inside the saved pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RAW_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [c for c in RAW_FEATURES if c not in NUMERIC_FEATURES]


class TelcoInput(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.transform(X)
        self.n_features_in_ = len(RAW_FEATURES)
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame) or X.empty:
            raise ValueError("Expected a non-empty pandas DataFrame")
        if X.columns.duplicated().any():
            raise ValueError("Duplicate column names are not supported")
        missing = sorted(set(RAW_FEATURES) - set(X.columns))
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        result = X[RAW_FEATURES].copy()
        for name in ["tenure", "MonthlyCharges", "SeniorCitizen"]:
            result[name] = pd.to_numeric(result[name], errors="raise")
        # Matches pd.to_numeric(errors='coerce') in the research notebook.
        result["TotalCharges"] = pd.to_numeric(result["TotalCharges"], errors="coerce")
        if np.isinf(result[NUMERIC_FEATURES + ["SeniorCitizen"]].to_numpy(dtype=float)).any():
            raise ValueError("Input contains infinite values")
        return result

    def get_feature_names_out(self, input_features=None):
        return np.asarray(RAW_FEATURES, dtype=object)


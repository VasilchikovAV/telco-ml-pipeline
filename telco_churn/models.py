"""Original model families and search grids."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TelcoInput


def build_model(algorithm="hist_gradient_boosting", seed=42):
    if algorithm == "hist_gradient_boosting":
        classifier = HistGradientBoostingClassifier(
            learning_rate=0.1, max_iter=100, max_leaf_nodes=15,
            l2_regularization=0, class_weight="balanced",
            early_stopping=False, categorical_features=None, random_state=seed,
        )
    elif algorithm == "random_forest":
        classifier = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1)
    elif algorithm == "logistic_regression":
        classifier = LogisticRegression(solver="liblinear", max_iter=2000, random_state=seed)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    preprocess = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), NUMERIC_FEATURES),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         CATEGORICAL_FEATURES),
    ], sparse_threshold=0)
    return Pipeline([
        ("input", TelcoInput()),
        ("preprocessor", preprocess),
        ("classifier", classifier),
    ])


SEARCH_GRIDS = {
    "logistic_regression": {
        # scikit-learn 1.8: these values correspond to the original L1/L2 grid.
        "classifier__l1_ratio": [1.0, 0.0],
        "classifier__C": [0.01, 0.1, 1, 10, 100],
        "classifier__class_weight": [None, "balanced"],
    },
    "random_forest": {
        "classifier__max_depth": [5, 10, None],
        "classifier__min_samples_leaf": [1, 5],
        "classifier__max_features": ["sqrt", 0.7],
        "classifier__class_weight": [None, "balanced"],
    },
    "hist_gradient_boosting": {
        "classifier__learning_rate": [0.05, 0.1],
        "classifier__max_iter": [100, 200],
        "classifier__max_leaf_nodes": [7, 15],
        "classifier__l2_regularization": [0, 10],
        "classifier__class_weight": [None, "balanced"],
    },
}


"""Train the selected model; optionally repeat the original model-family search."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from threadpoolctl import threadpool_limits

from .features import RAW_FEATURES
from .models import SEARCH_GRIDS, build_model
from .utils import (
    classification_metrics, download, environment, save_quality_plot,
    sha256, write_json,
)

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
SCORING = ["f1", "precision", "recall", "roc_auc", "average_precision", "accuracy"]
DATA_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"


def run(data_path, out, repeat_search=False, seed=42):
    if sha256(data_path) != DATA_SHA256:
        raise ValueError("Unexpected IBM CSV hash; check the dataset source and version")
    data = pd.read_csv(data_path)
    if len(data) != 7043 or not data["customerID"].is_unique:
        raise ValueError("Expected the original 7043-row IBM Telco dataset")
    if set(data["Churn"].unique()) != {"No", "Yes"}:
        raise ValueError("Expected Churn labels No/Yes")
    X = data[RAW_FEATURES].copy()
    y = data["Churn"].map({"No": 0, "Yes": 1})
    train_idx, test_idx = train_test_split(
        data.index, test_size=0.2, random_state=seed, stratify=y,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model = build_model(seed=seed)
    comparison = []
    with threadpool_limits(limits=2):
        if repeat_search:
            # The test set stays outside every search and preprocessing fit.
            for family, grid in SEARCH_GRIDS.items():
                search = GridSearchCV(
                    build_model(family, seed), grid, scoring=SCORING, refit="f1",
                    cv=cv, n_jobs=1, return_train_score=True, error_score="raise",
                )
                search.fit(X.loc[train_idx], y.loc[train_idx])
                pd.DataFrame(search.cv_results_).to_csv(out / f"search_{family}.csv", index=False)
                comparison.append({
                    "family": family, "cv_f1": float(search.best_score_),
                    "best_params": search.best_params_,
                })
                if len(comparison) == 1 or search.best_score_ > best_score:
                    model = clone(search.best_estimator_)
                    best_score = search.best_score_
            write_json(out / "search_summary.json", comparison)
        scores = cross_validate(
            model, X.loc[train_idx], y.loc[train_idx], cv=cv,
            scoring=SCORING, n_jobs=1, error_score="raise",
        )
        model.fit(X.loc[train_idx], y.loc[train_idx])
        probabilities = model.predict_proba(X.loc[test_idx])[:, 1]
    metrics = classification_metrics(y.loc[test_idx], probabilities, 0.5)
    cv_metrics = {
        metric: {
            "mean": float(scores[f"test_{metric}"].mean()),
            "std": float(scores[f"test_{metric}"].std()),
        }
        for metric in SCORING
    }
    bundle = {"pipeline": model, "threshold": 0.5, "positive_class": 1}
    joblib.dump(bundle, out / "model.joblib", compress=3)
    reloaded = joblib.load(out / "model.joblib")
    with threadpool_limits(limits=2):
        reloaded_p = reloaded["pipeline"].predict_proba(X.loc[test_idx])[:, 1]
    np.testing.assert_allclose(probabilities, reloaded_p, rtol=1e-12, atol=1e-12)
    order_sample = X.loc[test_idx[:3], RAW_FEATURES[::-1]]
    with threadpool_limits(limits=2):
        np.testing.assert_allclose(
            probabilities[:3], reloaded["pipeline"].predict_proba(order_sample)[:, 1],
            rtol=1e-12, atol=1e-12,
        )
    pd.DataFrame({
        "customerID": data.loc[test_idx, "customerID"], "churn": y.loc[test_idx],
        "probability_churn": probabilities,
        "predicted_churn": (probabilities >= 0.5).astype(int),
    }).to_csv(out / "test_predictions.csv", index=False)
    split = pd.Series("train", index=data.index)
    split.loc[test_idx] = "test"
    pd.DataFrame({"customerID": data["customerID"], "part": split}).to_csv(
        out / "split_ids.csv", index=False,
    )
    write_json(out / "metrics.json", {"test": metrics, "cv": cv_metrics})
    write_json(out / "metadata.json", {
        "run_type": "repeat_search" if repeat_search else "retrain_previously_selected_configuration",
        "selection": "GridSearchCV on train" if repeat_search else "Winner from original notebook",
        "search_repeated_in_this_run": bool(repeat_search),
        "smotenc_repeated_in_this_run": False,
        "data": {"source": DATA_URL, "sha256": sha256(data_path), "rows": len(data)},
        "split_sizes": {"train": len(train_idx), "test": len(test_idx)},
        "seed": seed, "cv": {"folds": 5, "shuffle": True, "metric": "f1"},
        "threshold": 0.5, "threshold_source": "Fixed standard classification threshold",
        "raw_features": RAW_FEATURES,
        "model_parameters": model.named_steps["classifier"].get_params(),
        "environment": environment(),
        "checks": {"serialization_equal": True, "column_order_equal": True},
    })
    save_quality_plot(y.loc[test_idx], probabilities, 0.5, out / "test_quality.png")
    sample = X.loc[test_idx[:3]].copy()
    write_json(out.parent / "examples" / "input.json", sample.to_dict(orient="records"))
    missing_sample = sample.iloc[[0]].copy()
    missing_sample["TotalCharges"] = " "
    write_json(out.parent / "examples" / "input_missing_total_charges.json",
               missing_sample.to_dict(orient="records"))
    print(f"Test F1: {metrics['f1']:.6f}; ROC-AUC: {metrics['roc_auc']:.6f}; artifacts: {out}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/Telco-Customer-Churn.csv"))
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--search", action="store_true", help="Repeat all three model-family grids")
    args = parser.parse_args()
    if not args.data.exists():
        if not args.download:
            parser.error("Dataset missing; provide --data or use --download")
        download(DATA_URL, args.data)
    run(args.data, args.out, repeat_search=args.search)


if __name__ == "__main__":
    main()


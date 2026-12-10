import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app.schemas import FEATURE_NAMES
from ml.evaluate import regression_metrics

SEED = 42


def load_dataset(csv_path: Path | None) -> tuple[pd.DataFrame, pd.Series]:
    if csv_path is None:
        housing = fetch_california_housing(as_frame=True)
        return housing.data, housing.target
    frame = pd.read_csv(csv_path)
    return frame[list(FEATURE_NAMES)], frame["MedHouseVal"]


def train(
    features: pd.DataFrame,
    target: pd.Series,
    output_dir: Path,
    source: str = "california_housing",
) -> dict:
    features = features[list(FEATURE_NAMES)]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=SEED
    )
    candidates = {
        "linear_regression": make_pipeline(StandardScaler(), LinearRegression()),
        "gradient_boosting": make_pipeline(
            StandardScaler(),
            GradientBoostingRegressor(
                n_estimators=180, max_depth=3, learning_rate=0.08, random_state=SEED
            ),
        ),
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_metrics = {
        name: regression_metrics(
            y_train.to_numpy(), cross_val_predict(pipeline, x_train, y_train, cv=cv)
        )
        for name, pipeline in candidates.items()
    }
    winner = min(cv_metrics, key=lambda name: cv_metrics[name]["rmse_usd"])
    holdout = {}
    for name in dict.fromkeys(("linear_regression", winner)):
        fitted = candidates[name].fit(x_train, y_train)
        holdout[name] = regression_metrics(y_test.to_numpy(), fitted.predict(x_test))

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temporary:
        temp_dir = Path(temporary)
        pipeline_path = temp_dir / "pipeline.joblib"
        joblib.dump(candidates[winner], pipeline_path, compress=3)
        fingerprint = hashlib.sha256(pipeline_path.read_bytes()).hexdigest()[:12]
        version = f"{winner}-{fingerprint}"
        correlations = (
            x_train.corrwith(y_train).dropna().sort_values(key=np.abs, ascending=False)
        )
        feature_summary = x_train.describe().loc[["min", "50%", "max"]].round(4)
        metrics = {
            "dataset": source,
            "model_version": version,
            "sklearn_version": sklearn.__version__,
            "selected_model": winner,
            "training_rows": len(x_train),
            "holdout_rows": len(x_test),
            "cv_folds": cv.n_splits,
            "cv_out_of_fold": cv_metrics,
            "holdout": holdout,
            "training_profile": {
                "missing_values": int(x_train.isna().sum().sum()),
                "target_correlation": correlations.round(4).to_dict(),
                "feature_summary": feature_summary.to_dict(),
            },
        }
        artifact_path = temp_dir / "model.joblib"
        metrics_path = temp_dir / "metrics.json"
        joblib.dump(
            {"pipeline": candidates[winner], "version": version},
            artifact_path,
            compress=3,
        )
        metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        os.replace(artifact_path, output_dir / artifact_path.name)
        os.replace(metrics_path, output_dir / metrics_path.name)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the housing price model")
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument("--csv", type=Path, help="Local CSV with sklearn column names")
    args = parser.parse_args()
    features, target = load_dataset(args.csv)
    source = "california_housing" if args.csv is None else f"csv:{args.csv.name}"
    metrics = train(features, target, args.output_dir, source)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

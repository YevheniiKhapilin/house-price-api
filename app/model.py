from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from app.schemas import FEATURE_NAMES, HousingFeatures

TARGET_UNIT_USD = 100_000


@dataclass(frozen=True)
class HousingModel:
    pipeline: Pipeline
    version: str

    @classmethod
    def load(cls, path: Path) -> "HousingModel":
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing. Run python -m ml.train first.")

        artifact = joblib.load(path)
        pipeline = artifact["pipeline"]
        version = artifact["version"]
        if (
            not isinstance(pipeline, Pipeline)
            or tuple(getattr(pipeline, "feature_names_in_", ())) != FEATURE_NAMES
            or not isinstance(version, str)
            or not version
        ):
            raise ValueError(f"Incompatible model artifact at {path}")
        return cls(pipeline, version)

    def predict_usd(self, features: HousingFeatures) -> float:
        frame = pd.DataFrame([features.model_row()], columns=FEATURE_NAMES)
        amount = float(self.pipeline.predict(frame)[0]) * TARGET_UNIT_USD
        if not isfinite(amount):
            raise ValueError("Model returned a non-finite price")
        return round(max(0.0, amount), 2)

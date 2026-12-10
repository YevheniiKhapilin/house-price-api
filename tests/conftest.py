from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.schemas import FEATURE_NAMES
from ml.train import train


@pytest.fixture(scope="session")
def trained_model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    generator = np.random.default_rng(42)
    features = pd.DataFrame(
        generator.uniform(1, 10, size=(100, len(FEATURE_NAMES))), columns=FEATURE_NAMES
    )
    target = 0.25 * features["MedInc"] + 0.05 * features["HouseAge"]
    folder = tmp_path_factory.mktemp("models")
    train(features, target, folder, source="synthetic_test")
    return folder / "model.joblib"


@pytest.fixture
def features() -> dict[str, float]:
    return {
        "median_income": 8.3252,
        "house_age": 41,
        "average_rooms": 6.9841,
        "average_bedrooms": 1.0238,
        "population": 322,
        "average_occupancy": 2.5556,
        "latitude": 37.88,
        "longitude": -122.23,
    }

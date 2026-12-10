import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.model import HousingModel
from app.schemas import HousingFeatures


def test_training_artifact_can_be_served(
    trained_model: Path, features: dict[str, float]
) -> None:
    model = HousingModel.load(trained_model)
    metrics = json.loads(trained_model.with_name("metrics.json").read_text())
    assert model.version == metrics["model_version"]
    assert metrics["training_rows"] == 80
    assert metrics["holdout_rows"] == 20
    assert set(metrics["cv_out_of_fold"]) == {"linear_regression", "gradient_boosting"}
    assert metrics["holdout"][metrics["selected_model"]]["r2"] > 0.95
    assert model.predict_usd(HousingFeatures(**features)) == pytest.approx(
        (8.3252 * 0.25 + 41 * 0.05) * 100_000, abs=1
    )


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("median_income", "8"),
        ("average_occupancy", 0),
        ("house_age", float("inf")),
        ("longitude", 122.23),
        ("latitude", float("nan")),
        ("extra_field", 1),
    ],
)
def test_invalid_features_rejected(
    features: dict[str, float], name: str, value: object
) -> None:
    with pytest.raises(ValidationError):
        HousingFeatures.model_validate({**features, name: value})

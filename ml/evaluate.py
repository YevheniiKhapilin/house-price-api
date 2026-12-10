import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from app.model import TARGET_UNIT_USD


def regression_metrics(expected: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    predicted = np.maximum(0.0, predicted)
    return {
        "mae_usd": round(mean_absolute_error(expected, predicted) * TARGET_UNIT_USD, 2),
        "rmse_usd": round(
            root_mean_squared_error(expected, predicted) * TARGET_UNIT_USD, 2
        ),
        "r2": round(r2_score(expected, predicted), 5),
    }

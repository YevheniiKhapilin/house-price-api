from datetime import datetime
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field

FEATURE_NAMES = (
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
)


class HousingFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)

    median_income: float = Field(ge=0, le=50, description="In units of $10,000")
    house_age: float = Field(ge=0, le=150)
    average_rooms: float = Field(gt=0, le=200)
    average_bedrooms: float = Field(gt=0, le=100)
    population: float = Field(gt=0, le=100_000)
    average_occupancy: float = Field(gt=0, le=2_000)
    latitude: float = Field(ge=32, le=42.1)
    longitude: float = Field(ge=-125, le=-114)

    feature_names: ClassVar[tuple[str, ...]] = FEATURE_NAMES

    def model_row(self) -> dict[str, float]:
        return dict(zip(self.feature_names, self.model_dump().values(), strict=True))


class Prediction(BaseModel):
    predicted_price_usd: float
    model_version: str


class LoggedPrediction(Prediction):
    id: int
    created_at: datetime
    features: HousingFeatures
    latency_ms: float


class Stats(BaseModel):
    prediction_count: int
    average_predicted_price_usd: float | None
    recent_predictions: list[LoggedPrediction]


class Health(BaseModel):
    status: str
    model_version: str

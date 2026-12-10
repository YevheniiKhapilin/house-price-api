import asyncio
from pathlib import Path
from typing import AsyncIterator

import pytest
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient

from app.main import create_app


@pytest.fixture
async def client(trained_model: Path, tmp_path: Path) -> AsyncIterator[AsyncClient]:
    app = create_app(trained_model, tmp_path / "predictions.db")
    async with LifespanManager(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as api_client:
            yield api_client


async def test_empty_stats(client: AsyncClient) -> None:
    response = await client.get("/stats")
    assert response.status_code == 200
    assert response.json() == {
        "prediction_count": 0,
        "average_predicted_price_usd": None,
        "recent_predictions": [],
    }


async def test_predict_and_track_concurrent_requests(
    client: AsyncClient, features: dict[str, float]
) -> None:
    health = await client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    responses = await asyncio.gather(
        *(
            client.post("/predict", json={**features, "median_income": value})
            for value in (4, 6, 8)
        )
    )
    assert all(response.status_code == 200 for response in responses)
    predictions = [response.json() for response in responses]
    assert all(
        item["model_version"] == health.json()["model_version"] for item in predictions
    )

    stats_response = await client.get("/stats", params={"limit": 2})
    assert stats_response.status_code == 200
    stats = stats_response.json()
    assert stats["prediction_count"] == 3
    assert stats["average_predicted_price_usd"] == pytest.approx(
        sum(item["predicted_price_usd"] for item in predictions) / 3, abs=0.01
    )
    recent = stats["recent_predictions"]
    assert [row["id"] for row in recent] == [3, 2]
    assert all(row["latency_ms"] >= 0 and row["created_at"] for row in recent)


async def test_rejects_bad_requests(
    client: AsyncClient, features: dict[str, float]
) -> None:
    response = await client.post("/predict", json={**features, "latitude": 80})
    assert response.status_code == 422
    assert (await client.get("/stats?limit=101")).status_code == 422
    assert (await client.get("/stats")).json()["prediction_count"] == 0


async def test_startup_requires_model(tmp_path: Path) -> None:
    app = create_app(tmp_path / "missing.joblib", tmp_path / "predictions.db")
    with pytest.raises(FileNotFoundError, match="ml.train"):
        async with LifespanManager(app):
            pass

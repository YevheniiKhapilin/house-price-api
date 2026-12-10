import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncIterator

import aiosqlite

from app.schemas import HousingFeatures, LoggedPrediction, Prediction, Stats

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    features TEXT NOT NULL,
    predicted_price_usd REAL NOT NULL,
    model_version TEXT NOT NULL,
    latency_ms REAL NOT NULL
)
"""


class PredictionStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    @asynccontextmanager
    async def connect(self) -> AsyncIterator[aiosqlite.Connection]:
        async with aiosqlite.connect(self.path, timeout=5) as connection:
            connection.row_factory = aiosqlite.Row
            yield connection

    async def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        async with self.connect() as connection:
            async with connection.execute("PRAGMA journal_mode=WAL") as cursor:
                await cursor.fetchone()
            await connection.execute(SCHEMA)
            await connection.commit()

    async def record(
        self, features: HousingFeatures, prediction: Prediction, latency_ms: float
    ) -> None:
        async with self.connect() as connection:
            await connection.execute(
                """
                INSERT INTO predictions
                    (created_at, features, predicted_price_usd, model_version, latency_ms)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(timezone.utc).isoformat(),
                    features.model_dump_json(),
                    prediction.predicted_price_usd,
                    prediction.model_version,
                    latency_ms,
                ),
            )
            await connection.commit()

    async def stats(self, limit: int) -> Stats:
        async with self.connect() as connection:
            # Both queries need the same SQLite snapshot.
            await connection.execute("BEGIN")
            async with connection.execute(
                "SELECT COUNT(*), ROUND(AVG(predicted_price_usd), 2) FROM predictions"
            ) as cursor:
                count, average = await cursor.fetchone()
            async with connection.execute(
                "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
            ) as cursor:
                rows = await cursor.fetchall()

        return Stats(
            prediction_count=count,
            average_predicted_price_usd=average,
            recent_predictions=[
                LoggedPrediction.model_validate(
                    {**dict(row), "features": json.loads(row["features"])}
                )
                for row in rows
            ],
        )

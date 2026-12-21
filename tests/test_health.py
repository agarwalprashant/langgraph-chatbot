"""The health check must notice a missing PostgreSQL or Qdrant."""

import asyncio
from types import SimpleNamespace

import pytest

from persistence import ProductionPersistence
from test_user_isolation import app  # noqa: F401


@pytest.mark.parametrize("broken", [None, "postgres", "qdrant"])
def test_health_reports_each_store(app, monkeypatch, broken):
    async def check_health():
        return {"postgres": broken != "postgres", "qdrant": broken != "qdrant"}

    monkeypatch.setattr(app.store, "check_health", check_health, raising=False)
    response = app.client.get("/health")

    assert response.status_code == (503 if broken else 200)
    expected = {name: "unavailable" if name == broken else "ok" for name in ("postgres", "qdrant")}
    assert response.json()["checks"] == expected
    # Restarting the API cannot fix a database, so liveness must not depend on one.
    assert app.client.get("/live").status_code == 200


def test_unreachable_or_missing_stores_are_not_healthy():
    store = ProductionPersistence()  # never opened, so PostgreSQL is unavailable
    client = SimpleNamespace(collection_exists=lambda name: name == "ready")

    store._documents = SimpleNamespace(client=client, collection_name="missing")
    assert asyncio.run(store.check_health()) == {"postgres": False, "qdrant": False}

    store._documents = SimpleNamespace(client=client, collection_name="ready")
    assert asyncio.run(store.check_health()) == {"postgres": False, "qdrant": True}

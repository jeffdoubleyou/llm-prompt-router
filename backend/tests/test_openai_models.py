"""Tests for OpenAI-compatible GET /v1/models."""

from __future__ import annotations

import pytest

from app.core.config import settings
from app.models.db import Model


@pytest.mark.asyncio
async def test_list_models_includes_virtual_router(client):
    resp = await client.get("/v1/models")
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "list"
    ids = [m["id"] for m in body["data"]]
    assert settings.openai_compat_model_id in ids
    assert ids[0] == "local/LLMRouter"
    router = body["data"][0]
    assert router["object"] == "model"
    assert router["owned_by"] == "local"
    assert "created" in router


@pytest.mark.asyncio
async def test_list_models_includes_active_registry_models(client, db_session):
    db_session.add(
        Model(
            id="backend-fast",
            display_name="Fast",
            provider="custom",
            is_active=True,
        )
    )
    db_session.add(
        Model(
            id="backend-off",
            display_name="Off",
            provider="custom",
            is_active=False,
        )
    )
    await db_session.commit()

    resp = await client.get("/v1/models")
    ids = [m["id"] for m in resp.json()["data"]]
    assert ids[0] == "local/LLMRouter"
    assert "backend-fast" in ids
    assert "backend-off" not in ids


@pytest.mark.asyncio
async def test_retrieve_virtual_router_model(client):
    resp = await client.get("/v1/models/local/LLMRouter")
    assert resp.status_code == 200
    body = resp.json()
    assert body["id"] == "local/LLMRouter"
    assert body["object"] == "model"


@pytest.mark.asyncio
async def test_retrieve_registry_model(client, db_session):
    db_session.add(
        Model(
            id="backend-fast",
            display_name="Fast",
            provider="custom",
            is_active=True,
        )
    )
    await db_session.commit()

    resp = await client.get("/v1/models/backend-fast")
    assert resp.status_code == 200
    assert resp.json()["id"] == "backend-fast"
    assert resp.json()["owned_by"] == "custom"


@pytest.mark.asyncio
async def test_retrieve_unknown_model_is_openai_404(client):
    resp = await client.get("/v1/models/does-not-exist")
    assert resp.status_code == 404
    err = resp.json()["error"]
    assert err["code"] == "model_not_found"
    assert err["param"] == "model"

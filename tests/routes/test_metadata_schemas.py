from tests.utils import agent_id


async def test_metadata_schemas_returns_agent_and_user_schemas(secure_client, secure_client_headers, cheshire_cat):
    response = await secure_client.get("/utils/metadata-schemas", headers=secure_client_headers)

    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {"agent", "user"}

    agent_schema = body["agent"]
    assert agent_schema["additionalProperties"] is True
    assert {"description", "domain", "public"} <= set(agent_schema["properties"].keys())

    user_schema = body["user"]
    assert user_schema["additionalProperties"] is True
    assert user_schema.get("properties", {}) == {}


async def test_metadata_schemas_requires_auth(secure_client, cheshire_cat):
    response = await secure_client.get("/utils/metadata-schemas", headers={"X-Agent-ID": agent_id})

    assert response.status_code == 401

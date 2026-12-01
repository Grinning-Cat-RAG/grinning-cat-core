from cat.auth.permissions import AuthPermission, AuthResource


async def test_openapi_exposes_metadata_schemas(secure_client, secure_client_headers, cheshire_cat):
    response = await secure_client.get("/openapi.json", headers=secure_client_headers)

    assert response.status_code == 200
    schemas = response.json()["components"]["schemas"]

    agent_schema = schemas["AgentMetadata"]
    assert agent_schema["additionalProperties"] is True
    assert {"description", "domain", "public"} <= set(agent_schema["properties"].keys())

    user_schema = schemas["UserMetadata"]
    assert user_schema["additionalProperties"] is True
    assert user_schema.get("properties", {}) == {}


async def test_metadata_schemas_endpoint_removed(secure_client, secure_client_headers, cheshire_cat):
    response = await secure_client.get("/utils/metadata-schemas", headers=secure_client_headers)

    assert response.status_code == 404


async def test_agent_metadata_accepts_extra_keys(secure_client, secure_client_headers, cheshire_cat):
    metadata = {
        "description": "an agent",
        "domain": "example.org",
        "public": True,
        "custom_key": {"nested": 1},
    }

    response = await secure_client.put(
        "/utils/agents",
        headers=secure_client_headers,
        json={"metadata": metadata},
    )
    assert response.status_code == 200
    assert response.json()["updated"] is True

    response = await secure_client.get("/utils/agents", headers=secure_client_headers)
    assert response.status_code == 200
    agents = {agent["agent_id"]: agent for agent in response.json()}
    assert agents[cheshire_cat.agent_key]["metadata"] == metadata


async def test_agent_metadata_missing_is_accepted(secure_client, secure_client_headers, cheshire_cat):
    response = await secure_client.put(
        "/utils/agents",
        headers=secure_client_headers,
        json={},
    )

    assert response.status_code == 200
    assert response.json()["updated"] is True


async def test_user_metadata_accepts_extra_keys(secure_client, secure_client_headers, cheshire_cat):
    metadata = {"custom_key": "value", "nested": {"a": 1}}

    response = await secure_client.post(
        "/users/",
        headers=secure_client_headers,
        json={
            "username": "MetadataUser",
            "password": "MetadataUser",
            "permissions": {str(AuthResource.CHAT): [str(AuthPermission.WRITE)]},
            "metadata": metadata,
        },
    )
    assert response.status_code == 200
    user = response.json()
    assert user["metadata"] == metadata

    response = await secure_client.get(f"/users/{user['id']}", headers=secure_client_headers)
    assert response.status_code == 200
    assert response.json()["metadata"] == metadata

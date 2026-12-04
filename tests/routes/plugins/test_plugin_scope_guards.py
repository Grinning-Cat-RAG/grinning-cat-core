"""Scope guards for the plugin routes.

The per-agent plugin routes have no CheshireCat for the `system` agent (the system
scope is served by `/plugins/system/*`): they must answer 400 instead of crashing
with an AttributeError. The routes that index `plugin_manager.plugins[...]` must
answer 404 when the plugin is installed but not active for the requested scope,
instead of crashing with a KeyError.
"""

from cat.db.database import DEFAULT_SYSTEM_KEY

from tests.utils import just_installed_plugin


def _target_system_agent(monkeypatch):
    # `cat.auth.connection` imports the extractor by name: patching `cat.auth.auth_utils`
    # is not enough, the import site must be patched.
    monkeypatch.setattr(
        "cat.auth.connection.extract_agent_id_from_request",
        lambda *args, **kwargs: DEFAULT_SYSTEM_KEY,
    )


async def test_system_agent_per_agent_routes_answer_400(monkeypatch, secure_client, secure_client_headers):
    _target_system_agent(monkeypatch)

    response = await secure_client.get("/plugins/", headers=secure_client_headers)
    assert response.status_code == 400
    assert "system agent" in response.json()["detail"]

    response = await secure_client.get("/plugins/settings", headers=secure_client_headers)
    assert response.status_code == 400

    response = await secure_client.put("/plugins/toggle/mock_plugin", headers=secure_client_headers)
    assert response.status_code == 400

    response = await secure_client.post("/plugins/settings/mock_plugin", headers=secure_client_headers)
    assert response.status_code == 400


async def test_get_settings_of_inactive_plugin_answers_404(secure_client, secure_client_headers, cheshire_cat):
    # installed on the system agent, NOT activated for the agent
    await just_installed_plugin(secure_client, secure_client_headers)

    response = await secure_client.get("/plugins/settings/mock_plugin", headers=secure_client_headers)

    assert response.status_code == 404
    assert response.json()["detail"] == "Plugin not active"


async def test_put_settings_of_inactive_plugin_answers_404(secure_client, secure_client_headers, cheshire_cat):
    # installed on the system agent, NOT activated for the agent
    await just_installed_plugin(secure_client, secure_client_headers)

    response = await secure_client.put("/plugins/settings/mock_plugin", json={}, headers=secure_client_headers)

    assert response.status_code == 404
    assert response.json()["detail"] == "Plugin not active"


async def test_reset_settings_of_inactive_plugin_still_answers_200(secure_client, secure_client_headers, cheshire_cat):
    # installed on the system agent, NOT activated for the agent
    await just_installed_plugin(secure_client, secure_client_headers)

    # the reset route never indexes `plugins[...]`: resetting the settings of an
    # inactive plugin must keep working
    response = await secure_client.post("/plugins/settings/mock_plugin", headers=secure_client_headers)

    assert response.status_code == 200
    assert response.json()["name"] == "mock_plugin"


async def test_system_settings_and_details_of_unloaded_plugin_answer_404(
    lizard, secure_client, secure_client_headers, cheshire_cat
):
    # install activates the plugin on the system agent: deactivate it to simulate an unloaded plugin
    await just_installed_plugin(secure_client, secure_client_headers)
    await lizard.plugin_manager.deactivate_plugin("mock_plugin")

    response = await secure_client.get("/plugins/system/settings/mock_plugin", headers=secure_client_headers)
    assert response.status_code == 404
    assert response.json()["detail"] == "Plugin not active"

    response = await secure_client.get("/plugins/system/details/mock_plugin", headers=secure_client_headers)
    assert response.status_code == 404
    assert response.json()["detail"] == "Plugin not active"

    await lizard.plugin_manager.activate_plugin("mock_plugin")

    response = await secure_client.get("/plugins/system/settings/mock_plugin", headers=secure_client_headers)
    assert response.status_code == 200

    response = await secure_client.get("/plugins/system/details/mock_plugin", headers=secure_client_headers)
    assert response.status_code == 200


async def test_system_settings_and_details_of_non_existent_plugin_answer_404(
    secure_client, secure_client_headers, cheshire_cat
):
    response = await secure_client.get("/plugins/system/settings/ghost_plugin", headers=secure_client_headers)
    assert response.status_code == 404
    assert response.json()["detail"] == "Plugin not found"

    response = await secure_client.get("/plugins/system/details/ghost_plugin", headers=secure_client_headers)
    assert response.status_code == 404
    assert response.json()["detail"] == "Plugin not found"

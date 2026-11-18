# Plugin UI exports (schema 1)

This document is the canonical contract for UI that a plugin exports to the
hosts. A plugin declares its UI in a single `ui.json` manifest; the hosts
(ADMIN and RITA) read that manifest and render the components. The JSON Schema
in `ui.schema.json` encodes the same rules and is the machine-readable source
for validation. `examples/ui.json` is the canonical, conformant example.

The keywords MUST, MUST NOT, SHOULD and MAY are normative.

## Layout

A plugin that exports UI MUST use this layout:

```
<plugin>/ui.json                     # the manifest (required)
<plugin>/admin/pages/<id>.py         # ADMIN component modules
<plugin>/rita/dist/<id>.js           # RITA component assets (.js or .mjs)
```

`ui.json` sits at the plugin root. ADMIN modules live under `admin/pages/`.
RITA assets live under `rita/dist/`. The paths above are the convention; the
binding rule is the `module` field described below.

## Manifest shape

The manifest is a JSON object with exactly three top-level keys:

```json
{
  "schema": 1,
  "plugin_id": "cat_batch",
  "components": [ /* ... */ ]
}
```

- `schema` MUST be the integer `1`.
- `plugin_id` MUST equal the basename of the plugin folder and MUST match
  `^[a-z0-9_]{1,64}$`. Hyphens are not allowed: the deployed folder name is the
  id.
- `components` MUST be a single array. Each component has exactly ONE
  `destination`. There is no separate array per host.

`additionalProperties` is `false` at every level: unknown keys are rejected.

### Canonical example

```json
{"schema": 1, "plugin_id": "cat_batch",
 "components": [
   {"id": "batch-update", "title": "Batch agent update", "icon": "🧪",
    "destination": "admin_system",
    "module": "admin/pages/batch_update.py",
    "permission": {"resource": "SYSTEM", "permission": "READ"}, "order": 10},
   {"id": "agent-tools", "title": "Agent tools", "icon": "🧰",
    "destination": "admin_agent",
    "module": "admin/pages/agent_tools.py",
    "permission": {"resource": "PLUGIN", "permission": "READ"}, "order": 20},
   {"id": "ingest-progress", "title": "Ingest progress", "icon": "⏳",
    "destination": "instructor",
    "module": "rita/dist/ingest-progress.js", "slot": "instructor.tab",
    "launch": {"label": "Ingest", "icon": "⏳", "mode": "panel"},
    "cat_endpoints": ["GET /custom/cat_batch/ingest_status"], "order": 10},
   {"id": "student-tools", "title": "Tools", "icon": "🧠",
    "destination": "chatbot",
    "module": "rita/dist/student-tools.js", "slot": "chatbot.sidebar",
    "launch": {"label": "Tools", "icon": "🧠", "mode": "panel"},
    "cat_endpoints": ["GET /custom/cat_batch/student_status"], "order": 10}
 ]}
```

The same content lives in `examples/ui.json` and is used as a validity fixture
by the host loaders.

## Destinations

`destination` is a closed enum with exactly four values. There is NO `widget`
destination: the embedded widget is a normal chatbot and renders the `chatbot`
components.

| `destination` | Host | Visible when |
| --- | --- | --- |
| `admin_system` | ADMIN | selected agent == `system` AND plugin active for `system` AND `has_access(permission)` |
| `admin_agent` | ADMIN | selected agent != `system` AND plugin active for that agent AND `has_access(permission)` |
| `instructor` | RITA instructor dashboard | plugin active for the session agent AND `ui_instructor_enabled` AND LTI role is instructor |
| `chatbot` | RITA student chat (and the embedded widget) | plugin active for the session agent AND `ui_chatbot_enabled` |

## Component fields

| Field | Required | Applies to | Rule |
| --- | --- | --- | --- |
| `id` | yes | all | unique within the plugin; `^[a-z0-9][a-z0-9_-]{0,63}$` |
| `title` | yes | all | non-empty display title |
| `icon` | no | all | short glyph or emoji |
| `destination` | yes | all | one of the four values above |
| `module` | yes | all | relative path, see below |
| `slot` | conditional | instructor, chatbot | required there, forbidden for admin destinations |
| `permission` | conditional | admin destinations | required there, ignored for instructor/chatbot |
| `cat_endpoints` | conditional | instructor, chatbot | required (may be empty) there, forbidden for admin |
| `launch` | conditional | instructor, chatbot | required there |
| `order` | no | all | integer sort hint, ascending |

### `module`

`module` MUST be a relative path: no leading `/`, no `..` segment, resolved
inside the plugin directory. The extension is bound to the destination:

- `.py` ONLY for `admin_system` and `admin_agent`.
- `.js` or `.mjs` ONLY for `instructor` and `chatbot`.

### `slot`

`slot` is required for `instructor` (`instructor.tab` or `instructor.panel`)
and for `chatbot` (`chatbot.sidebar` or `chatbot.header`). It is forbidden for
the admin destinations.

### `permission`

`permission` is required for the admin destinations and maps to
`has_access(resource, permission, cookie_me)`.

- `permission.resource` MUST be one of the `AuthResource` names defined in
  `cat/auth/permissions.py`: `SYSTEM`, `CHESHIRE_CAT`, `EMBEDDER`, `MEMORY`,
  `CHAT`, `SETTING`, `LLM`, `AGENTIC_WORKFLOW`, `AUTH_HANDLER`, `FILE_MANAGER`,
  `CHUNKER`, `CONTEXT_RETRIEVER`, `VECTOR_DATABASE`, `USERS`, `UPLOAD`,
  `PLUGIN`, `ANALYTICS`.
- `permission.permission` MUST be one of `READ`, `WRITE`, `DELETE`.

`permission` is ignored for `instructor` and `chatbot`.

### `cat_endpoints`

`cat_endpoints` is required (it MAY be an empty array) for `instructor` and
`chatbot`, and forbidden for the admin destinations. Each entry is a string of
the form `"METHOD /path"`:

- `METHOD` MUST be `GET` or `POST`.
- `path` MUST start with `/`.
- `*` is allowed ONLY as the final character and means "prefix with separator":
  `/custom/batch/v1/*` matches `/custom/batch/v1/x` but NOT
  `/custom/batch/v1x`.
- Forbidden in `path`: `://`, `?`, `#`, `..`, `//`, CRLF.
- The whole entry MUST be at most 512 characters.

### `launch`

`launch` is required for `instructor` and `chatbot` and has the shape
`{label, icon, mode}` where `mode` is `panel` or `modal`.

## Settings contract (the two checkboxes)

For EVERY `instructor` or `chatbot` destination a plugin ships, its `Settings`
model MUST declare the matching boolean, with a fixed name and default:

```python
from pydantic import Field
from cat.looking_glass.models import PluginSettingsModel


class Settings(PluginSettingsModel):
    ui_instructor_enabled: bool = Field(
        default=True,
        title="Show instructor components",
        description="Enable this plugin's components in the instructor dashboard for this agent.",
    )
    ui_chatbot_enabled: bool = Field(
        default=True,
        title="Show chatbot components",
        description="Enable this plugin's components in the student chat (and embedded widget) for this agent.",
    )
```

- Settings are already per-agent: `agents:<id>:plugins:<plugin_id>` for an
  agent, `system:plugins:<plugin_id>` for the system agent.
- ADMIN renders these fields with the generic form (`render_json_form`) only
  when the plugin is active for the selected agent. No new UI is needed: the
  two checkboxes appear on their own.
- Hosts read the values with
  `client.plugins.get_plugin_settings(plugin_id, agent_id)`.
- A missing key means the component is enabled, and the host logs a warning.
  This is tolerance, NOT a security gate.
- The field is not required when the plugin ships no component for that
  destination.

## Limits

- Manifest `ui.json` MUST be at most 64 KiB.
- An ADMIN module MUST be at most 512 KiB.
- A RITA asset MUST be at most 5 MiB.
- A plugin MUST declare at most 20 components.
- Duplicate `plugin_id` or duplicate component `id` causes the plugin to be
  rejected.

## Runtime contract

- An ADMIN component module MUST expose `def render(ctx)`.
- A RITA component module MUST export
  `export function mount(target, ctx) -> () => void`. The returned function is
  the unmount/cleanup callback.

## Import safety of ADMIN modules

CAT imports EVERY `.py` file under a plugin folder. Therefore every
`admin/**.py` module MUST be import-safe:

- No module-level `import streamlit` and no module-level `app.*` import.
- No side effects at import time.
- All work happens inside `render(ctx)`; imports that need the host runtime are
  lazy, inside `render`.

## Asset digest and public URL

For each RITA asset the host computes
`digest = sha256(file_bytes).hexdigest()` (64 hex characters). The public URL is:

```
/lti/plugin-ui/<plugin_id>/<digest>/<asset-rel-path>
```

The host receives the URL ready-made in the manifest; plugins do not build it.

## Proxy allowlist

The proxy allowlist key is the pair `(METHOD, path)`. A `GET` declaration does
not authorize `POST` on the same path, and vice versa.

## Trust model

- Plugin code is trusted: it runs in the same trust domain as the plugin's
  Python inside CAT.
- JS assets are public, like the host bundles.
- Data is always authenticated.

# Plugin UI exports (schema 1)

This document is the canonical contract for UI that a plugin exports to the
hosts. It lives at `docs/plugins/plugin-ui/` in the core repository. A plugin
declares its UI in a single `ui.json` manifest; the hosts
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
  "plugin_id": "cat_bulk_actions",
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
{"schema": 1, "plugin_id": "cat_bulk_actions",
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
    "cat_endpoints": ["GET /custom/bulk/v1/ingest_status"],
    "rita": {"read": ["lti.context", "plugin.settings"],
             "write": ["plugin.settings.update"]}, "order": 10},
   {"id": "student-tools", "title": "Tools", "icon": "🧠",
    "destination": "chatbot",
    "module": "rita/dist/student-tools.js", "slot": "chatbot.sidebar",
    "launch": {"label": "Tools", "icon": "🧠", "mode": "panel"},
    "cat_endpoints": ["GET /custom/bulk/v1/student_status"], "order": 10}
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
| `rita` | no | instructor, chatbot | optional capability allowlist, see below |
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
  `/custom/bulk/v1/*` matches `/custom/bulk/v1/x` but NOT
  `/custom/bulk/v1x`.
- Forbidden in `path`: `://`, `?`, `#`, `..`, `//`, CRLF.
- The whole entry MUST be at most 512 characters.

### `launch`

`launch` is required for `instructor` and `chatbot` and has the shape
`{label, icon, mode}` where `mode` is `panel` or `modal`.

### `rita`

`rita` is an OPTIONAL capability allowlist for `instructor` and `chatbot`
components; it is forbidden for the admin destinations. Its shape is
`{"read": [capability, ...], "write": [capability, ...]}`, both keys optional,
`additionalProperties` false, at most 20 entries per list, and each capability
name MUST match `^[a-z][a-z0-9_.]{1,63}$`. Capability names are host-defined
(the host publishes the set it implements); the manifest only declares which of
them this component may call. The allowlist is per component, never per plugin,
and it carries no token: the host injects the session credential itself, so a
component never sees or forwards one. The host enforces the declared list on
every call and applies its own redaction, scheme validation, audit and
idempotency rules; declaring a capability grants nothing beyond what the host
already permits for that destination and role.

#### v1 capabilities

The host implements a small, closed set of named capabilities. A component may
only call a name it declared under the matching `read` or `write` list.

| Capability | Kind | Surfaces | Returns |
| --- | --- | --- | --- |
| `lti.context` | read | instructor, chatbot | The caller's LTI context (surface, agent id, user id, display name, roles, owned chats). |
| `agent.config` | read | instructor | `{agentId, metadata}` only. |
| `plugin.settings` | read | instructor | The resolved plugin's settings for the agent, redacted. |
| `plugin.settings.update` | write | instructor | The merged settings after a read-merge-write, redacted. |

`agent.config` v1 returns only `{agentId, metadata}`. It does not expose the
agent name, LLM or vector database: the SDK `AgentOutput` used here carries only
those two fields, and the host does not invent the rest.

#### Invariants

- **No token in the plugin.** The session credential stays in the host. A
  component never receives, stores or forwards it; the host attaches it to the
  outbound call.
- **Per-component allowlist, validated server-side.** The host re-reads the
  component's declared `read`/`write` list on every call and rejects a name that
  is unknown or not declared for that kind. The manifest is a declaration, not a
  grant.
- **Redaction with `SUFFIX_TO_CRYPT`.** Any string value whose key contains
  `_key`, `_secret` or `_password` is masked (`********`) before it leaves the
  host, recursively through dicts and lists. This mirrors CAT's own masking,
  because the host's service token does carry plugin write permission.
- **Writes validated against the plugin `scheme`.** A write may only touch keys
  the plugin's real settings `scheme` declares; unknown keys and secret-bearing
  keys are refused. CAT itself ignores unknown keys, so the host enforces this.
- **Read-merge-write.** CAT's `save_settings` overwrites the whole dict, so a
  write reads the current settings, merges the validated keys and persists the
  result, leaving untouched keys intact.
- **Audit, idempotency and rate limit.** Every call emits one structured audit
  line (never the payload or a secret). Writes are idempotent for 60 seconds on
  a server-derived key, so a retry returns the same result and audit id without
  a second write, and writes are rate limited per session (30 per minute).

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

**Plugin scope.** Per-agent plugin routes answer **400** for the `system` agent
(use `/plugins/system/*` instead). Plugin settings/details answer **404** when the plugin is not active
for the requested scope (per-agent or system).

## Code fields (JSON/YAML)

ADMIN renders a shared code editor for settings fields that hold structured
text. Activation is declarative, never heuristic:

- A `str` settings field whose descriptor declares `format: json` or
  `format: yaml` renders the matching editor, even when the value is empty or
  single-line (the declaration makes it multiline).
- A `dict` or `list` settings field renders the JSON editor.
- Single-line fields and plain multiline prompts without `format` are
  unchanged.

The content schema travels one of three ways:

- inline on a string field as `x-schema`;
- as the nested property schema for a factory `object`/`array` field;
- passed explicitly by an ADMIN page to
  `ctx.render_code_field(language, value, key=..., schema=..., completions=...)`.

Open schemas use `additionalProperties: true`: unknown keys are suggested,
never rejected. Plugin-settings nested schemas and `x-schema` are not forwarded
by the current SDK, so a plugin that needs them must pass the schema explicitly
(documented limitation).

**Old-ADMIN compatibility.** A plugin page must resolve the helper with
`getattr(ctx, "render_code_field", None)` and fall back to `st.text_area` when
it is absent, so the page keeps working against an ADMIN that predates the
helper.

JavaScript is not supported: only JSON and YAML are recognized.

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

## Adoption guide

This walkthrough takes a plugin from zero to a visible UI in both hosts. The
reference implementation is the `plugin_ui_fixture` plugin; copy its shape.

### 1. Create `ui.json`

Put the manifest at the plugin root. It declares the components, one
`destination` each. This example ships all four destinations:

```json
{"schema": 1, "plugin_id": "my_plugin",
 "components": [
   {"id": "system-tools", "title": "System tools", "icon": "🧪",
    "destination": "admin_system",
    "module": "admin/pages/system_tools.py",
    "permission": {"resource": "SYSTEM", "permission": "READ"}, "order": 10},
   {"id": "agent-tools", "title": "Agent tools", "icon": "🧰",
    "destination": "admin_agent",
    "module": "admin/pages/agent_tools.py",
    "permission": {"resource": "PLUGIN", "permission": "READ"}, "order": 20},
   {"id": "ingest-progress", "title": "Ingest progress", "icon": "⏳",
    "destination": "instructor",
    "module": "rita/dist/ingest-progress.js", "slot": "instructor.tab",
    "launch": {"label": "Ingest", "icon": "⏳", "mode": "panel"},
    "cat_endpoints": ["GET /custom/my_plugin/ingest_status"], "order": 10},
   {"id": "student-tools", "title": "Tools", "icon": "🧠",
    "destination": "chatbot",
    "module": "rita/dist/student-tools.js", "slot": "chatbot.sidebar",
    "launch": {"label": "Tools", "icon": "🧠", "mode": "panel"},
    "cat_endpoints": ["GET /custom/my_plugin/student_status"], "order": 10}
 ]}
```

`plugin_id` MUST equal the deployed folder name. The field rules are in
[Manifest shape](#manifest-shape) and [Component fields](#component-fields).

### 2. Add the ADMIN pages

Each `admin_system` / `admin_agent` component points at a `.py` module under
`admin/pages/`. The module exposes `def render(ctx)` and nothing else at import
time. CAT imports every `.py` under the plugin folder, so the module MUST be
import-safe: import `streamlit` (and any `app.*` module) **inside** `render`,
never at module level, and run no code at import time.

```python
# admin/pages/agent_tools.py
def render(ctx):
    import streamlit as st  # lazy: the host runtime is only present at render time

    st.subheader("Agent tools")
    st.write(f"Agent: {ctx.agent_id}")
```

### 3. Add the RITA assets

Each `instructor` / `chatbot` component points at a prebuilt ES module under
`rita/dist/`. The module exports `mount(target, ctx)` and returns an unmount
callback:

```js
// rita/dist/student-tools.js
export function mount(target, ctx) {
  const el = document.createElement("div");
  el.textContent = "Tools";
  target.appendChild(el);
  return () => el.remove();
}
```

The asset is served from a content-addressed URL; the host hands the ready-made
URL to the component, so the module never builds it. See
[Asset digest and public URL](#asset-digest-and-public-url).

### 4. Declare the two settings toggles

If the plugin ships an `instructor` or `chatbot` component, its `Settings` model
MUST declare the matching boolean. Both default to `True`:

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

ADMIN renders these two checkboxes with the generic form when the plugin is
active for the selected agent. The full contract is in
[Settings contract](#settings-contract-the-two-checkboxes).

### 5. Install and verify

Package the plugin (see [Packaging](#packaging)) and install the zip into the
CAT plugin folder, or upload it from ADMIN. The folder name is the plugin id.
Then:

- In ADMIN, select the `system` agent: the `admin_system` component appears. Select
  any other agent where the plugin is active: the `admin_agent` component appears.
- In RITA, open the instructor dashboard: the `instructor` component appears in
  its slot. Open the student chat: the `chatbot` component appears in its slot.
- The plugin settings form shows the two checkboxes; unchecking one hides that
  destination's components for the agent.

If a component does not appear, the loader rejected the manifest: the error names
the offending field (for example a missing `slot` or an unknown key).

## Packaging

A plugin that ships RITA components keeps a Vite project under `rita/` and
commits the built output to `rita/dist/`.

### Vite project

```
<plugin>/rita/package.json
<plugin>/rita/vite.config.ts
<plugin>/rita/src/<entry>.svelte
<plugin>/rita/dist/<entry>.js      # committed build output
```

Build each entry as a **standalone ES module**: set `build.lib` with the entry,
`formats: ['es']`, and `inlineDynamicImports: true`, and run one build per entry.
Inlining the dynamic imports guarantees no relative chunk import is emitted: the
asset URL is content-addressed per file, so a bundle that imports a sibling chunk
would break. Commit `rita/dist/`; the host serves those files directly and never
runs a build.

### `.zipignore`

`.zipignore` is the single source of exclusions for the shipped zip. It MUST NOT
exclude the files the hosts read:

- `ui.json`
- `admin/`
- `rita/dist/`
- `settings.py`

It MUST exclude the development set:

- `rita/src/`
- `rita/node_modules/`
- `rita/package*.json`
- `rita/vite.config.*`
- `tests/`
- `pyproject.toml`
- `Makefile`
- `package.sh`

### Build order

Build the assets before zipping, in `rita/`:

```bash
cd rita && npm ci && npm run build && cd ..
make zip
```

`npm ci` installs the locked dependencies, `npm run build` writes `rita/dist/`,
and `make zip` packages the plugin from the `.zipignore` set.

### Shipped-set safety test

The plugin's test suite MUST include a shipped-set safety test that opens the
built zip and AST-checks every shipped `.py` file: no module-level
`import streamlit`, no module-level `app.*` import, and no module-level call.
This catches an ADMIN page that would break the host's eager import. The
reference test is `plugin_ui_fixture/tests/test_shipped_safety.py`.

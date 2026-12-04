# Plugin UI exports (schema 1)

This document is the canonical contract for UI that a plugin exports to the
ADMIN. It lives at `docs/plugins/plugin-ui/` in the core repository. A plugin
declares its UI in a single `ui.json` manifest; the ADMIN reads that manifest
and renders the components. The JSON Schema in `ui.schema.json` encodes the
same rules and is the machine-readable source for validation.
`examples/ui.json` is the canonical, conformant example.

The keywords MUST, MUST NOT, SHOULD and MAY are normative.

## Layout

A plugin that exports UI MUST use this layout:

```
<plugin>/ui.json                     # the manifest (required)
<plugin>/admin/pages/<id>.py         # ADMIN component modules
```

`ui.json` sits at the plugin root. ADMIN modules live under `admin/pages/`.
The paths above are the convention; the binding rule is the `module` field
described below.

## Manifest shape

The manifest is a JSON object with exactly three top-level keys:

```json
{
  "schema": 1,
  "plugin_id": "my_plugin",
  "components": [ /* ... */ ]
}
```

- `schema` MUST be the integer `1`.
- `plugin_id` MUST equal the basename of the plugin folder and MUST match
  `^[a-z0-9_]{1,64}$`. Hyphens are not allowed: the deployed folder name is the
  id.
- `components` MUST be a single array. Each component has exactly ONE
  `destination`.

`additionalProperties` is `false` at every level of the manifest and of the
ADMIN components: unknown keys are rejected. The components of other hosts are
the exception, see [Destinations](#destinations).

### Canonical example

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
    "permission": {"resource": "PLUGIN", "permission": "READ"}, "order": 20}
 ]}
```

The same content lives in `examples/ui.json`.

## Destinations

The ADMIN renders two destinations:

| `destination` | Visible when |
| --- | --- |
| `admin_system` | selected agent == `system` AND plugin active for `system` AND `has_access(permission)` |
| `admin_agent` | selected agent != `system` AND plugin active for that agent AND `has_access(permission)` |

A manifest MAY also declare components for other hosts (other applications
built on the core) in the same `components` array. A component whose
`destination` is a string other than the two above belongs to that host: the
ADMIN skips it without validating it, and its keys and rules are defined by
the host that renders it. The limit of 20 components applies to the whole
manifest.

## Component fields

| Field | Required | Rule |
| --- | --- | --- |
| `id` | yes | unique within the plugin; `^[a-z0-9][a-z0-9_-]{0,63}$` |
| `title` | yes | non-empty display title |
| `icon` | no | short glyph or emoji |
| `destination` | yes | one of the two values above |
| `module` | yes | relative path to a `.py` file, see below |
| `permission` | yes | see below |
| `order` | no | integer sort hint, ascending |

### `module`

`module` MUST be a relative path to a `.py` file: no leading `/`, no `..`
segment, resolved inside the plugin directory.

### `permission`

`permission` maps to `has_access(resource, permission, cookie_me)`.

- `permission.resource` MUST be one of the `AuthResource` names defined in
  `cat/auth/permissions.py`: `SYSTEM`, `CHESHIRE_CAT`, `EMBEDDER`, `MEMORY`,
  `CHAT`, `SETTING`, `LLM`, `AGENTIC_WORKFLOW`, `AUTH_HANDLER`, `FILE_MANAGER`,
  `CHUNKER`, `CONTEXT_RETRIEVER`, `VECTOR_DATABASE`, `USERS`, `UPLOAD`,
  `PLUGIN`, `ANALYTICS`.
- `permission.permission` MUST be one of `READ`, `WRITE`, `DELETE`.

## Plugin scope

Per-agent plugin routes answer **400** for the `system` agent (use
`/plugins/system/*` instead). Plugin settings/details answer **404** when the
plugin is not active for the requested scope (per-agent or system).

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
- A plugin MUST declare at most 20 components.
- Duplicate `plugin_id`, or a duplicate `id` among the ADMIN components, causes
  the plugin to be rejected.

## Runtime contract

An ADMIN component module MUST expose `def render(ctx)`.

## Import safety of ADMIN modules

CAT imports EVERY `.py` file under a plugin folder. Therefore every
`admin/**.py` module MUST be import-safe:

- No module-level `import streamlit` and no module-level `app.*` import.
- No side effects at import time.
- All work happens inside `render(ctx)`; imports that need the host runtime are
  lazy, inside `render`.

## Trust model

- Plugin code is trusted: it runs in the same trust domain as the plugin's
  Python inside CAT.
- Data is always authenticated.

## Adoption guide

This walkthrough takes a plugin from zero to a visible UI in the ADMIN.

### 1. Create `ui.json`

Put the manifest at the plugin root, as in the
[canonical example](#canonical-example). `plugin_id` MUST equal the deployed
folder name. The field rules are in [Manifest shape](#manifest-shape) and
[Component fields](#component-fields).

### 2. Add the ADMIN pages

Each component points at a `.py` module under `admin/pages/`. The module
exposes `def render(ctx)` and nothing else at import time. CAT imports every
`.py` under the plugin folder, so the module MUST be import-safe: import
`streamlit` (and any `app.*` module) **inside** `render`, never at module
level, and run no code at import time.

```python
# admin/pages/agent_tools.py
def render(ctx):
    import streamlit as st  # lazy: the host runtime is only present at render time

    st.subheader("Agent tools")
    st.write(f"Agent: {ctx.agent_id}")
```

### 3. Install and verify

Package the plugin (see [Packaging](#packaging)) and install the zip into the
CAT plugin folder, or upload it from ADMIN. The folder name is the plugin id.
Then, in ADMIN, select the `system` agent: the `admin_system` component
appears. Select any other agent where the plugin is active: the `admin_agent`
component appears.

If a component does not appear, the loader rejected the manifest: the error names
the offending field (for example a missing `permission` or an unknown key).

## Packaging

### `.zipignore`

`.zipignore` is the single source of exclusions for the shipped zip. It MUST NOT
exclude the files the ADMIN reads:

- `ui.json`
- `admin/`
- `settings.py`

It MUST NOT exclude `pyproject.toml` either: the core installs the plugin's
dependencies from it. It SHOULD exclude the development set, e.g. `tests/`,
`Makefile`, `package.sh`.

### Shipped-set safety test

The plugin's test suite MUST include a shipped-set safety test that opens the
built zip and AST-checks every shipped `.py` file: no module-level
`import streamlit`, no module-level `app.*` import, and no module-level call.
This catches an ADMIN page that would break the host's eager import.

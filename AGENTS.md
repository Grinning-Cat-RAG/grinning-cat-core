# AGENTS.md — Grinning-Cat-RAG/grinning-cat-core

Grinning Cat core: a multi-tenant agent server that evolved from the Cheshire Cat core, served by FastAPI (`cat.startup:grinning_cat_api`). Every agent has its own settings, plugins, memory and vector collection. This file adds what is specific to this repository.

## Layout
- `cat/` is the core. `cat/core_plugins/*` are the built-in plugins and `cat/plugins/*` the optional ones; `cat/services/factory/*` holds the replaceable-class seams.
- `tests/` is the suite of the core (`testpaths = ["tests"]` in `pyproject.toml`). Every plugin under `cat/plugins` has its own suite.
- `migrations/` holds the database migrations; `scripts/` holds `converge/`, `install_plugin_requirements.py` and `hash_plugin_requirements.py`; `docker/entrypoint.sh` is the container entrypoint.

## Commands (Makefile)
- `make install`: `uv sync --frozen`, then `scripts/install_plugin_requirements.py` and `scripts/hash_plugin_requirements.py`, which install the dependencies declared by the plugins and write their `.requirements_hash` files. `Dockerfile:dhi` does the same at build time.
- `make update`: `uv sync --upgrade`, which regenerates `uv.lock`. Commit the lock in its own `chore(deps)` commit, never with a feature.
- `make check`: `uv sync --check`, the consistency between `pyproject.toml` and the lock.
- `make test [args=...]`: pytest with coverage inside the `grinning_cat_core` container of this repository's `compose.yml`.
- `make dev` and `make dhi`: the hardened image from `Dockerfile:dhi`, tagged `grinning-cat-core:dev-full` and `grinning-cat-core:dhi-full`.
- `make migrate` and `make make-migration args="<comment>"`: apply and create database migrations through `migrations/manage_migrations.py`.

## Tests and data safety
- `tests/conftest.py` sets `CAT_REDIS_DB=1` before the `Database` singleton is created and refuses to `flushdb()` when the client is bound to another database. Keep both guards: never point a test at db 0.
- A core test may cover the core's abstract contract with a fake implementation defined in `tests/`.
- Plugin code is tested in the plugin's own `tests/`, with self-contained scripts: the whole body, imports included, lives inside `if __name__ == "__main__":`, because the host imports every `.py` file under a plugin folder. Every shipped `.py` file must stay import-safe.

## Conventions
- Python >=3.11,<3.14 (`pyproject.toml`). Dependencies are managed with `uv` only, never with `pip`. Ruff uses `line-length = 120` (`ruff.toml`).
- Prefer a plugin over a change under `cat/`. A core change states, in its commit message, why an existing hook or factory was not enough.
- Plugins never access Redis directly: they use `cat.db.crud`. Custom HTTP endpoints live in plugins, never in the core.
- The core refuses to start without `CAT_JWT_SECRET` (at least 32 characters) and `CAT_REDIS_HOST`; the full list of variables is in `.env.example`.

## Dependencies
- A plugin declares its dependencies in its own `pyproject.toml`; a `requirements.txt` is not supported. All the plugin dependencies are resolved together with the root project in one lock.

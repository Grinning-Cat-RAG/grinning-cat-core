# Upstream proposal: simplifying the CAT core

Status: discussion draft. Nothing in this document is implemented. It is a proposal for the CAT core maintainers, not an execution plan and not a code change.
Scope: `grinning-cat-core`, branch `feat/restore-dev-with-plugins`, 135 Python files, about 23.7k LOC. Each item states the problem, the options, a recommendation, the impact of adopting it, and the code evidence. Line numbers refer to the working tree at the time of writing.

---

## Goal and non-goals

**Goal.** Reduce the core to the smallest surface that still owns the contracts, by:

1. removing duplicated implementations and reusing existing helpers;
2. collapsing copy-pasted route handlers;
3. removing dead and work-in-progress code;
4. simplifying the most complex methods;
5. fixing latent bugs found during the audit.

**Non-goals.** No rewrite of the ingestion engine, the plugin loader, or the vector abstraction. No plugin-facing contract change in Phases 0 to 2. No removal of core plugins without a product decision. No new dependencies.

**Principle.** Every change is behaviour-preserving unless it is listed as a bug fix. The repository convention of "failing-first proof" plus a characterization test applies to every item: write the test that pins current behaviour (or reproduces the bug) before touching the code.

---

## Method and evidence

The audit combined:

- a fresh codebase-memory graph index (4,196 nodes, 24,957 edges, 168 `SIMILAR_TO` edges, per-function complexity metrics);
- a full read of all 135 Python files;
- `ruff check cat/` (clean, so lint is not a lever here);
- targeted greps to confirm call sites and dead code.

The strongest signal is structural similarity. Several settings routes score `SIMILAR_TO` 1.000, the Redis key builders are near-identical, and several helper pairs are exact copies. These are mechanical, low-risk reductions. The complex methods and God classes are higher risk and need upstream agreement before any split.

---

## Findings at a glance

| Area | Occurrences | Estimated removable LOC | Risk |
| --- | --- | --- | --- |
| Factory settings routes | 8 modules x 3 handlers | ~450-500 | Low |
| Redis key builders (`format_key`) | 8 implementations | ~80-100 | Low |
| Duplicate helper groups | ~12 | ~120-150 | Low |
| Dead code / WIP | 2 utils + 8 models + no-op overrides | ~120 | Low |
| Over-complex methods | ~15 | ~200 (reorganisation) | Medium |
| God classes | 6 | ~300-500 (split) | High |
| Latent bugs | 7 | - | Low (fix) |

A realistic low-risk reduction is about 800-900 LOC (roughly 3.5 to 4 percent of the core), plus 7 bug fixes. The God-class splits are the largest lever but carry the most risk and need a product decision.

---

## Phase 0: correctness and dead code (no API change)

These are small, independent fixes. They should land first, ideally as a separate backportable PR, because they are defects rather than refactors.

### 0.1 AuthResource copy-paste bugs

**Problem.** Two route modules copy the wrong `AuthResource` into `check_permissions`. `cat/routes/chunker.py:39` guards `get_chunker_setting` with `AuthResource.AUTH_HANDLER` instead of `AuthResource.CHUNKER`. `cat/routes/context_retriever.py:31` and `:48` guard the get and upsert handlers with `AuthResource.AUTH_HANDLER` instead of `AuthResource.CONTEXT_RETRIEVER`. The list handler in each module uses the correct resource, so the defect is only on the per-item routes. This is an authorization defect: a principal allowed to read auth handlers can read chunker and context-retriever settings.

**Options.** A: leave as is (wrong). B: fix the resource on each handler and add a route-level test that asserts the required resource.

**Recommendation.** B. Fix the three call sites and add a test per route that asserts the permission check uses the module's own resource.

**Impact.** Behaviour change is intentional and security-positive. Backportable on its own. No API shape change.

**Evidence.** `cat/routes/chunker.py:39`; `cat/routes/context_retriever.py:31`, `:48`; correct usage at `cat/routes/chunker.py:22` and `cat/routes/context_retriever.py:14`.

### 0.2 JSONParser passes a non-string `page_content`

**Problem.** `cat/core_plugins/base_plugin/parsers/json_parser.py:10` does `text = json.load(file)`, which returns a dict, then yields `Document(page_content=text, ...)`. Downstream `_embed_documents` filters on `doc_.page_content.strip()` (`cat/rabbit_hole/core.py:963`), which fails on a dict. The parser is registered for `application/json` at `cat/core_plugins/base_plugin/hooks/rabbithole.py:39`, so any JSON upload hits this path.

**Options.** A: serialise the parsed object back to a string. B: flatten to text. C: reject JSON at registration.

**Recommendation.** A, serialise with `json.dumps` (or a documented flattening) so `page_content` is always a string, and add a parser test that asserts the yielded document has a string `page_content`.

**Impact.** Fixes a crash on JSON ingestion. No API change.

**Evidence.** `cat/core_plugins/base_plugin/parsers/json_parser.py:10`; `cat/core_plugins/base_plugin/hooks/rabbithole.py:39`; `cat/rabbit_hole/core.py:963`.

### 0.3 TableParser uses an unbound `content`

**Problem.** `cat/core_plugins/base_plugin/parsers/table_parser.py:15-21` assigns `content` only for Excel mimetypes and `text/csv`. Any other mimetype reaches `content.to_dict()` at line 21 with `content` unbound, raising `UnboundLocalError`.

**Options.** A: add an explicit `else` that raises a clear error. B: fall back to a text parser. C: restrict registration to the supported mimetypes.

**Recommendation.** A, an explicit `else` that raises a descriptive error, plus a test for an unsupported mimetype. Option C is a reasonable follow-up but changes registration.

**Impact.** Turns a confusing crash into a clear error. No API change.

**Evidence.** `cat/core_plugins/base_plugin/parsers/table_parser.py:15-21`.

### 0.4 `_ingest_memory` dimension check is inverted

**Problem.** `cat/rabbit_hole/core.py:268` builds `len_mismatch = [len(p.vector) == embedder_size for p in points]` and then raises `if not any(len_mismatch)`. The list marks vectors that *match*, so the guard raises when every vector matches and passes when some do not. The check should reject when any vector differs.

**Options.** A: `[len(p.vector) != embedder_size ...]` with `any`. B: `all(len(p.vector) == embedder_size ...)` and raise when false.

**Recommendation.** B, `if not all(...)`, which reads as the intended invariant. Add a mixed-dimension test.

**Impact.** Fixes a latent data-integrity bug. No API change.

**Evidence.** `cat/rabbit_hole/core.py:268-271`.

### 0.5 Contradictory filter in `get_all_tenant_points_from_files`

**Problem.** `cat/services/factory/vector_db.py:1059-1073` builds a filter that combines `must_not` with `MatchText(text="http")` and `must` with `MatchValue(value="^http")` on the same `metadata.source` field. The two clauses contradict each other, so the result is either empty or depends on backend semantics. The intent (per the comments) is to select file sources and exclude URL sources.

**Options.** A: keep only the `must_not` clause (exclude sources containing `http`). B: keep only the `must` clause with a proper prefix match. C: use a single explicit criterion and document it.

**Recommendation.** C, pick one criterion (exclude URL sources via `must_not`), and add a test with one URL source and one file source. Verify the caller `get_source_urls` (`cat/routes/rabbit_hole.py:242`) still returns the expected set.

**Impact.** Fixes a filter that cannot match its stated intent. No API change.

**Evidence.** `cat/services/factory/vector_db.py:1059-1073`; caller `cat/routes/rabbit_hole.py:242`.

### 0.6 Non-evaluated f-string in analytics logging

**Problem.** `cat/core_plugins/analytics/cruds/llm.py:88` logs the literal text `key.replace(KEY_PREFIX + ':', '')` inside an f-string, so the expression is never evaluated. The embeddings module does it correctly at `cat/core_plugins/analytics/cruds/embeddings.py:73`.

**Options.** A: evaluate the expression before the f-string, matching embeddings. B: leave it (wrong).

**Recommendation.** A.

**Impact.** Logging only. No API change.

**Evidence.** `cat/core_plugins/analytics/cruds/llm.py:88`; correct form at `cat/core_plugins/analytics/cruds/embeddings.py:73`.

### 0.7 Dead and work-in-progress code

**Problem.** Several symbols have no callers or are explicitly marked work-in-progress:

- `cat/services/memory/models.py:31-85` defines `SparseVector`, `Image`, `InferenceObject`, `Vector`, `VectorOutput`, `VectorStruct`, `VectorStructOutput`, and `Payload`. None is used outside the file. `Document` (line 39) is used for Qdrant BM25 at `cat/services/factory/vector_db.py:1146` and must stay.
- `cat/utils.py:172` `explicit_error_message` and `cat/utils.py:528` `is_cuda_available` have no callers.
- `cat/core_plugins/base_plugin/plugin_events.py:57` `load_settings` and `:80` `save_settings` return `{}` and duplicate the default `Plugin` behaviour.

**Options.** A: remove all of it. B: keep the WIP models if they are a planned feature. C: remove the utils and the no-op overrides, keep the models pending a product decision.

**Recommendation.** C for the safe part: remove the two unused utils and the no-op overrides after a test check. The WIP models need an upstream answer (see open question 6) before removal.

**Impact.** Removes dead code. The no-op overrides must be removed only after confirming no plugin relies on the base-plugin hook returning `{}`.

**Evidence.** `cat/services/memory/models.py:31-85`; `cat/services/factory/vector_db.py:1146`; `cat/utils.py:172`, `:528`; `cat/core_plugins/base_plugin/plugin_events.py:57`, `:80`.

### 0.8 Replace `_glob_escaped` with `crud.escape_glob`

**Problem.** `_glob_escaped` is duplicated at `cat/db/cruds/conversations.py:408` and `cat/db/cruds/ingestions.py:136`. An existing helper `crud.escape_glob` at `cat/db/crud.py:165` already does the same job and is used by `agent_deletion.py`.

**Options.** A: keep the duplicates. B: import and use `crud.escape_glob` in both modules.

**Recommendation.** B.

**Impact.** Removes two copies of a security-relevant escaping function. No API change.

**Evidence.** `cat/db/cruds/conversations.py:408`; `cat/db/cruds/ingestions.py:136`; `cat/db/crud.py:165`.

---

## Phase 1: mechanical deduplication (no API change)

### 1.1 One generic factory settings router

**Problem.** Eight route modules repeat the same three handlers (list, get, upsert) with near-identical bodies. The only differences are the `AuthResource`, the `factory_allowed_handler_name`, the `setting_category`, the `schema_name`, and an optional post-upsert side effect. The graph scores these handlers `SIMILAR_TO` 1.000.

| Module | LOC | Post-upsert side effect |
| --- | --- | --- |
| `cat/routes/chunker.py` | 75 | `resume_agent` |
| `cat/routes/embedder.py` | 82 | `embed_all_in_cheshire_cats` |
| `cat/routes/llm.py` | 63 | none |
| `cat/routes/context_retriever.py` | 62 | none |
| `cat/routes/auth_handler.py` | 62 | none |
| `cat/routes/agentic_workflow.py` | 66 | none |
| `cat/routes/vector_database.py` | 94 | `transfer_vector_points_from` |
| `cat/routes/file_manager.py` | 218 (3 settings handlers) | `transfer_files_from` |

**Options.** A: keep the copies. B: a `build_factory_router(...)` factory that takes the resource, handler name, category, schema, and an optional side-effect closure. C: extract only the shared body into a helper and keep explicit handlers.

**Recommendation.** B. It removes the most duplication. **Critical constraint:** pass an explicit `name=` to `add_api_route`, because `cat/startup.py:71-72` `custom_generate_unique_id` uses `route.name` as the OpenAPI operation id. Preserve paths, tags, response models, and the exact function names. Snapshot the OpenAPI document before and after.

**Impact.** Large LOC reduction. The main risk is a changed operation id, which would break SDK and ADMIN clients. The OpenAPI snapshot is the guard.

**Evidence.** The eight modules above; `cat/startup.py:71-72`.

### 1.2 One Redis key builder

**Problem.** Eight modules define a `format_key` with the same shape:

- `cat/db/cruds/settings.py:10`
- `cat/db/cruds/plugins.py:10`
- `cat/db/cruds/users.py:28`
- `cat/db/cruds/conversations.py:29`
- `cat/db/cruds/ingestions.py:123`
- `cat/core_plugins/webhooks/crud.py:11`
- `cat/core_plugins/analytics/cruds/embeddings.py:13`
- `cat/core_plugins/analytics/cruds/llm.py:19`

**Options.** A: keep per-module builders. B: a `cat/db/keys.py` with `agent_key(agent_id, *parts)` and `system_key(*parts)`, plus thin per-module wrappers that keep the public `format_key` name. C: a single `format_key` in `cat/db/database.py`.

**Recommendation.** B. It centralises the key grammar while keeping the public names stable. Pin the exact key strings in a test so a refactor cannot silently change the Redis layout.

**Impact.** Removes duplication. Redis keys must stay byte-identical; the key snapshot test is the guard.

**Evidence.** The eight `format_key` definitions above.

### 1.3 Merge duplicate helpers

**Problem.** Several helper pairs are exact or near-exact copies.

| Duplicate pair | Location | Merge into |
| --- | --- | --- |
| `delete_setting_by_id` / `delete_settings_by_category` | `cat/db/cruds/settings.py:168`, `:187` | `_delete_by_path` |
| `get_analytics` (LLM / embeddings) | `cat/core_plugins/analytics/cruds/llm.py:35`, `embeddings.py:27` | `get_analytics(pattern, expected_parts)` |
| `after_file_manager_transfer_on_agent` / `after_vector_memory_transfer_on_agent` | `cat/core_plugins/webhooks/webhooks.py:186`, `:199` | `_notify_transfer` |
| `_on_listener_done` / `_on_handler_done` | `cat/core_plugins/march_hare/march_hare.py:153`, `:164` | `_on_task_done` |
| `_not_allowed` / `_not_authorized` (HTTPAuth / WebSocketAuth) | `cat/auth/connection.py:145-157` | two methods in `ConnectionAuth` choosing by `connection.scope["type"]` |
| `_ingestion_url_downloading` / `_ingestion_url_downloaded` | `cat/rabbit_hole/core.py:210`, `:216` | `_ingestion_url_status` |
| `to_document_recall` (CatTool / CatMcpClient) | `cat/looking_glass/mad_hatter/decorators/tool.py:96`, `mcp_client.py:114` | `CatProcedure._document_recall` |
| `_root_lock_constraints` (core / script) | `cat/looking_glass/mad_hatter/plugin.py:346`, `scripts/install_plugin_requirements.py:40` | shared module |
| `settings_schema()` | `cat/core_plugins/memory/settings.py:13`, `mgmt_message/settings.py:23`, `white_rabbit/settings.py:12` | `plugin_settings_schema` |
| `_eq` (DummyFileManager / LocalFileManager) | `cat/services/factory/file_manager.py:363`, `cat/core_plugins/base_plugin/file_managers/custom.py:44` | default in `BaseFileManager._eq` |
| `DummyFileManager` no-op body | `cat/services/factory/file_manager.py:338-365` | default no-op in `BaseFileManager` |

**Options.** A: keep the copies. B: merge each pair into the target named above.

**Recommendation.** B, one pair per commit, each with a characterization test.

**Impact.** Removes about 120-150 LOC. The `_eq` and `DummyFileManager` merges touch the file-manager base class, so they need a test that the dummy and local managers still compare and behave as before.

**Evidence.** The locations in the table.

---

## Phase 2: complex method refactors (internal only)

These methods are long and have high cognitive complexity. The refactors are internal: no signature or behaviour change. Each needs a characterization test before the split.

| Method | File | LOC | Cognitive | Suggested split |
| --- | --- | --- | --- | --- |
| `users._get_user_by` | `cat/db/cruds/users.py:250` | 68 | 41 | lookup branches |
| `march_hare._listener_loop` | `cat/core_plugins/march_hare/march_hare.py:175` | 71 | 45 | read / backoff / dispatch |
| `rabbit_hole._ingest_file` | `cat/rabbit_hole/core.py:296` | 107 | 38 | resolve / keep / run / notify |
| `ConnectionAuth.__call__` | `cat/auth/connection.py:51` | 83 | 30 | core auth / agent auth / chat |
| `users.get_users_stream` | `cat/db/cruds/users.py:128` | 71 | 28 | shared pagination with `get_users` |
| `routes.utilities.factory_reset` | `cat/routes/utilities.py:89` | 57 | 28 | memory / settings / plugin folders |
| `users.get_users` | `cat/db/cruds/users.py:46` | 80 | 23 | shared pagination with `get_users_stream` |
| `BillTheLizard.create_cheshire_cat` | `cat/looking_glass/bill_the_lizard.py:177` | 73 | 22 | lock / create / rollback |
| `BillTheLizard.embed_all_in_cheshire_cats` | `cat/looking_glass/bill_the_lizard.py:350` | 66 | 22 | adopt / init / re-embed |
| `plugin._install_requirements_sync` | `cat/looking_glass/mad_hatter/plugin.py:680` | 72 | 19 | lock / compile / install |
| `rabbit_hole._merge_short_chunks` | `cat/rabbit_hole/core.py:1067` | 59 | 12 | simplify nested closures |
| `QdrantHandler._get_all_points` | `cat/services/factory/vector_db.py:974` | 44 | 4 | recursion to loop |
| `CheshireCat.embed_procedures` | `cat/looking_glass/cheshire_cat.py:192` | 72 | 14 | collect / embed / cleanup / retry |

**Naming collision.** `RabbitHole._split_text` (`cat/rabbit_hole/core.py:1028`) and `split._split_text` (`cat/rabbit_hole/split.py:21`) share a name but do different things: the first splits documents, the second splits text. Rename the first to `_split_documents` to remove the ambiguity.

**Options.** A: leave the methods. B: split each as suggested, one commit per method, with a characterization test.

**Recommendation.** B, in the order above (highest cognitive first), but only after Phase 0 and Phase 1 land.

**Impact.** About 200 LOC of reorganisation, no behaviour change. Medium risk because the methods sit on hot paths (auth, ingestion, user listing).

**Evidence.** The locations in the table; `cat/rabbit_hole/split.py:21`.

---

## Phase 3: God-class split (needs upstream agreement)

These classes are large and have many responsibilities. Splitting them is the biggest lever for "reduce the core", but it is also the highest risk and, for the vector handler, a plugin-facing breaking change.

| Class | File | LOC (approx) | Cognitive |
| --- | --- | --- | --- |
| `Plugin` | `cat/looking_glass/mad_hatter/plugin.py:44` | 883 | 52 |
| `RabbitHole` | `cat/rabbit_hole/core.py:165` | 1,161 | 42 |
| `QdrantHandler` | `cat/services/factory/vector_db.py:531` | 639 | 33 |
| `BaseVectorDatabaseHandler` | `cat/services/factory/vector_db.py:52` | 477 | 31 |
| `MadHatter` | `cat/looking_glass/mad_hatter/mad_hatter.py:30` | 535 | 32 |
| `BillTheLizard` | `cat/looking_glass/bill_the_lizard.py:65` | 648 | 28 |
| `CheshireCat` | `cat/looking_glass/cheshire_cat.py:30` | 600 | 26 |
| `BaseFileManager` | `cat/services/factory/file_manager.py:21` | 322 | 26 |

**Recommendations, in value/risk order:**

1. `Plugin` into `PluginRequirementsInstaller` (about 350 LOC) and `PluginSettingsStore` (about 120 LOC). Highest value, contained risk.
2. `RabbitHole` into `SourceBytes` and `SourceNotifier`.
3. `BaseVectorDatabaseHandler` into `VectorRead`, `VectorWrite`, and `VectorAdmin` protocols. This is a plugin-facing breaking change: it needs a deprecation path and coordination with the plugin repositories, and it must be a separate PR.
4. `MadHatter` into discovery/activation versus hook execution.
5. `BillTheLizard` and `CheshireCat` only after the above.

**Options.** A: leave the classes. B: split in the order above, one class per PR.

**Recommendation.** B, starting with `Plugin`. Item 3 is conditional on the upstream answer to open question 3.

**Impact.** About 300-500 LOC of movement. High risk. Item 3 changes the plugin contract and needs a deprecation cycle.

**Evidence.** The class locations in the table.

---

## Phase 4: core versus plugins (product decision)

**Problem.** Several modules under `cat/core_plugins/` are product features rather than instance infrastructure. Candidates to move out: `analytics`, `webhooks`, `conversation_history`, `interactions`, `why`. Modules that should stay because they are instance infrastructure: `white_rabbit`, `march_hare`, `mgmt_message`.

**Options.** A: keep everything in the core. B: move the feature modules to installable plugins.

**Recommendation.** Treat this as a product decision, not a refactor. It is the largest lever for "reduce the core", but it changes the installation story and the test matrix, so it needs an explicit upstream decision before any code moves.

**Impact.** High. Changes what ships by default and how the test matrix is organised.

**Evidence.** The module list under `cat/core_plugins/`.

---

## Compatibility and migration

- **Plugin API.** Unchanged in Phases 0 to 2. Phase 3 item 3 is breaking and needs a deprecation path.
- **Redis keys.** Must stay byte-identical. Pin the exact strings in a test (Phase 1.2).
- **OpenAPI operation ids.** Preserved because `custom_generate_unique_id` uses `route.name` (`cat/startup.py:71-72`). Snapshot the OpenAPI document before and after Phase 1.1.
- **Bug fixes.** The Phase 0 fixes are intentional behaviour changes. List them in the PR description and changelog.
- **Consumers.** SDK and ADMIN consume the settings routes. The OpenAPI snapshot is the guard that their operation ids do not move.

---

## Verification strategy

- **Failing-first proof** for every bug fix: a test that reproduces the defect before the fix.
- **Characterization tests** before each refactor: pin current behaviour, then refactor.
- **OpenAPI snapshot** before and after Phase 1.1.
- **Redis key snapshot** before and after Phase 1.2.
- **Full CI** exactly as CI runs it, on the PR head, before proposing any PR.
- **Manual QA:** `curl` the settings routes; a SDK/ADMIN smoke test for operation ids.

---

## Effort and risk

| Phase | Effort | Risk | Notes |
| --- | --- | --- | --- |
| Phase 0 | 1-2 days | Low | Separate, backportable PR |
| Phase 1 | 3-5 days | Low | Snapshots required |
| Phase 2 | 1-2 weeks | Medium | Characterization test per method |
| Phase 3 | 2-4 weeks | High | One class per PR; item 3 needs plugin coordination |
| Phase 4 | product decision | High | Not a refactor |

---

## Open questions for upstream

1. **Factory router.** Accept a generic `build_factory_router`, or prefer explicit handlers for OpenAPI readability? If generic, is preserving `route.name` enough, or do you want explicit `operation_id`s?
2. **Key builder.** `cat/db/keys.py`, or a single `format_key` in `cat/db/database.py`? Keep the per-module `format_key` names as public wrappers?
3. **Vector interface.** Is splitting `BaseVectorDatabaseHandler` into read/write/admin protocols acceptable given the plugin repositories? If not, skip Phase 3 item 3.
4. **Core plugins.** Which of `analytics`, `webhooks`, `conversation_history`, `interactions`, `why` can move out? Which must stay?
5. **Bug fixes.** A separate PR before the refactor (recommended), or bundled?
6. **Dead code.** Is removing the WIP models in `cat/services/memory/models.py` acceptable, or are they a planned feature?
7. **Naming.** Renaming `RabbitHole._split_text` to `_split_documents`, any objection?
8. **Delivery.** GitHub issue, design doc in `docs/`, or a draft PR with only Phase 0?

---

## Suggested PR breakdown

1. **Correctness** (0.1 to 0.6 plus tests). Small and backportable.
2. **Dead code** (0.7 to 0.8).
3. **Factory routes** (1.1 plus the OpenAPI snapshot).
4. **Key builder and helper merges** (1.2 to 1.3).
5. **Complex methods** (Phase 2, one commit per method).
6. **God-class splits** (one class per PR, starting with `Plugin`).

---

## Evidence appendix

### Similarity pairs (codebase-memory `SIMILAR_TO`)

| Pair | Score |
| --- | --- |
| `get_agentic_workflow_settings` and every other `get_*_settings` | 1.000 |
| `upsert_agentic_workflow_setting` and `upsert_authenticator_setting` / `upsert_context_retriever_setting` / `upsert_llm_setting` | 1.000 |
| `RabbitHole._ingestion_url_downloaded` and `_ingestion_url_downloading` | 1.000 |
| `MarchHare._on_handler_done` and `_on_listener_done` | 1.000 |
| `webhooks.after_file_manager_transfer_on_agent` and `after_vector_memory_transfer_on_agent` | 1.000 |
| `settings.delete_setting_by_id` and `delete_settings_by_category` | 1.000 |
| `analytics.embeddings.get_analytics` and `analytics.llm.get_analytics` | 0.969 |
| `Plugin._root_lock_constraints` and `scripts.install_plugin_requirements.root_lock_constraints` | 0.953 |

### Complexity table

See the Phase 2 table for the per-method LOC and cognitive complexity.

### Files touched by the proposal

- `cat/routes/chunker.py`, `cat/routes/context_retriever.py`, `cat/routes/embedder.py`, `cat/routes/llm.py`, `cat/routes/auth_handler.py`, `cat/routes/agentic_workflow.py`, `cat/routes/vector_database.py`, `cat/routes/file_manager.py`
- `cat/core_plugins/base_plugin/parsers/json_parser.py`, `cat/core_plugins/base_plugin/parsers/table_parser.py`, `cat/core_plugins/base_plugin/hooks/rabbithole.py`, `cat/core_plugins/base_plugin/plugin_events.py`
- `cat/rabbit_hole/core.py`, `cat/rabbit_hole/split.py`
- `cat/services/factory/vector_db.py`, `cat/services/factory/file_manager.py`, `cat/services/memory/models.py`
- `cat/db/cruds/settings.py`, `cat/db/cruds/plugins.py`, `cat/db/cruds/users.py`, `cat/db/cruds/conversations.py`, `cat/db/cruds/ingestions.py`, `cat/db/crud.py`
- `cat/core_plugins/webhooks/crud.py`, `cat/core_plugins/webhooks/webhooks.py`, `cat/core_plugins/analytics/cruds/embeddings.py`, `cat/core_plugins/analytics/cruds/llm.py`, `cat/core_plugins/march_hare/march_hare.py`
- `cat/auth/connection.py`, `cat/looking_glass/mad_hatter/decorators/tool.py`, `cat/looking_glass/mad_hatter/decorators/mcp_client.py`, `cat/looking_glass/mad_hatter/plugin.py`, `cat/looking_glass/mad_hatter/mad_hatter.py`, `cat/looking_glass/bill_the_lizard.py`, `cat/looking_glass/cheshire_cat.py`
- `cat/core_plugins/memory/settings.py`, `cat/core_plugins/mgmt_message/settings.py`, `cat/core_plugins/white_rabbit/settings.py`, `cat/core_plugins/base_plugin/file_managers/custom.py`
- `cat/utils.py`, `cat/startup.py`, `scripts/install_plugin_requirements.py`

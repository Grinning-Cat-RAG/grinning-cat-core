# Code compatibility
The `episodic_memories` is now used to store documents uploaded on-the-fly within a chat, so continuing working for the `StrayCat`'s working memory.
The `declarative_memories` and `procedural_memories` are still available on a `CheshireCat` level.

# Compatibility with plugins
This new version is no more completely compatible with the original version, since the architecture has been deeply changed.
However, **most of the plugins developed for the original version should work with this version**.
Few plugins may require minor changes to work with this version.
In this case, please feel free to contact me for support.

## Dependencies in Plugins:
A new feature has been added to the plugins of the Grinning Cat: the possibility to list the dependencies on other plugins.
This feature allows specifying that a plugin requires other plugins to be installed to work properly.
This feature is optional, but it is recommended to use it to avoid issues with missing dependencies.
To specify the dependencies of a plugin, you can use the `dependencies` attribute in the `plugin.json` file, listing the
names of the plugins that the current plugin requires.

## List of available hooks
The Grinning Cat provides a set of hooks that can be used to customize the behavior of the AI agent. Hooks are events that can be
triggered at specific points in the conversation, allowing you to modify the behavior of the AI agent or to add custom functionality.
The list of available hooks is available in the [documentation](https://deepwiki.com/Grinning-Cat-RAG/grinning-cat-core).
The current version introduces also the following additional hooks:

### Bill The Lizard
- `before_lizard_bootstrap`: to add custom logic before the Lizard bootsraps the conversation
- `after_lizard_bootstrap`: to add custom logic after the Lizard bootsraps the conversation
- `after_cheshire_cat_creation`: to add custom logic after the Cheshire Cat is created
- `lizard_notify_plugin_installation`: to add custom logic when a plugin is installed
- `lizard_notify_plugin_uninstallation`: to add custom logic when a plugin is uninstalled
- `before_lizard_shutdown`: to add custom logic before the Lizard shuts down
- `after_all_cheshire_cats_embedded`: to add custom logic after all Cheshire Cats are embedded, executed after the
   embedder has been updated

### CheshireCat:
- `after_plugin_toggling_on_agent`: to add custom logic after a plugin is enabled on the Cheshire Cat
- `after_plugin_settings_update`: to add custom logic after a plugin settings are updated
- `after_file_manager_transfer_on_agent`: to add custom logic after a file manager is updated on the Cheshire Cat and
  all the files have been transferred to the new file manager
- `after_vector_memory_transfer_on_agent`: to add custom logic after a vector memory is updated on the Cheshire Cat and
  all the documents have been transferred to the new vector memory

### Factories:
- `factory_allowed_file_managers`: to extend the list of allowed file managers
- `factory_allowed_chunkers`: to extend the list of allowed chunkers
- `factory_allowed_vector_databases`: to extend the list of allowed vector databases (so allowing to use your own vector database)
- `factory_allowed_agentic_workflows`: to extend the list of allowed agentic workflows (so allowing to use your own agentic workflow)

### Callbacks:
- `llm_callbacks`: add custom callbacks to the LangChain LLM/ChatModel

### RabbitHole:
- `before_rabbithole_splits_documents` replaces the removed `before_rabbithole_splits_text`
- `rabbithole_ingestion_phases`: to add phases to the ingestion of the sources (`cat.rabbit_hole.phases.IngestionPhase`
  subclasses, run after the phases they depend on and again when their settings change)
- `rabbithole_diagnoses_ingestion`: optional async hook fired by the core phases during a doctor run, so non-phase
  producers can add findings for artifacts they create; it receives the findings collected so far as its carrier and
  returns the extended list (no-op by default)

### Ingestion phases:
- `IngestionPhase.diagnose(source, cat) -> PhaseDiagnosis`: optional read-only method a phase implements to diagnose the
  artifacts it produces. The default returns `PhaseDiagnosis(phase_id=self.id, status="not_covered")`, so a phase that
  does not implement it is never reported as healthy.
- `IngestionPhase.reuse_key(source, cat)` / `IngestionPhase.copy(donor, source, cat)`: optional content-based dedup.
  The reuse key folds the content hash, content type, phase settings and upstream reuse keys (never the source name),
  so two sources with identical bytes and settings share it. The engine copies the donor's artifacts instead of
  processing; an in-flight claim (`ingestion:reuse_lock:<phase>:<key>`) lets one worker process while a concurrent
  worker stops as `busy` and the automatic resume retries it later (copying the donor once it exists). The donor is
  registered before the claim is released; a failed phase releases the claim without a donor, and a stale donor is
  deleted so the phase processes.

### Doctor diagnostics:
- The read-only doctor aggregates findings from the phases and the `rabbithole_diagnoses_ingestion` hook. Core owns the
  `parsing.*`, `content.*`, `embedding.*`, `state.*` and `diagnostic.*` families; plugin phases own `graph.*`,
  `catalog.*` and `multimodal.*`. The extended catalog (v1.1) and the `CAT_DOCTOR_*` thresholds are documented in the
  core README and in each plugin README.
- Metadata-gated checks: `parsing.language_mixed` is reported only when parser metadata carries more than one
  `language` (no parser metadata → no finding); `parsing.magic_mismatch` checks only known extensions (an unknown
  extension → no finding).
- `content.sensitive_pattern` findings report only the code and the match count, never the matched value.

### Memory:
- `before_cat_recalls_memories` replaces the removed `before_cat_recalls_declarative_memories`

## List of suppressed hooks

### Agent:
- `before_agent_starts`, please use `before_cat_reads_message` instead
- `cat_recall_query`

### RabbitHole:
- `before_rabbithole_splits_text`
- `rabbithole_instantiates_splitter`
- `before_rabbithole_insert_memory`, please use `before_rabbithole_stores_documents` instead

### Memory:
- `before_cat_recalls_episodic_memories`
- `before_cat_recalls_declarative_memories`
- `before_cat_recalls_procedural_memories`

## Code changes
Since the Vector Database could be specific for each instance of the Grinning Cat, the syntax `cat.memory.vectors.vector_db`
is no more available. Use `cat.vector_memory_handler` instead. In case of missing methods in the Vector Database, you can
create your own Vector Handler extending `BaseVectorDatabaseHandler`, or you can extend the existing
Qdrant-based Vector Handler, `QdrantHandler`.

### Conversational forms removed
`CatForm` and the `@form` decorator are no longer available: a plugin importing them fails to load. Collect structured
data with a `@tool` whose arguments are typed and described (see the README example): the LLM fills them, and asks the
user for the missing ones in the conversation. The arguments are validated against the tool's signature before it runs:
an invalid or missing one goes back to the LLM as an error message, and the tool does not run.

### Tool arguments validated
The arguments of a `@tool` are now validated against its annotations before the tool runs, and converted to the
declared types: a tool receives an `int` as `int` even when the LLM sends `"2"`, a number as a string for a `str`
argument, and a pydantic model as a model instance (no longer as a dict). An invalid or missing argument is sent back
to the LLM as an error message, and the tool does not run; so is a `ToolException` raised by the tool (before, it
stopped the tools of the turn). Arguments without annotation accept any value, but a required one must be present. The plugin details returned by `GET /plugins/` no longer include
`local_info.forms`.

### MCP clients
- The `name` and `description` declared by a `CatMcpClient` subclass are used (before, the class name and its
  docstring always): its tools reach the LLM as `<name>_<tool>`, so their names change for a client declaring a `name`.
  They are embedded again at the startup.
- The result of an MCP tool reaches the LLM as its text (or its structured content as JSON), its errors as error
  messages.
- A procedure that cannot list its triggers while the procedures are embedded (e.g. an MCP server down) no longer stops
  the embedding of the others: its previous triggers are kept, and the embedding is tried again on the White Rabbit
  (job `retry_embed_procedures:<agent id>`).
- An MCP server is given up after 30 seconds (to connect, or to a request), unless the client declares `timeout` and
  `init_timeout` in its `init_args`.
- One client per plugin talks to the MCP server, for every agent and every turn (before, a new client per turn: a stdio
  server was started at every tool call). `init_args` is read when the plugin is loaded, not at every turn: what
  changes per installation (e.g. a token) comes from the environment. A stdio server that dies is started again at the
  next call. The client is closed when the plugin is deactivated or upgraded (its stdio server stops).
- The periodic re-embedding of the procedures (White Rabbit, `embed_procedures_every_n_days`) runs at every startup too
  (before, each restart pushed it a whole interval further).

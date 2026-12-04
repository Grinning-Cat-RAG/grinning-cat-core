import asyncio
import contextlib
import mimetypes
import os
import tempfile
import uuid
from io import BytesIO
from typing import List, Set

from cat.services.factory.embedder import embedding_size
from cat.auth.permissions import AuthUserInfo
from cat.db.cruds import (
    conversations as crud_conversations,
    ingestions as crud_ingestions,
    users as crud_users,
)
from cat.log import log
from cat.looking_glass.mad_hatter.mad_hatter import MadHatter
from cat.looking_glass.mad_hatter.procedures import CatProcedureType
from cat.looking_glass.models import StoredSourceWithMetadata
from cat.looking_glass.stray_cat import StrayCat
from cat.mixins import BotMixin, NonCopyableMixin
from cat.rabbit_hole import engine, recovery, run_in_ingestion_executor
from cat.rabbit_hole.phases import PHASE_EMBEDDING
from cat.services.factory.file_manager import BaseFileManager
from cat.services.factory.vector_db import BaseVectorDatabaseHandler
from cat.services.memory.models import PointStruct, VectorMemoryType
from cat.utils import guess_file_type, is_url


class CheshireCat(BotMixin, NonCopyableMixin):
    """
    The Cheshire Cat.

    This is the main class that manages the whole AI application.
    It contains references to all the main modules and is responsible for the bootstrapping of the application.

    In most cases you will not need to interact with this class directly, but rather with class `StrayCat` which will be
    available in your plugin's hooks, tools and endpoints.
    """
    def __init__(self, agent_id: str):
        """
        Cat initialization. At init time, the Cat executes the bootstrap.

        Args:
            agent_id: The agent identifier

        Notes
        -----
        Bootstrapping is the process of loading the plugins, the LLM, the memories.
        """
        self._id = agent_id

        # instantiate plugin manager (loads all plugins' hooks and tools)
        self.plugin_manager = MadHatter(self.agent_key)

    @classmethod
    async def create(cls, agent_id: str) -> "CheshireCat":
        """Factory method to create a CheshireCat instance."""
        cat = cls(agent_id)

        await cat.plugin_manager.discover_plugins()

        # allows plugins to do something before cat components are loaded
        await cat.plugin_manager.execute_hook("before_cat_bootstrap", caller=cat)

        await cat.service_provider.bootstrap_services(cat.agent_key, cat.plugin_manager)

        cat.agentic_workflow = await cat.service_provider.get_agentic_workflow(cat.agent_key, cat.plugin_manager)
        cat.chunker = await cat.service_provider.get_chunker(cat.agent_key, cat.plugin_manager)
        cat.context_retriever = await cat.service_provider.get_context_retriever(cat.agent_key, cat.plugin_manager)
        cat.custom_auth_handler = await cat.service_provider.get_custom_auth_handler(cat.agent_key, cat.plugin_manager)
        cat.file_manager = await cat.service_provider.get_file_manager(cat.agent_key, cat.plugin_manager)
        cat.large_language_model = await cat.service_provider.get_large_language_model(cat.agent_key, cat.plugin_manager)
        cat.vector_memory_handler = await cat.service_provider.get_vector_memory_handler(
            cat.agent_key, cat.plugin_manager,
        )

        # allows plugins to do something after the cat bootstrap is complete
        await cat.plugin_manager.execute_hook("after_cat_bootstrap", caller=cat)

        return cat

    def __eq__(self, other: "CheshireCat") -> bool:
        """Check if two cats are equal."""
        if not isinstance(other, CheshireCat):
            return False
        return self._id == other.agent_key

    def __hash__(self) -> int:
        return hash(self._id)

    def __repr__(self) -> str:
        return f"CheshireCat(agent_id={self._id})"

    async def destroy_memory(self):
        """Destroy all data from the cat's memory."""
        log.info(f"Agent id: {self._id}. Destroying all data from the cat's memory")

        # destroy all memories
        for collection_name in await self.vector_memory_handler.get_collection_names():
            await self.vector_memory_handler.delete_tenant_points(collection_name)

    async def destroy(self):
        """Destroy all data from the cat.

        Delegates the whole teardown to ``complete_agent_teardown``: write the
        deletion marker FIRST (so an interrupted teardown is resumed), then
        quiesce, purge memory and files, wipe the ``agents:<id>:*`` namespace,
        fire ``after_cheshire_cat_destroy`` and clear the marker LAST. The
        inline steps this method used to repeat (``destroy_memory``, the file
        folder, the ``crud_*.destroy_all`` calls, the destroy hook) are all
        owned by the protocol: every one of those key families lives under
        ``agents:<agent_id>:*`` (conversations.py:29, users.py:28, plugins.py:10,
        settings.py:9) and is deleted by ``wipe_agent_namespace_excluding_marker``;
        the hook fires after the wipe, in ``complete_agent_teardown``.

        Lazy imports: ``agent_deletion`` is imported by the core at startup and
        a top-level import here would widen the startup import graph.
        """
        from cat.looking_glass.agent_deletion import complete_agent_teardown, set_delete_marker

        log.info(f"Agent id: {self._id}. Destroying all data from the cat")

        await set_delete_marker(self._id)
        try:
            await complete_agent_teardown(self._id, ccat=self)
        finally:
            await self.shutdown()

    async def destroy_conversation(self, chat_id: str, user_id: str):
        """
        Destroy a conversation of the agent: its files, its episodic memories, its history and its owner (the chat id can
        be used again).

        Args:
            chat_id: The id of the conversation.
            user_id: The id of the user deleting it (its owner, or a system user).
        """
        # delete the files related to the conversation from the storage
        self.file_manager.remove_folder(os.path.join(self.agent_key, chat_id))

        # delete the elements of the conversation from the vector memory
        await self.vector_memory_handler.delete_tenant_points(str(VectorMemoryType.EPISODIC), {"chat_id": chat_id})

        # the history of the owner (the conversation may be deleted by a system user) and of the user
        owner = await crud_conversations.get_owner(self.agent_key, chat_id)
        for history_user_id in {owner, user_id} - {None}:
            await crud_conversations.delete_conversation(self.agent_key, history_user_id, chat_id)

        # the ingestion states of the sources uploaded in the conversation
        await crud_ingestions.destroy_chat(self.agent_key, chat_id)

        # the chat id can be used again
        await crud_conversations.release_conversation(self.agent_key, chat_id)

    async def get_stored_sources_with_metadata(self) -> dict[VectorMemoryType, list[StoredSourceWithMetadata]]:
        """Get all stored files with their metadata."""
        results = {
            VectorMemoryType.DECLARATIVE: set(),
            VectorMemoryType.EPISODIC: set(),
        }
        for collection_name in results:
            points, _ = await self.vector_memory_handler.get_all_tenant_points(str(collection_name), with_vectors=False)
            for point in points:
                metadata = point.payload.get("metadata", {})  # type: ignore[union-attr]
                filename = metadata.get("source")
                if not filename:
                    continue

                if is_url(filename):
                    results[collection_name].add(
                        StoredSourceWithMetadata(name=filename, content=None, metadata=metadata, path=filename)
                    )
                    continue

                file_path = self.agent_key
                if chat_id := metadata.get("chat_id"):
                    file_path = os.path.join(file_path, chat_id)

                file_content = self.file_manager.read_file(filename, file_path)
                if not file_content:
                    continue

                results[collection_name].add(
                    StoredSourceWithMetadata(
                        name=filename, content=BytesIO(file_content), metadata=metadata, path=file_path,
                    )
                )

        return {k: list(v) for k, v in results.items()}

    async def embed_procedures(self, pt: CatProcedureType | None = None, retry_attempt: int = 0):
        """
        Embed the triggers of the procedures (tools, MCP clients) of the active plugins, in place of the previous ones.
        A procedure that cannot list its triggers (e.g. its MCP server is down, or not ready yet at startup) keeps the
        points embedded before, the others are embedded anyway, and the embedding is tried again later on the White
        Rabbit (``retry_attempt``: how many times it was tried again already).
        """
        # Collect all texts up-front so we can embed them in one batch call
        # instead of N individual embed_query calls.
        documents = []
        failed = []
        for p in self.plugin_manager.procedures:
            if pt is not None and p.type != pt:
                continue
            try:
                documents += [t.document for t in await p.to_document_recall()]
            except Exception as e:
                log.error(f"Agent id: {self._id}. Procedure `{p.name}` could not list its triggers, kept as they were: {e}")
                failed.append(p.name)

        collection_name = str(VectorMemoryType.PROCEDURAL)
        points = []
        if documents:
            # Single batched embed call — much cheaper than N × embed_query, and offloaded
            # to the ingestion lane so the event loop is not blocked by the (synchronous) embedder.
            embedder = await self.embedder()
            vectors = await run_in_ingestion_executor(
                embedder.embed_documents, [document.page_content for document in documents]
            )

            # Guard: the embedder must produce vectors whose dimension matches the one used to
            # (re)create the vector collections (embedder.size from embed_query). A silent factory
            # fallback to a different embedder (e.g. DumbEmbedder) emits a different dimension and
            # Qdrant rejects it with an opaque "Vector dimension error" — failing loudly here makes
            # the real cause obvious instead of surfacing as an unhelpful Qdrant upsert error.
            expected_dim = await embedding_size(embedder)
            wrong_dims = {len(v) for v in vectors if len(v) != expected_dim}
            if wrong_dims:
                raise ValueError(
                    f"Embedder `{embedder.name}` produced vectors of dimension {sorted(wrong_dims)} "
                    f"but collection `{VectorMemoryType.PROCEDURAL!s}` expects {expected_dim}. "
                    f"This usually means the configured embedder failed to instantiate and the factory "
                    f"silently fell back to a different one. Check the ServiceFactory logs for the real error."
                )

            points = [
                PointStruct(
                    id=uuid.uuid4().hex,
                    payload=d.model_dump(),
                    vector=vector,
                )
                for d, vector in zip(documents, vectors)
            ]

        log.info(f"Agent id: {self._id}. Embedding procedures in vector memory")

        # first, clear the existing procedural embeddings: all of them (also of the procedures gone, e.g. of a plugin
        # removed or no longer loading), but the ones of the procedures that could not list their triggers
        if failed:
            existing, _ = await self.vector_memory_handler.get_all_tenant_points(collection_name, with_vectors=False)
            stale = [r.id for r in existing if (r.payload or {}).get("metadata", {}).get("source") not in failed]
            if stale:
                await self.vector_memory_handler.delete_tenant_points_by_ids(collection_name, stale)
        else:
            await self.vector_memory_handler.delete_tenant_points(collection_name)

        if points:
            await self.vector_memory_handler.add_points_to_tenant(collection_name=collection_name, points=points)
        log.info(f"Agent id: {self._id}. Embedded {len(points)} triggers in {collection_name} vector memory")

        if failed:
            from cat.core_plugins.white_rabbit.main import schedule_embed_procedures_retry

            schedule_embed_procedures_retry(self._id, failed, retry_attempt)

    async def embed_stored_sources(
        self, collection_name: VectorMemoryType, stored_sources: List[StoredSourceWithMetadata]
    ):
        """
        Embeds stored sources into a vector memory collection.

        This method retrieves and processes a list of stored sources with their associated metadata and incorporates
        them into a vector memory collection. During this process, the pre-existing embeddings of these sources are
        cleared (not the other sources of the agent), and files are systematically ingested. The method handles potential irregularities such as missing
        content or stray references and logs appropriate messages.

        Args:
            collection_name (VectorMemoryType): The name of the collection where the stored sources
                will be embedded in vector memory.
            stored_sources (List[StoredSourceWithMetadata]): A list of sources, each containing content
                and metadata, to be embedded into vector memory.

        Raises:
            This method does not explicitly raise any exceptions but relies on the calling context to
            handle exceptions raised by dependent operations such as file ingestion.
        """
        log.info(f"Agent id: {self._id}. Embedding stored files to the vector memory")

        # first, clear the embeddings of these sources only (the other sources of the agent may be re-embedded already)
        for source in stored_sources:
            chat_id = source.metadata.get("chat_id")
            await self.vector_memory_handler.delete_tenant_points(
                str(collection_name), {"source": source.name} | ({"chat_id": chat_id} if chat_id else {}),
            )

        rabbit_hole = self.rabbit_hole
        counter = 0
        for source in stored_sources:
            content_type = None
            if source.content:
                content_type, _ = guess_file_type(source.content)

            cat = self
            if chat_id := source.metadata.get("chat_id"):
                if not (stray_cat := await self._find_stray_cat(str(chat_id))):
                    log.warning(f"Stray cat with id {chat_id} not found. Skipping file {source.path}/{source.name}")
                    continue

                cat = stray_cat

            await rabbit_hole.ingest_file(
                cat=cat,
                file=source.content or source.name,
                filename=source.name,
                metadata=source.metadata or {},
                store_file=False,
                content_type=content_type,
            )
            counter += 1

        log.info(f"Agent id: {self._id}. Embedded {counter} files to the vector memory")

    async def save_file(self, file_bytes: bytes, content_type: str, source: str, chat_id: str | None = None):
        """
        Save file to the remote storage handled by the CheshireCat's file manager.

        Args:
            file_bytes (bytes): The file bytes to be saved.
            content_type (str): The content type of the file.
            source (str): The source of the file, i.e., the name used to store the file in the file manager.
            chat_id (str | None): The chat id of the stray cat, if any.
        """
        # save a file in a temporary folder
        extension = mimetypes.guess_extension(content_type)
        with tempfile.NamedTemporaryFile(delete=False, suffix=extension) as temp_file:
            temp_file.write(file_bytes)
            file_path = temp_file.name

        # upload a file to CheshireCat's file manager
        try:
            remote_root_dir = self.agent_key
            if chat_id:
                remote_root_dir = os.path.join(remote_root_dir, chat_id)

            self.file_manager.upload_file(file_path, remote_root_dir, source)
        except Exception as e:
            log.error(f"Error while uploading file {file_path}: {e}")
        finally:
            if os.path.exists(file_path):
                os.remove(file_path)

    async def toggle_plugin(self, plugin_id: str):
        # the plugin being deactivated, if it is active: its hooks are not executed anymore after the toggle
        deactivated = self.plugin_manager.plugins.get(plugin_id) if plugin_id in self.plugin_manager.active_plugins else None

        await self.plugin_manager.toggle_plugin(plugin_id)

        # embed the procedures again: the ones of a deactivated plugin go, the ones of a server down are kept
        await self.embed_procedures()

        await self.plugin_manager.execute_hook("after_plugin_toggling_on_agent", plugin_id, caller=self)

        # the deactivated plugin is told too, as its hook promises ("immediately after toggling a plugin"): e.g. to
        # remove its scheduled jobs or its memories
        if deactivated is not None and plugin_id not in self.plugin_manager.active_plugins:
            await self.plugin_manager.execute_hook_of_deactivated_plugin(
                deactivated, "after_plugin_toggling_on_agent", plugin_id, caller=self,
            )

    async def _find_stray_cat(self, chat_id: str) -> StrayCat | None:
        """Finds a stray cat by chat id.

        Args:
            chat_id (str): The chat id of the stray cat.

        Returns:
            StrayCat | None: The stray cat if found, None otherwise.
        """
        # look for an existing conversation with the id = chat_id
        user_id = await crud_conversations.get_user_id_from_conversation_keys(self.agent_key, chat_id)
        if not user_id:
            return None

        user = await crud_users.get_user(self.agent_key, user_id)
        if not user:
            return None

        user_info = AuthUserInfo(
            id=user["id"],
            name=user["username"],
            permissions=user.get("permissions"),
            extra={k: v for k, v in user.items() if k not in AuthUserInfo.known_keys()},
        )
        return await StrayCat.from_cat(cat=self, user_data=user_info, stray_id=chat_id)

    def has_custom_endpoint(
        self, path: str, methods: Set[str] | List[str] | None = None, method: str | None = None,
    ):
        """
        Check if an endpoint with the given path and methods exists in the active plugins.

        Args:
            path (str): The path of the request (e.g. ``/custom/items/42`` for the endpoint ``/custom/items/{id}``).
            methods (set[str] | List[str] | None): The HTTP methods of the endpoint to check. If None, checks all methods.
            method (str | None): The HTTP method of the request. If None, checks all methods.

        Returns:
            bool: True if the endpoint exists, False otherwise.
        """
        return any(
            ep.matches(path, methods, method)
            for plugin in self.plugin_manager.plugins.values()
            for ep in plugin.endpoints
        )

    def plugin_exists(self, plugin_id: str):
        return plugin_id in self.plugin_manager.plugins

    async def clone_from(self, ccat: "CheshireCat"):
        embedder = await self.embedder()
        await self.vector_memory_handler.initialize(embedder.name, await embedding_size(embedder))

        log.info(f"Cloning vector memory from agent {ccat.agent_key} to agent {self.agent_key}")
        collection_name = str(VectorMemoryType.DECLARATIVE)

        points, _ = await ccat.vector_memory_handler.get_all_tenant_points(collection_name, with_vectors=True)
        if points:
            await self.vector_memory_handler.add_points_to_tenant(
                collection_name=collection_name,
                points=[
                    PointStruct(**{**p.model_dump(exclude={"shard_key", "order_value"}), "id": uuid.uuid4().hex})
                    for p in points
                ],
            )
        await self.embed_procedures()

        # clone the files from the ccat to the provided agent
        log.info(f"Cloning files from agent {ccat.agent_key} to agent {self.agent_key}")
        ccat.file_manager.clone_folder(ccat.agent_key, self.agent_key)

    async def transfer_files_from(self, previous_file_manager: BaseFileManager):
        try:
            self.file_manager.transfer(previous_file_manager, self.agent_key)
            success = True
        except Exception as e:
            log.error(f"Error while transferring files from previous file manager: {e}")
            success = False

        await self.plugin_manager.execute_hook("after_file_manager_transfer_on_agent", success, caller=self)

    async def transfer_vector_points_from(self, previous_vector_memory_handler: BaseVectorDatabaseHandler):
        """Copies the points of the previous vector database into the current one (``_copy_vector_points_from``: what
        the current database kept of the agent, e.g. from a previous use, goes first), then runs
        ``after_vector_memory_transfer_on_agent`` (the plugins rebuild what they derive from the points).

        Meanwhile the agent is in maintenance: the automatic resume would run the phases of the new database, or the
        embeddings of the sources in flight, on a database copied halfway. A heartbeat renews the marker (it lives a
        lock timeout, so a dead transfer releases it soon) and the record of the transfer
        (``crud_ingestions.start_vector_transfer``). Then, before the hook:

        - the copy succeeded: every source in flight or updated since the start (e.g. an upload that started before the
          switch, and wrote into the old database) has its embedding run again, once its worker ends;
        - the copy failed: every source is left to be embedded again by the automatic resume (from its stored chunks,
          with the phases depending on the embedding), and the procedures are embedded again. The episodic memories
          not copied are lost.

        The marker is cleared after the hook, whatever the outcome of the copy. If the task is cancelled (the pod
        stops), the heartbeat stops: the marker expires, and the automatic resume takes the dead transfer over as a
        failed one (``take_over_dead_vector_transfer``, which runs the hook). The marker has no owner: whoever clears it first (e.g. the end of a change of the embedder, or a
        maintenance script) clears it for everybody; the heartbeat sets it again while the copy runs.
        """
        since = await crud_ingestions.start_vector_transfer(self.agent_key)
        await crud_ingestions.set_maintenance(self.agent_key, ttl=engine.lock_timeout_seconds())
        cancelled = False
        try:
            async with self._vector_transfer_heartbeat(since, maintenance=True):
                success = await self._copy_vector_points_from(previous_vector_memory_handler)
                complete = True
                if success:
                    await self._embed_again_sources_touched_since(since)
                else:
                    complete = await self._embed_again_everything()
                await self.plugin_manager.execute_hook("after_vector_memory_transfer_on_agent", success, caller=self)
            if complete:  # else the record stays: the automatic resume takes it over once its heartbeat is stale
                await crud_ingestions.end_vector_transfer(self.agent_key)
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            if not cancelled:
                await crud_ingestions.clear_maintenance(self.agent_key)

    @contextlib.asynccontextmanager
    async def _vector_transfer_heartbeat(self, since: float, maintenance: bool):
        """Keep the record of the vector transfer alive (and the agent in maintenance, if asked) while the body runs."""
        stop = asyncio.Event()

        async def beat():
            while True:
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stop.wait(), timeout=engine.heartbeat_seconds())
                if stop.is_set():
                    return
                try:
                    await crud_ingestions.beat_vector_transfer(self.agent_key, since)
                    if maintenance:
                        await crud_ingestions.set_maintenance(self.agent_key, ttl=engine.lock_timeout_seconds())
                except Exception as e:  # noqa: BLE001 - a missed beat is retried at the next one
                    log.warning(f"Agent id: {self.agent_key}. Heartbeat of the vector transfer failed: {e}")

        heartbeat = asyncio.create_task(beat())
        try:
            yield
        finally:
            stop.set()
            await heartbeat

    async def _copy_vector_points_from(self, previous_vector_memory_handler: BaseVectorDatabaseHandler) -> bool:
        """The new database becomes a copy of the previous one, for the agent. First, what it kept of the agent from a
        previous use (sources deleted since, old points of sources embedded again) goes, from every collection: whatever
        the outcome then, it holds the copy, or what the failure path rebuilds from the sources, never stale points.
        Then the collections of the previous database are copied (one missing in the new database is created when the
        agent has points there; the previous database may list collections of other agents too). The procedures are
        not copied: they come from the plugins, and are embedded again."""
        try:
            embedder = await self.embedder()
            embedder_size = await embedding_size(embedder)
            handler = self.vector_memory_handler
            await handler.initialize(embedder.name, embedder_size)
            existing = set(await handler.get_collection_names())
            for collection_name in existing:
                await handler.delete_tenant_points(collection_name)
            for collection_name in await previous_vector_memory_handler.get_collection_names():
                if collection_name == str(VectorMemoryType.PROCEDURAL):
                    continue
                points, _ = await previous_vector_memory_handler.get_all_tenant_points(collection_name, with_vectors=True)
                if not points:
                    continue
                if collection_name not in existing:
                    await handler.create_collection(embedder.name, embedder_size, collection_name)
                    existing.add(collection_name)
                await handler.add_points_to_tenant(
                    collection_name=collection_name,
                    points=[PointStruct(**p.model_dump(exclude={"shard_key", "order_value"})) for p in points],
                )
            await self.embed_procedures()
            return True
        except Exception as e:
            log.error(f"Error while transferring vector points from previous vector memory handler: {e}")
            return False

    async def _embed_again_sources_touched_since(self, since: float) -> None:
        """The sources whose points may have missed the copy: in flight (a live worker may write into the old database;
        its last heartbeat may come before the start) or updated since the start. Their embedding runs again, once their
        worker ends; a source that cannot be run now is left to the automatic resume."""
        for row in await crud_ingestions.list_statuses(self.agent_key):
            if row.get("status") not in recovery.IN_FLIGHT and (row.get("updated_at") or 0) < since:
                continue
            try:
                await self.rabbit_hole.rerun_source(self, row["source"], row["chat_id"], invalidate=[PHASE_EMBEDDING])
            except Exception as e:  # noqa: BLE001 - the resume embeds it again
                log.error(f"Agent id: {self.agent_key}. Embedding {row['source']} again failed: {e}")
                await self.rabbit_hole.invalidate_source(self, row["source"], row["chat_id"])

    async def take_over_dead_vector_transfer(self, since: float) -> None:
        """The automatic resume, on a vector transfer whose heartbeat stopped (its pod died): it is handled as a failed
        copy (``after_vector_memory_transfer_on_agent`` runs with ``success=False``), under a heartbeat of its own (the
        transfer is claimed: the resume of another pod leaves it alone), and its record ends once done."""
        await crud_ingestions.beat_vector_transfer(self.agent_key, since)
        async with self._vector_transfer_heartbeat(since, maintenance=False):
            complete = await self._embed_again_everything()
            await self.plugin_manager.execute_hook("after_vector_memory_transfer_on_agent", False, caller=self)
        if complete:
            await crud_ingestions.end_vector_transfer(self.agent_key)

    async def _embed_again_everything(self) -> bool:
        """After a failed (or dead) copy: every source is left to the automatic resume, which embeds it again from its
        stored chunks, and the procedures are embedded again now. False if the procedures could not be embedded (e.g.
        the new database is down): the automatic resume retries."""
        for row in await crud_ingestions.list_statuses(self.agent_key):
            await self.rabbit_hole.invalidate_source(self, row["source"], row["chat_id"])
        try:
            await self.embed_procedures()
            return True
        except Exception as e:  # noqa: BLE001 - the automatic resume retries
            log.error(f"Agent id: {self.agent_key}. Embedding the procedures again failed: {e}")
            return False

    @property
    def agent_key(self) -> str:
        """
        The unique identifier of the cat.

        Returns:
            agent_id (str): The unique identifier of the cat.
        """
        return self._id

    def is_plugin_manageable(self, plugin_id: str) -> bool:
        """Whether the agent can manage the plugin: system plugins are off-limits at an agent level."""
        return self.plugin_manager.plugin_exists(plugin_id) and not self.plugin_manager.is_system_plugin(plugin_id)

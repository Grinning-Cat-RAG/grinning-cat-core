"""The dispatcher of the phases of a source: one worker at a time per source, with its state in the registry.

Every operation on a source (ingestion, run of the stale phases, deletion) holds the lock of the source, renewed by a
heartbeat that also refreshes the ``updated_at`` of the row: a row whose ``updated_at`` is older than two heartbeats
has no live worker, and can be taken over. The diary of a phase is written only when the phase ends.
"""
import asyncio
import contextlib
import contextvars
import os
import socket
import time
import uuid
from typing import Dict, List

from redis.exceptions import LockError, LockNotOwnedError

from cat.db import crud
from cat.db.cruds import ingestions as crud_ingestions
from cat.db.cruds import settings as crud_settings
from cat.db.cruds.ingestions import PHASE_ID, IngestionStatus
from cat.db.database import get_async_db
from cat.env import get_env_int
from cat.log import log
from cat.services.memory.models import VectorMemoryType
from cat.rabbit_hole.phases import (
    PHASE_EMBEDDING,
    PHASE_PARSING_CHUNKING,
    EmbeddingPhase,
    IngestionPhase,
    IngestionSource,
    ParsingChunkingPhase,
    PhaseGraphError,
    PhaseResult,
    ReuseDonor,
    ReuseStale,
    compute_tags,
    execution_order,
)

#: Identity of this process: the owner written in the rows it works on.
BOOT_ID = uuid.uuid4().hex
OWNER = {"pod": os.environ.get("HOSTNAME") or socket.gethostname(), "boot": BOOT_ID}

STATE_COMPLETE = "complete"
STATE_ERROR = "error"
STATE_SKIPPED = "skipped"

#: Where each phase records, under its reuse key, the source whose artifacts another source can copy. Scoped by phase
#: id, so a deletion forgets the entries of one phase at a time. The entry carries the donor's agent/chat/source.
REUSE_DONOR_PREFIX = "ingestion:reuse_donor:"
REUSE_DONOR_TTL_SECONDS = 90 * 24 * 60 * 60

#: The in-flight claim on a reuse key: one worker processes the content, the others stop as busy and retry later.
REUSE_LOCK_PREFIX = "ingestion:reuse_lock:"


def donor_key(phase: IngestionPhase, reuse_key: str) -> str:
    return f"{REUSE_DONOR_PREFIX}{phase.id}:{reuse_key}"


def reuse_lock_key(phase: IngestionPhase, reuse_key: str) -> str:
    return f"{REUSE_LOCK_PREFIX}{phase.id}:{reuse_key}"


class IngestionCanceled(Exception):
    """The source is gone while it was processed (its agent, its chat or its row was deleted): what the run wrote is
    removed, nothing more is written."""


class LockLost(Exception):
    """The lock of the source expired (e.g. Redis restarted): another worker may own the source now, so this one stops
    at once, without writing or removing anything."""


class ReuseBusy(Exception):
    """Another worker holds the claim on the content reuse key: identical content is being processed, so this worker
    stops and retries later instead of processing it again."""


#: Set by the heartbeat of the lock held in the running task when the lock is lost.
_lock_lost: contextvars.ContextVar[asyncio.Event | None] = contextvars.ContextVar("ingestion_lock_lost", default=None)


def heartbeat_seconds() -> int:
    return max(1, get_env_int("CAT_INGESTION_HEARTBEAT_SECONDS") or 30)


def lock_timeout_seconds() -> int:
    return max(heartbeat_seconds() * 2, get_env_int("CAT_INGESTION_LOCK_TIMEOUT_SECONDS") or 300)


def not_ready_budget_seconds() -> int:
    value = get_env_int("CAT_INGESTION_NOT_READY_MAX_SECONDS")
    return 3600 if value is None else value


def lock_name(source: IngestionSource) -> str:
    return f"ingestion-source:{crud_ingestions.format_key(source.agent_id, source.chat_id, source.name)}"


@contextlib.asynccontextmanager
async def source_lock(source: IngestionSource, blocking: bool = True, wait: float | None = None):
    """Hold the lock of the source, with a heartbeat renewing it and refreshing the row while the body runs.

    It waits for the lock as long as needed, or ``wait`` seconds; ``blocking=False`` does not wait. ``LockError`` when
    another worker still holds it.
    """
    timeout = lock_timeout_seconds()
    blocking_timeout = wait if wait is not None else (None if blocking else 0.1)
    async with crud.distributed_lock(lock_name(source), timeout=timeout, blocking_timeout=blocking_timeout) as lock:
        stop = asyncio.Event()
        lost = asyncio.Event()
        token = _lock_lost.set(lost)

        async def beat():
            while not stop.is_set():
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stop.wait(), timeout=heartbeat_seconds())
                if stop.is_set():
                    return
                try:
                    await lock.extend(timeout, replace_ttl=True)
                except LockNotOwnedError as e:
                    log.warning(f"Heartbeat of {source.name}: the lock is lost ({e}), the worker stops")
                    lost.set()
                    return
                except Exception as e:  # noqa: BLE001 - a missed beat is retried at the next one
                    log.warning(f"Heartbeat of {source.name} failed: {e}")
                    continue
                try:
                    await crud_ingestions.touch_status(source.agent_id, source.chat_id, source.name)
                except Exception as e:  # noqa: BLE001 - a missed beat is retried at the next one
                    log.warning(f"Heartbeat of {source.name} failed: {e}")

        task = asyncio.create_task(beat())
        try:
            yield lock
        finally:
            stop.set()
            await task
            _lock_lost.reset(token)


@contextlib.asynccontextmanager
async def reuse_lock(phase: IngestionPhase, reuse_key: str, source: IngestionSource):
    """Hold the claim on a content reuse key, with a heartbeat renewing it while the body runs.

    Acquisition is non-blocking: ``ReuseBusy`` when another worker holds the claim. ``LockLost`` when the heartbeat
    finds the claim lost.
    """
    timeout = lock_timeout_seconds()
    lock_cm = crud.distributed_lock(reuse_lock_key(phase, reuse_key), timeout=timeout, blocking_timeout=0.1)
    try:
        lock = await lock_cm.__aenter__()
    except LockError as e:
        raise ReuseBusy(f"Another worker is processing identical content for {phase.id}") from e
    stop = asyncio.Event()
    lost = asyncio.Event()
    token = _lock_lost.set(lost)

    async def beat():
        while not stop.is_set():
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=heartbeat_seconds())
            if stop.is_set():
                return
            try:
                await lock.extend(timeout, replace_ttl=True)
            except LockNotOwnedError as e:
                log.warning(
                    f"Heartbeat of {phase.id} reuse claim for {source.name}: the lock is lost ({e}), the worker stops"
                )
                lost.set()
                return
            except Exception as e:  # noqa: BLE001 - a missed beat is retried at the next one
                log.warning(f"Heartbeat of {phase.id} reuse claim for {source.name} failed: {e}")
                continue

    task = asyncio.create_task(beat())
    try:
        yield lock
    finally:
        stop.set()
        await task
        _lock_lost.reset(token)
        await lock_cm.__aexit__(None, None, None)
    if lost.is_set():
        raise LockLost(f"The reuse claim of {phase.id} for {source.name} is lost")


async def agent_exists(agent_id: str) -> bool:
    return bool(await get_async_db().exists(crud_settings.format_key(agent_id)))


async def collect_phases(rabbit_hole, cat) -> List[IngestionPhase]:
    """The built-in phases and the ones of the plugins of the agent, in execution order.

    The plugins return ``IngestionPhase`` subclasses (the hooks deep-copy what they pass along: a class is passed as
    it is), instantiated here without arguments. A class that is not an ``IngestionPhase`` subclass, cannot be
    instantiated, has an invalid id or an id already taken is left out."""
    phases: List[IngestionPhase] = [ParsingChunkingPhase(rabbit_hole), EmbeddingPhase(rabbit_hole)]
    extra = await cat.plugin_manager.execute_hook("rabbithole_ingestion_phases", [], caller=cat) or []
    for phase_class in extra:
        if not (isinstance(phase_class, type) and issubclass(phase_class, IngestionPhase)):
            log.warning(f"Ingestion phase ignored, not an IngestionPhase subclass: {phase_class!r}")
            continue
        try:
            phase = phase_class()
        except Exception as e:  # noqa: BLE001 - a broken plugin phase must not stop the ingestion
            log.warning(f"Ingestion phase ignored, {phase_class.__name__} cannot be instantiated: {e}")
            continue
        if not isinstance(phase.id, str) or not PHASE_ID.match(phase.id):
            log.warning(f"Ingestion phase ignored, invalid id {phase.id!r}: lowercase letters, digits and underscores")
            continue
        if any(phase.id == known.id for known in phases):
            log.warning(f"Ingestion phase ignored, id already taken: {phase.id}")
            continue
        phases.append(phase)
    return execution_order(phases)


def _entry(state: str, tag: str | None, result: PhaseResult | None = None, reason: str | None = None) -> Dict:
    entry = {"state": state, "tag": tag, "reason": reason, "finished_at": round(time.time(), 3)}
    if result is not None:
        entry.update({"reason": result.reason or reason, "processed": result.processed, "expected": result.expected})
        if result.warnings:
            entry["warnings"] = result.warnings
    return entry


def phase_not_ready_budget(phase: IngestionPhase) -> float:
    """The budget of ``not_ready`` for a phase: its environment override, its own seconds, or the generic budget."""
    if phase.not_ready_budget_env:
        value = get_env_int(phase.not_ready_budget_env)
        if value is not None:
            return value
    if phase.not_ready_budget_seconds is not None:
        return phase.not_ready_budget_seconds
    return not_ready_budget_seconds()


async def _run_phase(phase: IngestionPhase, source: IngestionSource, cat) -> PhaseResult:
    """Run the phase until it is done, skipped or failed: ``not_ready`` is retried within the budget of the phase."""
    budget = phase_not_ready_budget(phase)
    started = time.monotonic()
    while True:
        try:
            result = await phase.process(source, cat)
        except Exception as e:  # noqa: BLE001 - a failing phase is an error state, never a crash of the worker
            log.error(f"Agent id: {source.agent_id}. Phase {phase.id} failed on {source.name}: {e}")
            return PhaseResult(status="error", reason=str(e) or type(e).__name__)
        if not isinstance(result, PhaseResult):
            return PhaseResult(status="error", reason=f"The phase {phase.id} returned no result")
        if result.status != "not_ready":
            return result
        retry_after = result.retry_after if result.retry_after is not None and result.retry_after >= 0 else 5
        if time.monotonic() - started + retry_after > budget:
            return PhaseResult(status="error", reason=f"Not ready after {budget}s: {result.reason or 'no reason'}")
        await asyncio.sleep(retry_after)


async def _read_donor(key: str, reuse_key: str | None = None) -> ReuseDonor | None:
    """The donor recorded for a reuse key, or None (a lookup failure never fails the phase)."""
    try:
        data, legacy = await crud.read_json_or_legacy_string(key)
    except Exception as e:  # noqa: BLE001 - the dedup is an optimization, never a reason to fail
        log.warning(f"Reuse-donor lookup failed ({key}): {e}")
        return None
    if legacy:
        if not isinstance(data, dict):
            try:
                await get_async_db().delete(key)
            except Exception as e:  # noqa: BLE001 - best-effort cleanup
                log.warning(f"Cannot remove the malformed reuse donor ({key}): {e}")
            return None
        await crud.migrate_legacy_string_to_json(key, data)
    if not isinstance(data, dict) or not data.get("agent") or not data.get("source"):
        return None
    created_at = data.get("created_at")
    try:
        created_at = float(created_at) if created_at is not None else None
    except (TypeError, ValueError):
        created_at = None
    return ReuseDonor(
        data["agent"], data.get("chat_id"), data["source"], created_at=created_at, reuse_key=reuse_key,
    )


async def _register_donor(key: str, source: IngestionSource) -> None:
    """Record the source as the donor of its artifacts under the reuse key (best-effort: a failure is only logged)."""
    value = {
        "agent": source.agent_id,
        "chat_id": source.chat_id,
        "source": source.name,
        "created_at": time.time(),
    }
    try:
        await crud.store_json(key, value, expire=REUSE_DONOR_TTL_SECONDS)
    except Exception as e:  # noqa: BLE001 - the phase already succeeded
        log.warning(f"Agent id: {source.agent_id}. Cannot record the reuse donor for {source.name}: {e}")


async def _delete_donor(key: str) -> None:
    try:
        await get_async_db().delete(key)
    except Exception as e:  # noqa: BLE001 - best-effort cleanup
        log.warning(f"Cannot remove the reuse donor ({key}): {e}")


def _same_source(donor: ReuseDonor, source: IngestionSource) -> bool:
    return donor.agent_id == source.agent_id and donor.chat_id == source.chat_id and donor.name == source.name


async def forget_phase_donors(phase: IngestionPhase, source: IngestionSource) -> None:
    """Remove the donor entries of a deleted source for a phase (best-effort: a stale entry self-heals on lookup)."""
    try:
        db = get_async_db()
        async for key in db.scan_iter(f"{REUSE_DONOR_PREFIX}{phase.id}:*"):
            donor, legacy = await crud.read_json_or_legacy_string(key)
            if legacy and isinstance(donor, dict):
                await crud.migrate_legacy_string_to_json(key, donor)
            if not isinstance(donor, dict):
                continue
            if (
                donor.get("agent") == source.agent_id
                and donor.get("chat_id") == source.chat_id
                and donor.get("source") == source.name
            ):
                await db.delete(key)
    except Exception as e:  # noqa: BLE001 - a leftover entry is dropped on its next lookup
        log.warning(f"Agent id: {source.agent_id}. Cannot clean the reuse donors of {source.name}: {e}")


async def forget_source_reuse_donors(
    phases: List[IngestionPhase], source: IngestionSource, cat, phase_ids: set[str] | None = None,
) -> List[str]:
    """Delete the donor entries for the source's current reuse keys (all phases, or ``phase_ids``).

    A batch reingestion calls this once before processing its sources: the first occurrence of each content key
    then processes fresh and the later identical sources copy its fresh artifacts. Best effort: a failing reuse key
    is only logged. Returns the ids of the phases whose donor entry was deleted."""
    by_id = {phase.id: phase for phase in phases}
    reuse_keys: Dict[str, str | None] = {}
    forgotten: List[str] = []
    for phase in phases:
        if phase_ids is not None and phase.id not in phase_ids:
            continue
        try:
            key = await _reuse_key_for(phase, source, cat, reuse_keys, by_id)
        except Exception as e:  # noqa: BLE001 - dedup invalidation must never abort a reingestion
            log.warning(f"Agent id: {source.agent_id}. {phase.id} reuse key failed for {source.name}: {e}")
            continue
        if key:
            await _delete_donor(donor_key(phase, key))
            forgotten.append(phase.id)
    return forgotten


async def _reuse_key_for(phase, source, cat, reuse_keys: Dict[str, str | None], by_id: Dict[str, IngestionPhase]) -> str | None:
    """The reuse key of a phase, folding in the keys of its dependencies (memoized in ``reuse_keys``)."""
    if phase.id in reuse_keys:
        return reuse_keys[phase.id]
    upstream: Dict[str, str] = {}
    for dep in phase.depends_on:
        dep_phase = by_id.get(dep)
        if dep_phase is None:
            continue
        dep_key = await _reuse_key_for(dep_phase, source, cat, reuse_keys, by_id)
        if dep_key:
            upstream[dep] = dep_key
    phase.upstream_reuse_keys = upstream
    reuse_keys[phase.id] = await phase.reuse_key(source, cat)
    return reuse_keys[phase.id]


async def _copy_from_donor(
    phase: IngestionPhase, entry: str, source: IngestionSource, cat, reuse_key: str | None = None,
) -> PhaseResult | None:
    """Copy the donor recorded under ``entry`` for the source, or None when there is no usable donor.

    A stale donor is deleted; any other dedup failure is only logged, so the phase falls through to ``process``.
    When the source already holds a copy of the same reuse key at least as new as the donor, that copy is kept."""
    donor = await _read_donor(entry, reuse_key=reuse_key)
    if donor is None or _same_source(donor, source):
        return None
    try:
        await phase.copy_guard(donor, source, cat)
    except ReuseStale:
        await _delete_donor(entry)
        return None
    except Exception as e:  # noqa: BLE001 - the dedup is an optimization, never a failure of the phase
        log.warning(f"Agent id: {source.agent_id}. {phase.id} reuse guard skipped for {source.name}: {e}")
        return None
    if reuse_key is not None and donor.created_at is not None:
        try:
            origin_key, origin_at = await phase.copy_origin(source, cat)
        except Exception:  # noqa: BLE001 - a missing origin never blocks the copy
            origin_key, origin_at = None, None
        if origin_key == reuse_key and origin_at is not None and origin_at >= donor.created_at:
            log.info(
                f"Agent id: {source.agent_id}. {phase.id} for {source.name} keeps its copy newer than the donor."
            )
            return PhaseResult(status="done", reason="existing copy is at least as fresh as the donor")
    try:
        return await phase.copy(donor, source, cat)
    except ReuseStale:
        await _delete_donor(entry)
        return None
    except Exception as e:  # noqa: BLE001 - the dedup is an optimization, never a failure of the phase
        log.warning(f"Agent id: {source.agent_id}. {phase.id} reuse skipped for {source.name}: {e}")
        return None


async def run_phase(phase: IngestionPhase, source: IngestionSource, cat, reuse_keys=None, by_id=None) -> PhaseResult:
    """Run a phase, copying another source's artifacts when it can; any dedup failure falls through to ``process``.

    ``reuse_keys`` and ``by_id`` are the memo and the graph of phases of a run: shared across the phases, they let a
    phase fold in the reuse keys of the phases it depends on. A phase with no ``reuse_key`` (the default) just runs.

    When the content key is set, the worker claims it before processing: another worker holding the claim makes this
    one return ``busy`` without processing, and the donor is registered before the claim is released."""
    reuse_keys = {} if reuse_keys is None else reuse_keys
    by_id = {phase.id: phase} if by_id is None else by_id
    key = None
    try:
        key = await _reuse_key_for(phase, source, cat, reuse_keys, by_id)
    except Exception as e:  # noqa: BLE001 - the dedup is an optimization, never a failure of the phase
        log.warning(f"Agent id: {source.agent_id}. {phase.id} reuse skipped for {source.name}: {e}")
    if key:
        entry = donor_key(phase, key)
        copied = await _copy_from_donor(phase, entry, source, cat, reuse_key=key)
        if copied is not None:
            return copied
        try:
            async with reuse_lock(phase, key, source):
                copied = await _copy_from_donor(phase, entry, source, cat, reuse_key=key)
                if copied is not None:
                    return copied
                result = await _run_phase(phase, source, cat)
                if result.status == "done":
                    lost = _lock_lost.get()
                    if lost is not None and lost.is_set():
                        raise LockLost(f"The reuse claim of {phase.id} for {source.name} is lost")
                    await _register_donor(entry, source)
                return result
        except ReuseBusy:
            return PhaseResult(status="busy", reason="another worker is processing identical content")
    return await _run_phase(phase, source, cat)


async def _stored_points(cat, source: IngestionSource) -> int | None:
    """The points stored for the source (``None`` when the store cannot be read: never force a re-processing on it)."""
    collection = str(VectorMemoryType.DECLARATIVE if source.chat_id is None else VectorMemoryType.EPISODIC)
    metadata = {"source": source.name}
    if source.chat_id is not None:
        metadata["chat_id"] = source.chat_id
    try:
        points, _ = await cat.vector_memory_handler.get_all_tenant_points(
            collection, metadata=metadata, with_vectors=False, limit=1,
        )
    except Exception as e:  # noqa: BLE001 - a store failure is not proof that the points are gone
        log.warning(f"Agent id: {source.agent_id}. Cannot check the stored points of {source.name}: {e}")
        return None
    return len(points or [])


async def store_grounded_freshness(ordered, tags, diary, cat, source: IngestionSource) -> bool:
    """Ground the freshness of a source in the store: a fresh diary over zero stored points is stale.

    When the embedding phase completed but the source has no stored point, the entries of ``parsing_chunking`` and
    ``embedding`` are dropped so they (and their dependents) run again, even when other phases still have work (a
    failed graph phase, or a reindex started from a later phase). Returns whether it forced them.
    """
    producing = (PHASE_PARSING_CHUNKING, PHASE_EMBEDDING)
    if (diary.get(PHASE_EMBEDDING) or {}).get("state") != STATE_COMPLETE:
        return False
    stored = await _stored_points(cat, source)
    if stored == 0:
        log.warning(
            f"Agent id: {source.agent_id}. The source {source.name} has no stored points despite its diary: "
            f"processing it again"
        )
        for phase_id in producing:
            diary.pop(phase_id, None)
        return True
    return False


async def run_phases(rabbit_hole, cat, source: IngestionSource, *, reindexing: bool = False) -> Dict | None:
    """Run the stale phases of the source (the lock of the source must be held) and write its final state.

    With ``reindexing`` the source is marked ``reindexing`` while its phases run (a full in-place reindex, e.g.
    ``RabbitHole.reingest_source``), and back to ``completed``/``error`` when they end. When a phase stops ``busy``
    (another worker is processing identical content) the row is left in flight (``processing``/``reindexing``) for the
    resume to retry.

    Returns the final row, or None when the row does not exist anymore (the source was deleted meanwhile).
    """
    agent, chat, name = source.agent_id, source.chat_id, source.name

    async def check() -> None:
        lost = _lock_lost.get()
        if lost is not None and lost.is_set():
            raise LockLost(name)
        if not await agent_exists(agent):
            raise IngestionCanceled(agent)

    async def write(**fields) -> None:
        await check()
        if not await crud_ingestions.update_status(agent, chat, name, **fields):
            raise IngestionCanceled(name)  # the row is gone: the chat, or the source, was deleted

    async def record(phase_id: str, entry: Dict) -> None:
        await check()
        if not await crud_ingestions.record_phase(agent, chat, name, phase_id, entry):
            raise IngestionCanceled(name)

    row = await crud_ingestions.get_status(agent, chat, name)
    if row is None:
        return None
    if row["status"] == IngestionStatus.DELETING.value:
        return row  # an interrupted deletion: only a deletion resumes it, the source is never brought back
    try:
        ordered = await collect_phases(rabbit_hole, cat)
        tags = await compute_tags(ordered, cat)
    except PhaseGraphError as e:
        await write(status=IngestionStatus.ERROR, phase=None, error=str(e), owner=None)
        return await crud_ingestions.get_status(agent, chat, name)

    diary: Dict[str, Dict] = dict(row.get("completed_phases") or {})
    ran: set = set()
    terminal = row["status"] in (IngestionStatus.COMPLETED.value, IngestionStatus.ERROR.value)
    # the diary may be fresh while the store lost the source (e.g. its collection was recreated): the producing
    # phases are forced again, even when other phases have work (a failed graph phase, a reindex from a later phase),
    # so a source never looks up to date without its points
    await store_grounded_freshness(ordered, tags, diary, cat, source)
    if terminal and not _has_work(ordered, tags, diary):
        return row  # nothing changed: nothing is written (the periodic checks run on every finished source)
    try:
        busy = await _run_ordered(ordered, tags, diary, ran, source, cat, write, record, reindexing=reindexing)
        if not busy:
            # the error of the source is the one of its first failed phase in execution order: the cause, not the
            # dependents failing after it
            errors = [diary[p.id] for p in ordered if diary.get(p.id, {}).get("state") == STATE_ERROR]
            if errors:
                await write(status=IngestionStatus.ERROR, phase=None, owner=None, error=errors[0].get("reason"))
            else:
                await write(status=IngestionStatus.COMPLETED, phase=None, owner=None, error=None)
    except IngestionCanceled:
        # the source is gone meanwhile (its agent, its chat or its row deleted): everything its phases produced goes,
        # of this run and of the previous ones, as in a deletion (the deletions are idempotent: its folder and points
        # may be gone already)
        for phase in reversed(ordered):
            try:
                await phase.delete(source, cat)
                await forget_phase_donors(phase, source)
            except Exception as e:  # noqa: BLE001 - best effort, the agent is gone
                log.warning(f"Cleanup of {phase.id} for {name} failed: {e}")
        raise
    return await crud_ingestions.get_status(agent, chat, name)


def _finished_at(entry: Dict | None) -> float | None:
    """The recorded end time of a diary entry, or None when it is missing or malformed."""
    if not isinstance(entry, dict):
        return None
    try:
        return float(entry.get("finished_at"))
    except (TypeError, ValueError):
        return None


def _dependency_finished_later(phase: IngestionPhase, entry: Dict, diary: Dict[str, Dict]) -> bool:
    """Whether any dependency finished after the phase (or has a timestamp while the phase has none)."""
    finished_at = _finished_at(entry)
    for dep in phase.depends_on:
        dependency_finished_at = _finished_at(diary.get(dep))
        if dependency_finished_at is None:
            continue
        if finished_at is None or dependency_finished_at > finished_at:
            return True
    return False


def _decide(phase: IngestionPhase, tags: Dict[str, str], diary: Dict[str, Dict], ran: set) -> str | None:
    """What a phase needs: ``"error"``/``"skipped"`` (a dependency failed or was skipped, and its entry does not say so
    yet), ``"run"`` (stale), or None (nothing)."""
    states = [diary.get(dep, {}).get("state") for dep in phase.depends_on]
    entry = diary.get(phase.id)
    if STATE_ERROR in states or STATE_SKIPPED in states:
        state = STATE_ERROR if STATE_ERROR in states else STATE_SKIPPED
        current = entry is not None and entry.get("state") == state and entry.get("tag") == tags[phase.id]
        return None if current else state
    if entry is None or entry.get("tag") != tags[phase.id] or any(dep in ran for dep in phase.depends_on):
        return "run"
    if _dependency_finished_later(phase, entry, diary):
        return "run"
    return None


def _has_work(ordered: List[IngestionPhase], tags: Dict[str, str], diary: Dict[str, Dict]) -> bool:
    return any(_decide(phase, tags, diary, set()) is not None for phase in ordered)


async def _phase_metadata(phase: IngestionPhase, cat) -> Dict:
    """The service name that produces the artifacts of a phase, recorded on the row at the start of the phase."""
    if phase.id == PHASE_PARSING_CHUNKING:
        name = getattr(getattr(cat, "chunker", None), "name", None)
        return {"chunker_name": str(name)} if name else {}
    if phase.id == PHASE_EMBEDDING:
        try:
            embedder = await cat.lizard.embedder()
        except Exception:  # noqa: BLE001 - the metadata is optional, the phase decides about a real failure
            return {}
        name = getattr(embedder, "name", None) or embedder.__class__.__name__
        return {"embedder_name": str(name)} if name else {}
    return {}


async def _run_ordered(ordered, tags, diary, ran, source, cat, write, record, *, reindexing: bool = False) -> bool:
    """Run the stale phases in order, recording each one when it ends (``diary`` and ``ran`` are updated).

    Returns True when a phase stopped ``busy``: no diary entry is written for it and the later phases do not run, so
    the row stays in flight for the resume to retry."""
    await write(
        status=IngestionStatus.REINDEXING if reindexing else IngestionStatus.PROCESSING, owner=OWNER, error=None,
    )
    by_id = {phase.id: phase for phase in ordered}
    reuse_keys: Dict[str, str | None] = {}
    for phase in ordered:
        decision = _decide(phase, tags, diary, ran)
        if decision is None:
            continue
        if decision != "run":
            cause = next(dep for dep in phase.depends_on if diary.get(dep, {}).get("state") == decision)
            reason = f"Depends on the {'failed' if decision == STATE_ERROR else 'skipped'} phase {cause}"
            diary[phase.id] = _entry(decision, tags[phase.id], reason=reason)
            await record(phase.id, diary[phase.id])
            ran.add(phase.id)
            continue

        await write(phase=phase.id, **await _phase_metadata(phase, cat))
        applies, reason = await phase.applies_to(source, cat)
        if not applies:
            result = PhaseResult(status="skipped", reason=reason)
        else:
            result = await run_phase(phase, source, cat, reuse_keys, by_id)
        if result.status == "busy":
            log.info(
                f"Agent id: {source.agent_id}. Phase {phase.id} for {source.name} is busy: "
                f"{result.reason or 'another worker is processing identical content'}"
            )
            return True
        state = {"done": STATE_COMPLETE, "skipped": STATE_SKIPPED}.get(result.status, STATE_ERROR)
        ran.add(phase.id)  # before recording: a cancellation while recording still cleans it up
        diary[phase.id] = _entry(state, tags[phase.id], result)
        await record(phase.id, diary[phase.id])
    return False


async def _delete_phase_artifacts(rabbit_hole, cat, source: IngestionSource, deleted: List[str], persist, phase_ids: set[str] | None = None) -> List[str]:
    """Run the delete of every phase in reverse order, skipping the ones already removed (``deleted``).

    ``persist(deleted)``, when given, records the phases removed so far: an interrupted deletion resumes from there.
    With ``phase_ids`` only those phases are removed, still in reverse execution order: the earlier phases' artifacts
    are kept (a reindex from a phase keeps what it depends on).
    """
    try:
        ordered = await collect_phases(rabbit_hole, cat)
    except PhaseGraphError:
        ordered = execution_order([ParsingChunkingPhase(rabbit_hole), EmbeddingPhase(rabbit_hole)])
    for phase in reversed(ordered):
        if phase_ids is not None and phase.id not in phase_ids:
            continue
        if phase.id in deleted:
            continue
        await phase.delete(source, cat)  # a failure leaves the row deleting, resumable
        await forget_phase_donors(phase, source)
        deleted.append(phase.id)
        if persist is not None:
            await persist(deleted)
    # A phase that is no longer installed cannot run its own delete: purge what it left behind, in every collection a
    # phase writes sources to. Scoped by ``metadata.source`` so no other source (and no shared graph entity) is touched.
    # This unscoped purge belongs to a FULL deletion only: a partial (from-phase) purge keeps the earlier phases.
    if phase_ids is None:
        for collection in (str(VectorMemoryType.DECLARATIVE), str(VectorMemoryType.EPISODIC)):
            await cat.vector_memory_handler.delete_tenant_points(collection, {"source": source.name})
    return deleted


async def purge_source_artifacts(rabbit_hole, cat, source: IngestionSource, phase_ids: set[str] | None = None) -> None:
    """Remove what every phase produced for the source (in reverse order), keeping its status row.

    Reusable by a reindex, which repopulates the row and the artifacts instead of deleting the source. The lock of the
    source must be held. With ``phase_ids`` only those phases are removed (in reverse execution order), so a reindex
    from a phase keeps the artifacts of the phases it depends on."""
    await _delete_phase_artifacts(rabbit_hole, cat, source, [], None, phase_ids)


async def delete_source(rabbit_hole, cat, source: IngestionSource) -> None:
    """Remove the source from the memory of the agent: what every phase produced (in reverse order), the files kept by
    the RabbitHole and the row. An interrupted deletion resumes from the phases not yet removed (the row stays
    ``deleting`` meanwhile). The lock of the source must be held."""
    agent, chat, name = source.agent_id, source.chat_id, source.name
    row = await crud_ingestions.get_status(agent, chat, name)
    deleted = list(row.get("deleted_phases") or []) if row else []
    if row is not None:
        await crud_ingestions.update_status(agent, chat, name, status=IngestionStatus.DELETING, phase=None)

    async def persist(removed: List[str]) -> None:
        await crud_ingestions.update_status(agent, chat, name, deleted_phases=removed)

    await _delete_phase_artifacts(rabbit_hole, cat, source, deleted, persist if row is not None else None)
    await crud_ingestions.delete_status(agent, chat, name)


__all__ = [
    "BOOT_ID", "OWNER", "IngestionCanceled", "LockError", "LockLost", "REUSE_LOCK_PREFIX", "ReuseBusy",
    "agent_exists", "collect_phases", "delete_source", "donor_key", "forget_phase_donors",
    "forget_source_reuse_donors", "purge_source_artifacts", "reuse_lock", "reuse_lock_key", "run_phase", "heartbeat_seconds",
    "lock_timeout_seconds", "run_phases", "source_lock", "store_grounded_freshness",
]

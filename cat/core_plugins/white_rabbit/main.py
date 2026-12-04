from typing import List

import cat.db.cruds.settings as crud_settings
from cat.exceptions import UnknownAgentException
from cat import BillTheLizard, hook, log
from cat.core_plugins.white_rabbit.white_rabbit import WhiteRabbit

scheduled_job_id = "re_embed_tools"


# IMPORTANT: This function MUST live at a module level (not inside another function) so that APScheduler + Redis can
# pickle/serialize it by its fully qualified import path.
# All runtime context is passed explicitly via kwargs.
async def re_embed_tools():
    """Re-embed all procedures (tools, MCP clients) for all CheshireCat instances"""
    global scheduled_job_id

    lizard = BillTheLizard()

    lock_acquired = lizard.white_rabbit.acquire_lock(scheduled_job_id)
    if not lock_acquired:
        return
    try:
        ccat_ids = await crud_settings.get_agents_main_keys()
        # Track errors to ensure we don't leave things hanging
        for ccat_id in ccat_ids:
            try:
                # an agent deleted meanwhile raises: the others are embedded anyway
                if (ccat := await lizard.get_cheshire_cat(ccat_id)) is None:
                    continue
                await ccat.embed_procedures()
                del ccat
            except Exception as e:
                log.error(f"WhiteRabbit: Failed re-embedding for Cat {ccat_id}: {e}")
    finally:
        # release the lock immediately
        lizard.white_rabbit.release_lock(scheduled_job_id)


def retry_job_id(agent_id: str) -> str:
    """The one pending retry of the embedding of the procedures of an agent (shared by every node)."""
    return f"retry_embed_procedures:{agent_id}"


def _white_rabbit():
    return BillTheLizard().white_rabbit


def schedule_embed_procedures_retry(agent_id: str, failed: List[str], attempt: int) -> None:
    """
    Schedule the next try of the embedding of the procedures of an agent, after some procedures (``failed``) could not
    list their triggers: after 1 minute, then 2, 4, ... up to 60 between two tries, while they keep failing. A retry
    already pending keeps its time, and tries these procedures too. Never raises: the embedding that failed has
    already kept the previous points of those procedures.
    """
    try:
        white_rabbit = _white_rabbit()
        if white_rabbit is None:
            log.warning(f"WhiteRabbit: not running, no retry of the procedures of agent {agent_id} ({failed})")
            return
        job_id = retry_job_id(agent_id)
        if (pending := white_rabbit.scheduler.get_job(job_id)) is not None:
            merged = sorted(set(pending.kwargs["failed"]) | set(failed))
            if merged != pending.kwargs["failed"]:
                white_rabbit.scheduler.modify_job(job_id, kwargs={**pending.kwargs, "failed": merged})
            return
        white_rabbit.schedule_job(
            retry_embed_procedures,
            job_id=job_id,
            minutes=min(2 ** attempt, 60),
            agent_id=agent_id,
            failed=sorted(failed),
            attempt=attempt,
        )
    except Exception as e:  # e.g. scheduled meanwhile by another node (ConflictingIdError), or the store unreachable
        log.warning(f"WhiteRabbit: retry of the procedures of agent {agent_id} not scheduled: {e}")


# IMPORTANT: module level, as `re_embed_tools`, to be serialized by its import path
async def retry_embed_procedures(agent_id: str, failed: List[str], attempt: int):
    """
    Try again the embedding of the procedures of an agent. The procedures that failed are asked first: as soon as one
    of them answers (or is gone, e.g. its plugin was deactivated), everything is embedded again (the ones still failing
    keep their points, and are tried again later); while none answers, the next try is scheduled, later. A deleted
    agent is left alone.
    """
    try:
        ccat = await BillTheLizard().get_cheshire_cat(agent_id)  # a retry is only for an agent (never the system)
    except UnknownAgentException:
        log.info(f"WhiteRabbit: agent {agent_id} deleted, no more retries of its procedures")
        return

    procedures = {p.name: p for p in ccat.plugin_manager.procedures}
    still_failing = []
    for name in failed:
        if (procedure := procedures.get(name)) is None:
            continue
        try:
            await procedure.to_document_recall()
        except Exception as e:
            log.warning(f"WhiteRabbit: procedure `{name}` of agent {agent_id} still not answering: {e}")
            still_failing.append(name)

    if len(still_failing) == len(failed):
        schedule_embed_procedures_retry(agent_id, still_failing, attempt + 1)
        return

    await ccat.embed_procedures(retry_attempt=attempt + 1)


@hook
async def after_lizard_bootstrap(lizard: BillTheLizard):
    # Start scheduling system and attach it to the BillTheLizard core class
    lizard.white_rabbit = WhiteRabbit()

    try:
        settings = await lizard.plugin_manager.get_plugin().load_settings()
        interval_job_days = int(settings["embed_procedures_every_n_days"])
    except (ValueError, KeyError):
        interval_job_days = None

    if not interval_job_days:
        # turned off: the job of a previous run stays in the shared store, so it goes (no-op when absent)
        lizard.white_rabbit.remove_job(scheduled_job_id)
        return

    # schedule_interval_job uses replace_existing=True, so re-scheduling the same
    # job id is idempotent across the N workers that run this hook against the shared
    # RedisJobStore. No explicit get/remove needed (and get→remove→add is racy).
    # start_date=now makes the first fire happen right after bootstrap (restart),
    # then every `days` relative to that anchor.
    lizard.white_rabbit.schedule_interval_job(
        job=re_embed_tools,
        job_id=scheduled_job_id,
        days=interval_job_days,
        run_now=True,  # at every startup too: the procedures are aligned after a deploy (e.g. a plugin upgraded)
    )


@hook(priority=0)
def before_lizard_shutdown(lizard) -> None:
    lizard.white_rabbit.shutdown()
    lizard.white_rabbit = None


@hook(priority=0)
def after_plugin_toggling_on_system(plugin_id: str, lizard: BillTheLizard) -> None:
    global scheduled_job_id

    this_plugin = lizard.plugin_manager.get_plugin()
    if plugin_id != this_plugin.id:
        return

    active_plugins = lizard.plugin_manager.active_plugins
    if plugin_id not in active_plugins and lizard.white_rabbit.get_job(scheduled_job_id):
        lizard.white_rabbit.remove_job(scheduled_job_id)

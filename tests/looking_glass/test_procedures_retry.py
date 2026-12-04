"""A procedure that does not answer while the procedures are embedded (an MCP server down, or not ready yet when the
Cat starts) neither stops the embedding of the others nor loses its triggers: its points stay, and the embedding is
tried again later, on the White Rabbit, until it answers."""
import asyncio
import uuid
from types import SimpleNamespace

import pytest
from apscheduler.jobstores.base import ConflictingIdError
from hypothesis import HealthCheck, example, given, settings, strategies as st
from langchain_core.documents import Document

import cat.looking_glass.cheshire_cat as cheshire_cat_module
from cat.exceptions import UnknownAgentException
from cat.core_plugins.white_rabbit import main as white_rabbit_main
from cat.looking_glass.cheshire_cat import CheshireCat
from cat.services.memory.models import PointStruct, VectorMemoryType

PROCEDURAL = str(VectorMemoryType.PROCEDURAL)


class FakeProcedure:
    """A procedure as the embedding sees it: a name (the ``source`` of its points) and its triggers. ``down`` is the
    state of its server, read at every listing, as a real ``CatMcpClient`` connects at every embedding."""

    type = None

    def __init__(self, name, tools=("one",), down=False):
        self.name = name
        self.tools = list(tools)
        self.down = down

    async def to_document_recall(self):
        if self.down:
            raise RuntimeError("Client failed to connect: All connection attempts failed")
        return [
            SimpleNamespace(document=Document(page_content=f"{self.name} {tool}", metadata={"source": self.name}))
            for tool in self.tools
        ]


class FakeWhiteRabbit:
    """The shared job store: one job per id (a second one with the same id is refused, as APScheduler does); its
    ``scheduler`` reads and changes a pending job, as APScheduler's ``get_job``/``modify_job`` do."""

    def __init__(self):
        self.jobs = {}
        self.scheduler = SimpleNamespace(get_job=self.jobs.get, modify_job=self._modify_job)

    def _modify_job(self, job_id, **changes):
        for name, value in changes.items():
            setattr(self.jobs[job_id], name, value)

    def get_job(self, job_id):
        return self.jobs.get(job_id)

    def schedule_job(self, job, job_id=None, minutes=0, **kwargs):
        if job_id in self.jobs:
            raise ConflictingIdError(job_id)
        self.jobs[job_id] = SimpleNamespace(job=job, minutes=minutes, kwargs=kwargs)
        return job_id

    async def fire(self, job_id):
        """The job runs: APScheduler takes a one-shot job out of the store when it runs it."""
        pending = self.jobs.pop(job_id)
        await pending.job(**pending.kwargs)


@pytest.fixture
def rabbit(monkeypatch):
    rabbit = FakeWhiteRabbit()
    monkeypatch.setattr(white_rabbit_main, "_white_rabbit", lambda: rabbit)
    return rabbit


async def _plant(cat, source):
    from cat.services.factory.embedder import embedding_size

    size = await embedding_size(await cat.embedder())
    point = PointStruct(
        id=uuid.uuid4().hex, vector=[0.1] * size, payload={"page_content": "old", "metadata": {"source": source}}
    )
    await cat.vector_memory_handler.add_points_to_tenant(PROCEDURAL, [point])
    return point.id


async def _sources(cat):
    points, _ = await cat.vector_memory_handler.get_all_tenant_points(PROCEDURAL, with_vectors=False)
    return sorted((p.payload["metadata"]["source"], str(p.id)) for p in points)


def _procedures(monkeypatch, cat, procedures):
    monkeypatch.setattr(type(cat.plugin_manager), "procedures", property(lambda self: procedures))


async def test_an_unreachable_procedure_keeps_its_points_and_the_others_are_embedded(cheshire_cat, monkeypatch, rabbit):
    kept = await _plant(cheshire_cat, "weather_mcp")
    await _plant(cheshire_cat, "uninstalled_tool")  # a procedure gone since: its points go
    _procedures(monkeypatch, cheshire_cat, [FakeProcedure("local_tool"), FakeProcedure("weather_mcp", down=True)])

    await cheshire_cat.embed_procedures()

    sources = await _sources(cheshire_cat)
    assert [s for s, _ in sources] == ["local_tool", "weather_mcp"]
    assert ("weather_mcp", kept) in sources  # the same point, not embedded again
    job = rabbit.jobs[white_rabbit_main.retry_job_id(cheshire_cat.agent_key)]
    assert job.minutes == 1
    assert job.kwargs == {"agent_id": cheshire_cat.agent_key, "failed": ["weather_mcp"], "attempt": 0}


async def test_when_every_procedure_answers_no_retry_is_scheduled(cheshire_cat, monkeypatch, rabbit):
    _procedures(monkeypatch, cheshire_cat, [FakeProcedure("local_tool"), FakeProcedure("weather_mcp")])

    await cheshire_cat.embed_procedures()

    assert [s for s, _ in await _sources(cheshire_cat)] == ["local_tool", "weather_mcp"]
    assert rabbit.jobs == {}


@pytest.mark.parametrize("attempt, minutes", [(0, 1), (1, 2), (3, 8), (5, 32), (6, 60), (20, 60)])
def test_the_retries_wait_longer_and_longer(rabbit, attempt, minutes):
    white_rabbit_main.schedule_embed_procedures_retry("agent", ["weather_mcp"], attempt)

    assert rabbit.jobs[white_rabbit_main.retry_job_id("agent")].minutes == minutes


def test_one_retry_at_a_time_per_agent_covering_every_failed_procedure(rabbit):
    white_rabbit_main.schedule_embed_procedures_retry("agent", ["weather_mcp"], 0)
    white_rabbit_main.schedule_embed_procedures_retry("agent", ["maps_mcp", "weather_mcp"], 0)  # pending: joins it
    white_rabbit_main.schedule_embed_procedures_retry("another_agent", ["weather_mcp"], 0)

    assert set(rabbit.jobs) == {white_rabbit_main.retry_job_id("agent"), white_rabbit_main.retry_job_id("another_agent")}
    job = rabbit.jobs[white_rabbit_main.retry_job_id("agent")]
    assert job.kwargs == {"agent_id": "agent", "failed": ["maps_mcp", "weather_mcp"], "attempt": 0}
    assert job.minutes == 1  # the pending retry keeps its time


def test_a_retry_that_cannot_be_scheduled_does_not_fail_the_embedding(monkeypatch):
    monkeypatch.setattr(white_rabbit_main, "_white_rabbit", lambda: None)  # the scheduler is not started
    white_rabbit_main.schedule_embed_procedures_retry("agent", ["weather_mcp"], 0)

    class Refusing(FakeWhiteRabbit):
        def schedule_job(self, *args, **kwargs):
            raise ConflictingIdError("scheduled meanwhile by another node")

    monkeypatch.setattr(white_rabbit_main, "_white_rabbit", Refusing)
    white_rabbit_main.schedule_embed_procedures_retry("agent", ["weather_mcp"], 0)


def _lizard(monkeypatch, cat):
    async def get_cheshire_cat(agent_id):
        if cat is None or agent_id != cat.agent_key:
            raise UnknownAgentException("Bad Request")  # as BillTheLizard does for an agent deleted meanwhile
        return cat

    monkeypatch.setattr(white_rabbit_main, "BillTheLizard", lambda: SimpleNamespace(get_cheshire_cat=get_cheshire_cat))


async def test_the_retry_of_a_deleted_agent_stops(monkeypatch, rabbit):
    _lizard(monkeypatch, None)

    await white_rabbit_main.retry_embed_procedures(agent_id="gone", failed=["weather_mcp"], attempt=2)

    assert rabbit.jobs == {}


async def test_the_retry_waits_again_while_the_server_is_down_without_embedding(cheshire_cat, monkeypatch, rabbit):
    _lizard(monkeypatch, cheshire_cat)
    _procedures(monkeypatch, cheshire_cat, [FakeProcedure("local_tool"), FakeProcedure("weather_mcp", down=True)])
    embedded = []
    monkeypatch.setattr(CheshireCat, "embed_procedures", lambda self, **kw: embedded.append(kw))

    await white_rabbit_main.retry_embed_procedures(agent_id=cheshire_cat.agent_key, failed=["weather_mcp"], attempt=2)

    assert embedded == []
    job = rabbit.jobs[white_rabbit_main.retry_job_id(cheshire_cat.agent_key)]
    assert (job.minutes, job.kwargs["attempt"]) == (8, 3)


@pytest.mark.parametrize("procedures", [
    [FakeProcedure("local_tool"), FakeProcedure("weather_mcp")],  # the server answers again
    [FakeProcedure("local_tool")],  # its plugin was deactivated meanwhile
])
async def test_the_retry_embeds_again_when_the_server_answers(cheshire_cat, monkeypatch, rabbit, procedures):
    _lizard(monkeypatch, cheshire_cat)
    _procedures(monkeypatch, cheshire_cat, procedures)
    await _plant(cheshire_cat, "weather_mcp")

    await white_rabbit_main.retry_embed_procedures(agent_id=cheshire_cat.agent_key, failed=["weather_mcp"], attempt=2)

    assert [s for s, _ in await _sources(cheshire_cat)] == [p.name for p in procedures]
    assert rabbit.jobs == {}


async def test_the_retry_embeds_as_soon_as_one_of_the_failed_servers_answers(cheshire_cat, monkeypatch, rabbit):
    """A server down for good (a wrong URL, a server dismissed) must not hold back the tools of the others."""
    _lizard(monkeypatch, cheshire_cat)
    dead = FakeProcedure("dead_mcp", down=True)
    _procedures(monkeypatch, cheshire_cat, [FakeProcedure("local_tool"), FakeProcedure("weather_mcp"), dead])
    kept = await _plant(cheshire_cat, "dead_mcp")

    await white_rabbit_main.retry_embed_procedures(
        agent_id=cheshire_cat.agent_key, failed=["dead_mcp", "weather_mcp"], attempt=2
    )

    assert [s for s, _ in await _sources(cheshire_cat)] == ["dead_mcp", "local_tool", "weather_mcp"]
    assert ("dead_mcp", kept) in await _sources(cheshire_cat)
    job = rabbit.jobs[white_rabbit_main.retry_job_id(cheshire_cat.agent_key)]
    assert job.kwargs == {"agent_id": cheshire_cat.agent_key, "failed": ["dead_mcp"], "attempt": 3}


async def test_toggling_a_plugin_keeps_the_points_of_a_server_down(cheshire_cat, monkeypatch, rabbit):
    from cat.looking_glass.mad_hatter.mad_hatter import MadHatter

    kept = await _plant(cheshire_cat, "weather_mcp")
    _procedures(monkeypatch, cheshire_cat, [FakeProcedure("local_tool"), FakeProcedure("weather_mcp", down=True)])

    async def toggle(self, plugin_id):
        return None

    monkeypatch.setattr(MadHatter, "toggle_plugin", toggle)

    await cheshire_cat.toggle_plugin("another_plugin")

    assert ("weather_mcp", kept) in await _sources(cheshire_cat)


async def test_the_weekly_re_embedding_goes_on_after_an_agent_deleted_meanwhile(cheshire_cat, monkeypatch):
    embedded = []

    async def embed_procedures(self, **kwargs):
        embedded.append(self.agent_key)

    async def get_agents_main_keys():
        return ["deleted_meanwhile", cheshire_cat.agent_key]

    _lizard(monkeypatch, cheshire_cat)
    lizard = white_rabbit_main.BillTheLizard()
    lizard.white_rabbit = SimpleNamespace(acquire_lock=lambda job_id: True, release_lock=lambda job_id: None)
    monkeypatch.setattr(white_rabbit_main, "BillTheLizard", lambda: lizard)
    monkeypatch.setattr(white_rabbit_main.crud_settings, "get_agents_main_keys", get_agents_main_keys)
    monkeypatch.setattr(CheshireCat, "embed_procedures", embed_procedures)

    await white_rabbit_main.re_embed_tools()

    assert embedded == [cheshire_cat.agent_key]


# --- the lifecycle, as a whole: servers going down and up, embeddings, retries, the agent deleted -----------------

class FakeVectorMemory:
    """The procedural points of one agent."""

    def __init__(self):
        self.points = {}

    async def delete_tenant_points(self, collection_name, metadata=None):
        assert metadata is None
        self.points.clear()

    async def get_all_tenant_points(self, collection_name, with_vectors=True, **kwargs):
        return [SimpleNamespace(id=i, payload=p) for i, p in self.points.items()], None

    async def delete_tenant_points_by_ids(self, collection_name, points_ids):
        for i in points_ids:
            self.points.pop(i, None)

    async def add_points_to_tenant(self, collection_name, points):
        self.points |= {p.id: p.payload for p in points}


class FakeAgent:
    """What ``embed_procedures`` reads of an agent, around the real method."""

    def __init__(self, procedures):
        self._id = self.agent_key = "agent"
        self.plugin_manager = SimpleNamespace(procedures=procedures)
        self.vector_memory_handler = FakeVectorMemory()
        self.embedded_texts = 0  # what the embedder was asked: a paid service, for many embedders

    async def embedder(self):
        def embed_documents(texts):
            self.embedded_texts += len(texts)
            return [[0.1, 0.2] for _ in texts]

        return SimpleNamespace(name="fake", embed_documents=embed_documents)

    embed_procedures = CheshireCat.embed_procedures


SERVERS = ["weather_mcp", "maps_mcp"]
OPERATIONS = st.one_of(
    st.tuples(st.just("down"), st.sampled_from(SERVERS)),  # a server stops answering (restart, deploy, network)
    st.tuples(st.just("up"), st.sampled_from(SERVERS)),  # it answers again
    st.tuples(st.just("new_tool"), st.sampled_from(SERVERS)),  # its tools change (a new version of the server)
    st.tuples(st.just("embed"), st.none()),  # an embedding: startup, plugin toggled, weekly White Rabbit job
    st.tuples(st.just("fire"), st.none()),  # the pending retry runs
    st.tuples(st.just("delete"), st.none()),  # the agent is deleted
)


@settings(max_examples=200, deadline=None, suppress_health_check=list(HealthCheck))
@example(operations=[("down", "weather_mcp"), ("embed", None), ("fire", None), ("up", "weather_mcp"), ("fire", None)])
@example(operations=[("embed", None), ("down", "weather_mcp"), ("new_tool", "weather_mcp"), ("embed", None),
                     ("up", "weather_mcp"), ("fire", None)])
@example(operations=[("down", "maps_mcp"), ("embed", None), ("delete", None), ("fire", None)])
@example(operations=[("down", "weather_mcp"), ("embed", None), ("down", "maps_mcp"), ("embed", None)])  # joins
@example(operations=[("down", "weather_mcp"), ("down", "maps_mcp"), ("embed", None), ("up", "weather_mcp"),
                     ("fire", None)])  # one server back is enough to embed
@given(operations=st.lists(OPERATIONS, max_size=12))
def test_the_procedures_of_an_agent_survive_their_servers(operations):
    asyncio.run(_the_procedures_of_an_agent_survive_their_servers(operations))


async def _the_procedures_of_an_agent_survive_their_servers(operations):
    servers = {name: FakeProcedure(name, tools=["v0"], down=False) for name in SERVERS}
    agent = FakeAgent([FakeProcedure("local_tool"), *servers.values()])
    rabbit = FakeWhiteRabbit()
    alive = True
    embedded = {}  # server -> its tools as last embedded (the model: what the memory must hold)
    attempt = None  # the attempt of the pending retry, as the model expects it
    job_id = white_rabbit_main.retry_job_id(agent.agent_key)
    down_at_last_embedding = set()

    async def get_cheshire_cat(agent_id):
        if not (alive and agent_id == agent.agent_key):
            raise UnknownAgentException("Bad Request")
        return agent

    async def embedding_size(embedder):
        return 2

    async def same_thread(func, *args):
        return func(*args)

    saved = (white_rabbit_main._white_rabbit, white_rabbit_main.BillTheLizard, cheshire_cat_module.embedding_size,
             cheshire_cat_module.run_in_ingestion_executor)
    white_rabbit_main._white_rabbit = lambda: rabbit
    white_rabbit_main.BillTheLizard = lambda: SimpleNamespace(get_cheshire_cat=get_cheshire_cat)
    cheshire_cat_module.embedding_size = embedding_size
    cheshire_cat_module.run_in_ingestion_executor = same_thread
    try:
        for kind, server in operations:
            if kind == "down":
                servers[server].down = True
            elif kind == "up":
                servers[server].down = False
            elif kind == "new_tool":
                servers[server].tools = [f"v{len(servers[server].tools)}"]
            elif kind == "embed" and alive:
                await agent.embed_procedures()
                down_at_last_embedding = {name for name, s in servers.items() if s.down}
                embedded |= {name: list(s.tools) for name, s in servers.items() if not s.down}
                if any(s.down for s in servers.values()) and attempt is None:
                    attempt = 0
            elif kind == "fire" and job_id in rabbit.jobs:
                failed = rabbit.jobs[job_id].kwargs["failed"]
                before = agent.embedded_texts
                await rabbit.fire(job_id)
                if not alive:
                    attempt = None
                    down_at_last_embedding = set()
                    assert agent.embedded_texts == before
                elif all(servers[name].down for name in failed):
                    attempt += 1  # waits again, without embedding
                    assert agent.embedded_texts == before
                else:
                    embedded |= {name: list(s.tools) for name, s in servers.items() if not s.down}
                    down_at_last_embedding = {name for name, s in servers.items() if s.down}
                    # another server down meanwhile: the retries go on, waiting longer
                    attempt = attempt + 1 if any(s.down for s in servers.values()) else None
            elif kind == "delete":
                alive = False

            # the rules, at every step
            held = {}
            for payload in agent.vector_memory_handler.points.values():
                held.setdefault(payload["metadata"]["source"], []).append(payload["page_content"].split()[-1])
            if embedded:  # once embedded: the local tool, and every server as last seen answering, never lost
                assert held.get("local_tool") == ["one"]
                assert {name: held.get(name) for name in embedded} == embedded
            pending = rabbit.jobs.get(job_id)
            if attempt is None:
                assert pending is None
            else:
                assert pending is not None and pending.kwargs["attempt"] == attempt
                assert pending.minutes == min(2 ** attempt, 60)
                # every server seen down by the last embedding is tried again
                assert down_at_last_embedding <= set(pending.kwargs["failed"])
    finally:
        (white_rabbit_main._white_rabbit, white_rabbit_main.BillTheLizard, cheshire_cat_module.embedding_size,
         cheshire_cat_module.run_in_ingestion_executor) = saved


def test_the_retries_go_on_the_white_rabbit_of_the_lizard(monkeypatch):
    rabbit = FakeWhiteRabbit()
    monkeypatch.setattr(white_rabbit_main, "BillTheLizard", lambda: SimpleNamespace(white_rabbit=rabbit))

    white_rabbit_main.schedule_embed_procedures_retry("agent", ["weather_mcp"], 0)

    assert white_rabbit_main.retry_job_id("agent") in rabbit.jobs


def test_the_procedures_are_always_embedded_all_together():
    """Embedding only one type of procedure cleared the triggers of the others: no caller asks for it."""
    import inspect

    assert list(inspect.signature(CheshireCat.embed_procedures).parameters) == ["self", "retry_attempt"]

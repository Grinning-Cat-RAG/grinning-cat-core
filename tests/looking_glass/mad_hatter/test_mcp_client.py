"""The tools of an MCP server, reached through the ``CatMcpClient`` of a plugin, as the agent uses them at every turn:
rebuilt from the procedural memory, converted to langchain tools, called with the arguments of the LLM. A real (in
memory) MCP server answers; an unreachable one is a URL where nothing listens."""
import asyncio
import json
import os
import sys

import pytest
from hypothesis import HealthCheck, example, given, settings, strategies as st
from fastmcp import Client
from mcp.types import ImageContent, TextContent, Tool

from cat import CatMcpClient, mcp_client
from cat.looking_glass.mad_hatter.procedures import CatProcedure

from fastmcp.client.transports import PythonStdioTransport

from tests.mocks import mcp_server
from tests.mocks.mcp_server import server

@mcp_client
class Calc(CatMcpClient):
    """The docstring, not used: a description is declared."""
    name = "calc"
    description = "Calculator and weather"

    @property
    def init_args(self):
        return [server]


@mcp_client
class PlainClient(CatMcpClient):
    """Tools of the test server."""

    @property
    def init_args(self):
        return [server]


@mcp_client
class Unreachable(CatMcpClient):
    """A server that does not answer."""
    name = "unreachable"

    @property
    def init_args(self):
        return {"transport": "http://127.0.0.1:9/mcp", "init_timeout": 5}


@mcp_client
class Impatient(CatMcpClient):
    """A client declaring its own timeout."""
    name = "impatient"

    @property
    def init_args(self):
        return {"transport": server, "timeout": 0.5}


@mcp_client
class StdioClient(CatMcpClient):
    """A server run as a process (stdio)."""
    name = "stdio"

    @property
    def init_args(self):
        return [PythonStdioTransport(mcp_server.__file__, python_cmd=sys.executable)]


@pytest.fixture
def list_calls(monkeypatch):
    calls = []
    real = Client.list_tools

    async def counting(self, *args, **kwargs):
        calls.append(type(self).__name__)
        return await real(self, *args, **kwargs)

    monkeypatch.setattr(Client, "list_tools", counting)
    return calls


@pytest.fixture(autouse=True)
def _forget_tool_lists():
    """The known list of tools lives as long as the plugin: each test starts from a plugin just loaded."""
    for client in (Calc, PlainClient, Unreachable, Impatient):
        client.remember_tools(None)
    yield
    for client in (Calc, PlainClient, Unreachable, Impatient):
        client.remember_tools(None)


async def _turn_tool(client: CatMcpClient, tool_name: str):
    """What a conversation turn does: the procedure rebuilt from its trigger in memory, then converted."""
    docs = await client.to_document_recall()
    doc = next(d for d in docs if d.document.metadata["obj_data"]["input_params"]["tool_source"].endswith(f"_{tool_name}"))
    rebuilt = CatProcedure.from_document_recall(doc, stray=None)
    return await rebuilt.langchainfy()


async def _call(lc_tool, args):
    return await lc_tool.ainvoke({"name": lc_tool.name, "args": args, "id": "call-1", "type": "tool_call"})


async def test_a_tool_with_arguments_gets_them_and_the_llm_reads_its_text():
    lc = await _turn_tool(Calc, "add")

    msg = await _call(lc, {"a": 2, "b": 3})

    assert lc.name == "calc_add"
    assert msg.status == "success"
    assert msg.content == "5"


async def test_a_structured_result_reaches_the_llm_as_its_json():
    lc = await _turn_tool(Calc, "forecast")

    msg = await _call(lc, {"city": "Rome"})

    assert msg.status == "success"
    assert json.loads(msg.content) == {"city": "Rome", "sky": "clear"}


async def test_an_error_of_the_server_tool_goes_back_to_the_llm():
    lc = await _turn_tool(Calc, "broken")

    msg = await _call(lc, {})

    assert msg.status == "error"
    assert "the weather service is down" in msg.content


async def test_invalid_arguments_rejected_by_the_server_go_back_to_the_llm():
    lc = await _turn_tool(Calc, "add")

    msg = await _call(lc, {"a": "two", "b": 3})

    assert msg.status == "error"
    assert "a" in msg.content


async def test_a_server_gone_after_the_embedding_is_an_error_message_for_the_llm():
    Unreachable.remember_tools([Tool(name="lookup", inputSchema={"type": "object", "properties": {}})])
    rebuilt = Unreachable.reconstruct_from_params({"tool_source": "unreachable_lookup"})
    lc = await rebuilt.langchainfy()

    msg = await _call(lc, {})

    assert msg.status == "error"
    assert "unreachable_lookup" in msg.content
    assert "not available" in msg.content


async def test_the_declared_name_and_description_are_used():
    assert Calc.name == "calc"
    assert Calc.description == "Calculator and weather"
    assert PlainClient.name == "plainclient"
    assert PlainClient.description == "Tools of the test server."


async def test_an_unreachable_server_fails_the_listing_of_its_tools():
    with pytest.raises(Exception):
        await Unreachable.to_document_recall()


async def test_the_turns_do_not_connect_to_the_server_to_list_its_tools(list_calls):
    docs = await Calc.to_document_recall()  # the embedding lists the tools
    assert list_calls == ["Calc"]

    for doc in docs:
        rebuilt = CatProcedure.from_document_recall(doc, stray=None)
        assert await rebuilt.langchainfy() is not None

    assert list_calls == ["Calc"]


async def test_every_embedding_lists_the_tools_again(list_calls):
    await Calc.to_document_recall()
    await Calc.to_document_recall()

    assert list_calls == ["Calc", "Calc"]


async def test_a_tool_missing_from_the_known_list_is_looked_up_on_the_server_once(list_calls):
    """Another node embedded a newer list of tools: this node lists them again, once."""
    Calc.remember_tools([])
    rebuilt = Calc.reconstruct_from_params({"tool_source": "calc_add"})

    lc = await rebuilt.langchainfy()
    gone = await Calc.reconstruct_from_params({"tool_source": "calc_removed_meanwhile"}).langchainfy()

    assert lc is not None and lc.name == "calc_add"
    assert gone is None
    assert list_calls == ["Calc", "Calc"]


def test_a_server_that_hangs_is_given_up_after_30_seconds_unless_the_client_says_otherwise(monkeypatch):
    received = []
    real = Client.__init__

    def recording(self, *args, **kwargs):
        received.append(kwargs)
        real(self, *args, **kwargs)

    monkeypatch.setattr(Client, "__init__", recording)

    type(Calc)()
    type(Impatient)()

    assert (received[0]["timeout"], received[0]["init_timeout"]) == (30, 30)
    assert (received[1]["timeout"], received[1]["init_timeout"]) == (0.5, 30)


async def test_a_tool_that_hangs_is_an_error_message_for_the_llm():
    lc = await _turn_tool(Impatient, "slow")

    msg = await asyncio.wait_for(_call(lc, {}), 10)

    assert msg.status == "error"
    assert "impatient_slow" in msg.content


async def test_an_error_of_a_tool_lists_the_tools_again(list_calls):
    """The server may have changed the arguments of the tool: the next turns read its new schema."""
    lc = await _turn_tool(Calc, "broken")
    assert list_calls == ["Calc"]

    await _call(lc, {})

    assert list_calls == ["Calc", "Calc"]


@pytest.mark.parametrize("content, structured, expected", [
    ([TextContent(type="text", text="a"), ImageContent(type="image", data="AA==", mimeType="image/png")], None,
     "a\n[image content]"),
    ([], {"sky": "clear"}, '{"sky": "clear"}'),
    ([], None, ""),
])
def test_what_the_llm_reads_of_any_result(content, structured, expected):
    from fastmcp.client.client import CallToolResult

    from cat.looking_glass.mad_hatter.decorators.mcp_client import _result_text

    result = CallToolResult(content=content, structured_content=structured, meta=None, data=None, is_error=False)
    assert _result_text(result) == expected


async def test_a_failed_listing_after_an_error_still_returns_the_error(monkeypatch):
    lc = await _turn_tool(Calc, "broken")

    async def failing(self, *args, **kwargs):
        raise RuntimeError("Client failed to connect")

    monkeypatch.setattr(Client, "list_tools", failing)
    msg = await _call(lc, {})

    assert msg.status == "error"
    assert "the weather service is down" in msg.content


async def test_the_client_shows_its_tools():
    assert repr(Calc) == "CatMcpClient(name=calc, tools=Not loaded)"
    await Calc.to_document_recall()
    assert repr(Calc) == "CatMcpClient(name=calc, tools=add, forecast, broken, slow, pid, wait)"


async def test_the_calls_go_through_the_client_of_the_plugin(monkeypatch):
    used = []
    real = Client.call_tool

    async def recording(self, *args, **kwargs):
        used.append(self)
        return await real(self, *args, **kwargs)

    monkeypatch.setattr(Client, "call_tool", recording)
    lc = await _turn_tool(Calc, "add")

    await _call(lc, {"a": 1, "b": 1})

    assert used == [Calc]


async def test_a_stdio_server_is_started_once_for_all_the_turns_and_stopped_with_its_client():
    try:
        pids = set()
        for _ in range(3):  # three turns
            msg = await _call(await _turn_tool(StdioClient, "pid"), {})
            pids.add(int(msg.content))
        assert len(pids) == 1
        (server_pid,) = pids
        os.kill(server_pid, 0)  # still running between the turns

        await StdioClient.close()  # the plugin is unloaded
        await asyncio.sleep(0.5)

        with pytest.raises(ProcessLookupError):
            os.kill(server_pid, 0)
    finally:
        await StdioClient.close()


# --- the client of the plugin over its whole life: turns together, its stdio server dying, the plugin unloaded ------

def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


async def _wait_gone(pid: int):
    for _ in range(50):
        if not _alive(pid):
            return
        await asyncio.sleep(0.1)


STDIO_OPERATIONS = st.one_of(
    st.tuples(st.just("turns"), st.lists(st.sampled_from([0.0, 0.3]), min_size=1, max_size=4)),  # turns together
    st.tuples(st.just("crash"), st.none()),  # the server process dies (crash, killed for memory)
    st.tuples(st.just("unload"), st.none()),  # the plugin is deactivated or upgraded: its client is closed
)


@settings(max_examples=8, deadline=None, suppress_health_check=list(HealthCheck))
@example(operations=[("turns", [0.0]), ("crash", None), ("turns", [0.0]), ("turns", [0.0, 0.3])])
@example(operations=[("turns", [0.3, 0.3, 0.0]), ("unload", None), ("turns", [0.0])])
@example(operations=[("crash", None), ("unload", None), ("turns", [0.0])])
@example(operations=[("turns", [0.0]), ("crash", None), ("unload", None)])  # the plugin unloaded after its server died
@given(operations=st.lists(STDIO_OPERATIONS, max_size=6))
def test_one_stdio_server_for_every_turn_restarted_when_it_dies_and_stopped_with_the_plugin(operations):
    asyncio.run(_one_stdio_server_for_every_turn(operations))


async def _one_stdio_server_for_every_turn(operations):
    cls = type(StdioClient)
    client = cls()  # a load of the plugin: its client, as `@mcp_client` makes it
    cls._plugin_client = client
    cls.remember_tools(None)
    server_pid = None  # the process of the server, as the model knows it
    crashed = unloaded = False
    started = set()
    try:
        await client.to_document_recall()  # the embedding of the procedures lists the tools
        for kind, arg in operations:
            if kind == "turns":
                tools = [await cls.reconstruct_from_params({"tool_source": "stdio_wait"}).langchainfy() for _ in arg]
                answers = await asyncio.gather(*[_call(lc, {"seconds": s}) for lc, s in zip(tools, arg)])
                pids = {int(a.content) for a in answers if a.status == "success"}
                started |= pids
                if unloaded:
                    assert all(a.status == "error" and "not available" in a.content for a in answers)
                elif crashed:
                    # only the turns that find the server dead get an error: the next ones get a new process
                    assert crashed == "found" and all(a.status == "success" for a in answers) or crashed is True
                    crashed = False if all(a.status == "success" for a in answers) else "found"
                else:
                    assert all(a.status == "success" for a in answers)
                if pids:
                    assert len(pids) == 1  # the turns together share one process
                    (server_pid,) = pids
            elif kind == "crash" and server_pid is not None and not unloaded:
                os.kill(server_pid, 9)
                await _wait_gone(server_pid)
                crashed = True
                server_pid = None  # until a turn starts it again
            elif kind == "unload":
                await client.close()
                unloaded = True
            # never more than one process of the server alive, and none once the plugin is unloaded
            alive = {pid for pid in started if _alive(pid)}
            assert len(alive) <= 1
            if unloaded:
                for pid in alive:
                    await _wait_gone(pid)
                assert not {pid for pid in started if _alive(pid)}
    finally:
        await client.close()
        cls._plugin_client = StdioClient
        cls.remember_tools(None)

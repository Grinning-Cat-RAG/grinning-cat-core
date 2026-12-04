import json
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager
from typing import Any, List, Dict
from langchain_core.documents import Document as LangChainDocument
from langchain_core.tools import StructuredTool, ToolException
from fastmcp import Client
from fastmcp.client.client import CallToolResult
from mcp.types import TextContent, Tool
from slugify import slugify

from cat.log import log
from cat.looking_glass.mad_hatter.procedures import CatProcedure, CatProcedureType
from cat.services.memory.models import DocumentRecall


DEFAULT_TIMEOUT_SECONDS = 30


class CatMcpClient(Client, CatProcedure, ABC):
    """
    Abstract base class for an MCP client with elicitation support.
    Plugin developers can extend this class to implement their own MCP protocol.

    Notes:
        Subclasses must implement the `init_args` property to define the input arguments for the MCP client (the
        arguments of `fastmcp.Client`, e.g. `["http://host:8000/mcp"]` or `{"transport": "path/to/server.py"}`).
        `name` and `description` may be declared as class attributes: by default, the class name and its docstring.

    The client of the plugin (the instance made by `@mcp_client`, one per load of the plugin) is the only one that
    connects to the server: it lists the tools at every embedding of the procedures, keeping the list for its class,
    and calls them (concurrent turns share its session, and a stdio server stays one process). The instances rebuilt
    at every turn from the procedural memory only say which tool they are. When it cannot connect (e.g. its stdio
    server died) it drops its transport, so that the next call starts the server again. The plugin closes it when it
    is unloaded or upgraded: closed, it never connects again (a turn still in flight gets "not available").
    """
    _tools: List[Tool] | None = None  # the tools of the server, as last listed (per class)
    _plugin_client: "CatMcpClient | None" = None  # the client of the plugin (per class)

    def __init__(self):
        # a server that hangs must not hold a conversation turn or the creation of an agent: given up after 30 seconds
        # (connection and each request), unless the client declares its own `timeout` / `init_timeout`
        init_args = self.init_args
        if isinstance(init_args, list):
            super().__init__(*init_args, timeout=DEFAULT_TIMEOUT_SECONDS, init_timeout=DEFAULT_TIMEOUT_SECONDS)
        else:
            super().__init__(
                **{"timeout": DEFAULT_TIMEOUT_SECONDS, "init_timeout": DEFAULT_TIMEOUT_SECONDS, **init_args}
            )

        # Initialize CatProcedure attributes, from the ones declared by the class (set as instance attributes, they do
        # not change the class)
        cls = type(self)
        self.name = slugify((getattr(cls, "name", None) or cls.__name__).strip(), separator="_")
        self.description = getattr(cls, "description", None) or (cls.__doc__ or "").strip() or "No description provided."
        self.examples = []

        self._expected_tool_name: str | None = None
        self._closed = False

    def __repr__(self) -> str:
        tools = type(self)._tools
        return f"CatMcpClient(name={self.name}, tools={', '.join([t.name for t in tools]) if tools else 'Not loaded'})"

    @asynccontextmanager
    async def _session(self):
        """A session with the server, through the client of the plugin (shared by the turns in flight)."""
        client = type(self)._plugin_client or self
        if client._closed:
            raise ToolException(f"The tools of `{self.name}` are not available: its plugin was unloaded.")
        try:
            await client.__aenter__()
        except Exception:
            # e.g. the process of a stdio server died: its transport still holds it, and every connection would fail
            await client.transport.close()
            raise
        try:
            yield client
        finally:
            await client.__aexit__(None, None, None)

    async def close(self):
        """Close the connection, and stop the process of a stdio server: for good (the plugin is unloaded)."""
        self._closed = True
        try:
            await super().close()
        except Exception as ex:
            # the session of a server that died fails on its way out: what matters is the transport, closed below
            log.debug(f"{self.name} - The session ended with an error: {ex}")
        await self.transport.close()

    @classmethod
    def remember_tools(cls, tools: List[Tool] | None):
        """The tools of the server, for every instance of the class (``None``: not listed yet)."""
        cls._tools = tools

    def source_name(self, mcp_tool: Tool) -> str:
        return f"{self.name}_{mcp_tool.name}"

    @property
    def expected_tool_name(self) -> str:
        """
        Fetches the currently expected tool name.

        Returns:
            Tool: The currently expected tool name.
        """
        return self._expected_tool_name  # type: ignore[return-value]

    @expected_tool_name.setter
    def expected_tool_name(self, expected_tool_name: str):
        self._expected_tool_name = expected_tool_name

    async def to_document_recall(self) -> List[DocumentRecall]:
        """The triggers of the tools of the server, listed again (an embedding is when the tools are aligned with the
        server). It raises when the server cannot be reached."""
        result = []
        for mcp_tool in await self.mcp_tools(refresh=True):
            triggers_map = {
                "description": [mcp_tool.description or mcp_tool.name],
            }

            result.extend([
                DocumentRecall(
                    document=LangChainDocument(
                        page_content=trigger_content,
                        metadata={
                            "obj_data": {
                                "__class__": self.__class__.__name__,
                                "__module__": self.__class__.__module__,
                                "input_params": {"tool_source": self.source_name(mcp_tool)},
                            },
                            "source": self.name,
                            "type": str(self.type),
                            "trigger_type": trigger_type,
                        },
                    ),
                )
                for trigger_type, trigger_list in triggers_map.items()
                for trigger_content in trigger_list
            ])
        return result

    @classmethod
    def reconstruct_from_params(cls, input_params: Dict) -> "CatProcedure":
        obj = cls()
        # set the expected tool name back to the original value, so that `langchainfy` can pick it up and add it to the
        # characteristics of the langchain `StructuredTool`
        obj.expected_tool_name = input_params["tool_source"]
        return obj

    async def langchainfy(self) -> StructuredTool | None:
        mcp_tool = await self._expected_tool()
        if mcp_tool is None:
            log.warning(f"{self.name} - Tool '{self.expected_tool_name}' not found in MCP tools.")
            return None

        tool_source = self.expected_tool_name
        this = self

        async def tool_caller(**kwargs):
            try:
                async with this._session() as client:
                    result = await client.call_tool(mcp_tool.name, kwargs, raise_on_error=False)
            except Exception as ex:
                log.error(f"{this.name} - Error calling tool {mcp_tool.name}: {ex}")
                raise ToolException(f"The tool `{tool_source}` is not available right now: {ex}") from ex
            if result.is_error:
                # the server may have changed the tool (e.g. its arguments): the next turns read it again
                try:
                    await this.mcp_tools(refresh=True)
                except Exception as ex:
                    log.warning(f"{this.name} - Could not list the tools again: {ex}")
                raise ToolException(_result_text(result) or f"The tool `{tool_source}` failed.")
            return _result_text(result)

        # Convert the MCP tool to a LangChain StructuredTool: its errors (of the server, of the connection, of the
        # arguments, which the server validates) go back to the LLM as error messages
        return StructuredTool.from_function(
            name=tool_source,
            description=mcp_tool.description or mcp_tool.name or "No description provided.",
            coroutine=tool_caller,
            args_schema=mcp_tool.inputSchema,
            handle_tool_error=True,
        )

    async def _expected_tool(self) -> Tool | None:
        """The tool the procedural memory refers to, among the known ones; listed again when missing (e.g. another
        node embedded a newer list of tools)."""
        for refresh in (False, True):
            for mcp_tool in await self.mcp_tools(refresh=refresh):
                if self.source_name(mcp_tool) == self.expected_tool_name:
                    return mcp_tool
        return None

    async def mcp_tools(self, refresh: bool = False) -> List[Tool]:
        """The tools of the server: the known ones, or listed again from the server when ``refresh`` (or never listed)."""
        cls = type(self)
        if refresh or cls._tools is None:
            async with self._session() as client:
                cls.remember_tools(await client.list_tools())
        return cls._tools  # type: ignore[return-value]

    @property
    def type(self) -> CatProcedureType:
        return CatProcedureType.MCP

    @property
    @abstractmethod
    def init_args(self) -> List | Dict[str, Any]:
        """
        Define the input arguments to be passed to the constructor of the MCP client

        Returns:
            List of arguments, or a dictionary identifying each name with the corresponding value
        """
        pass


def mcp_client(cls: type[CatMcpClient]) -> CatMcpClient:
    """Decorator for MCP client classes."""
    if not hasattr(cls, "name") or cls.name is None:
        cls.name = cls.__name__

    cls._plugin_client = cls()
    return cls._plugin_client


def _result_text(result: CallToolResult) -> str:
    """What the LLM reads of the result of a tool: its text (other contents, e.g. images, named by their type), or its
    structured content as JSON when it has no content."""
    parts = [c.text if isinstance(c, TextContent) else f"[{c.type} content]" for c in result.content]
    if parts:
        return "\n".join(parts)
    return json.dumps(result.structured_content) if result.structured_content is not None else ""

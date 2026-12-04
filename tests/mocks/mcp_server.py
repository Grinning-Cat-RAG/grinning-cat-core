"""An MCP server for the tests, in memory (no network, no process): a tool with arguments, one with a structured
result, one that always fails, one that answers too late."""
import asyncio

from fastmcp import FastMCP

server = FastMCP("TestServer")


@server.tool
async def add(a: int, b: int) -> int:
    return a + b


@server.tool
async def forecast(city: str) -> dict:
    return {"city": city, "sky": "clear"}


@server.tool
async def broken() -> str:
    raise ValueError("the weather service is down")


@server.tool
async def slow() -> str:
    await asyncio.sleep(5)
    return "too late"

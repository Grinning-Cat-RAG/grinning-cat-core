"""An MCP server for the tests: in memory (no network, no process), or run as a script over stdio. A tool with
arguments, one with a structured result, one that always fails, one that answers too late, one telling its process."""
import asyncio
import os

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


@server.tool
async def pid() -> int:
    return os.getpid()


@server.tool
async def wait(seconds: float) -> int:
    """Answers after ``seconds``, with the process of the server: calls in flight together."""
    await asyncio.sleep(seconds)
    return os.getpid()


if __name__ == "__main__":
    server.run()  # over stdio

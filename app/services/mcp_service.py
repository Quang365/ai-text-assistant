import sys
import json
import os
from contextlib import asynccontextmanager

from app.services.exceptions import MCPError, MCPConnectionError
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


@asynccontextmanager
async def create_mcp_session():
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server.server"],
        env=os.environ.copy(),
    )

    initialized = False

    try:
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(
                read,
                write,
                read_timeout_seconds=120.0
            ) as session:
                await session.initialize()
                initialized = True

                yield session

    except Exception as exc:
        if not initialized:
            raise MCPConnectionError(
                "Could not initialize MCP session."
            ) from exc

        raise


async def list_tools(session: ClientSession):
    try:
        result = await session.list_tools()
        return result.tools

    except Exception as exc:
        raise MCPConnectionError(
            "Could not retrieve MCP tools."
        ) from exc


async def call_tool(
    session: ClientSession,
    name: str,
    arguments: dict
):
    try:
        return await session.call_tool(
            name,
            arguments=arguments
        )

    except Exception as exc:
        raise MCPConnectionError(
            f"Could not communicate with MCP tool '{name}'."
        ) from exc


async def execute_tool(name: str, arguments: dict):
    try:
        async with create_mcp_session() as session:
            result = await call_tool(
                session,
                name,
                arguments
            )

    except Exception as exc:
        raise MCPConnectionError(
            "Could not communicate with MCP Server."
        ) from exc

    if result.is_error:
        raise MCPError(f"MCP tool '{name}' execution failed.")

    return result


async def count_words(text: str) -> dict:
    result = await execute_tool(
        "count_words",
        {"text": text}
    )

    return result.structured_content


async def summarize_text(text: str) -> dict:
    result = await execute_tool(
        "summarize_text",
        {"text": text}
    )

    return result.structured_content


async def generate_embedding(text: str) -> dict:
    result = await execute_tool(
        "generate_embedding",
        {"text": text}
    )

    if not result.content:
        raise MCPError("No content returned from MCP Server.")

    try:
        return json.loads(result.content[0].text)
    except (json.JSONDecodeError, AttributeError, IndexError) as exc:
        raise MCPError("Invalid response from MCP Server.") from exc
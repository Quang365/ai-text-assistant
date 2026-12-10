import sys
import json
import os
from pathlib import Path
from contextlib import asynccontextmanager

from app.services.exceptions import MCPError, MCPConnectionError
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER_SCRIPT = Path(__file__).resolve().parents[2] / "mcp_server" / "server.py"

async def count_words(text: str) -> dict:
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_SCRIPT)],
        env=os.environ.copy(),
    )

    try:
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(
                read,
                write,
                read_timeout_seconds=120.0
            ) as session:

                await session.initialize()

                result = await session.call_tool(
                    "count_words",
                    arguments={"text": text},
                )

                if result.is_error:
                    raise MCPError("MCP count tool execution failed")

                return result.structured_content
    except MCPError:
        raise
    except Exception as exc:
        raise MCPConnectionError(
            "Could not communicate with MCP Server."
        ) from exc

async def summarize_text(text: str) -> dict:
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_SCRIPT)],
        env=os.environ.copy(),
    )

    try:
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(
                read,
                write,
                read_timeout_seconds=120.0
            ) as session:

                await session.initialize()

                result = await session.call_tool(
                    "summarize_text",
                    arguments={"text":text},
                )

                if result.is_error:
                    raise MCPError("MCP summarize tool execution failed")

                return result.structured_content
    except MCPError:
        raise
    except Exception as exc:
        raise MCPConnectionError(
            "Could not communicate with MCP Server."
        ) from exc

async def generate_embedding(text: str):
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_SCRIPT)],
        env=os.environ.copy(),
    )

    try:
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(
                read,
                write,
                read_timeout_seconds=120.0
            ) as session:
                await session.initialize()

                result = await session.call_tool(
                    "generate_embedding",
                    arguments={"text": text},
                )

                if result.is_error:
                    raise MCPError("Embedding generation failed.")

                if not result.content:
                    raise MCPError("No content returned from MCP Server.")

                try:
                    data = json.loads(result.content[0].text)
                except (json.JSONDecodeError, AttributeError, IndexError) as exc:
                    raise MCPError("Invalid response from MCP Server.") from exc

                return data

    except MCPError:
        raise
    except Exception as exc:
        raise MCPConnectionError(
            "Could not communicate with MCP Server."
        ) from exc

@asynccontextmanager
async def create_mcp_session():
    server_params = StdioServerParameters(
                    command=sys.executable,
                    args=[str(SERVER_SCRIPT)],
                    env=os.environ.copy(),
                )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(
            read,
            write,
            read_timeout_seconds=120.0
        ) as session:
            await session.initialize()

            yield session

async def list_tools(session: ClientSession):
    result = await session.list_tools()

    return result.tools

async def call_tool(
    session: ClientSession,
    name: str,
    arguments: dict
):
    return await session.call_tool(
        name,
        arguments=arguments
    )


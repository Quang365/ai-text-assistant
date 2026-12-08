import asyncio
import sys
import json
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER_SCRIPT = Path(__file__).resolve().parents[2] / "mcp_server" / "server.py"

async def count_words(text: str) -> dict:
    server_params = StdioServerParameters(
        command="python",
        args=["mcp_server/server.py"],
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:

            await session.initialize()

            result = await session.call_tool(
                "count_words",
                arguments={"text": text},
            )

            if result.is_error:
                raise RuntimeError("MCP count tool execution failed")

            return result.structured_content

async def summarize_text(text: str) -> dict:
    server_params = StdioServerParameters(
        command="python",
        args=["mcp_server/server.py"],
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:

            await session.initialize()

            result = await session.call_tool(
                "summarize_text",
                arguments={"text":text},
            )

            if result.is_error:
                raise RuntimeError("MCP summarize tool execution failed")

            return result.structured_content

async def generate_embedding(text: str):
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_SCRIPT)],
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            result = await session.call_tool(
                "generate_embedding",
                arguments={"text": text},
            )

            if result.is_error:
                raise RuntimeError("Embedding generation failed.")

            if not result.content:
                raise RuntimeError("No content returned from MCP Server.")

            data = json.loads(result.content[0].text)

            return data
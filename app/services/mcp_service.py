import asyncio

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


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
                raise RuntimeError("MCP tool execution failed")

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
                raise RuntimeError("MCP tool execution failed")

            return result.structured_content

import sys
import json
import os

from contextlib import asynccontextmanager, AsyncExitStack
from dotenv import load_dotenv

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import Tool, CallToolResult

from app.services.exceptions import MCPError, MCPConnectionError


load_dotenv()

MCP_TOOLBOX_URL = os.getenv(
    "MCP_TOOLBOX_URL",
    "http://localhost:5000/mcp/banking-tools"
)

MCP_TEXT_TO_SQL_URL = os.getenv(
    "MCP_TEXT_TO_SQL_URL",
    "http://localhost:5000/mcp/text-to-sql-tools"
)

@asynccontextmanager
async def create_text_to_sql_sessions():
    async with create_http_mcp_session(
        MCP_TEXT_TO_SQL_URL
    ) as session:
        yield {
            "text_to_sql": session
        }

@asynccontextmanager
async def create_mcp_session():
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server.server"],
        env=os.environ.copy()
    )

    body_error = None

    try:
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(
                read,
                write,
                read_timeout_seconds=120.0
            ) as session:

                await session.initialize()

                try:
                    yield session
                except Exception as exc:
                    body_error = exc

    except Exception as exc:
        raise MCPConnectionError(
            "Could not communicate with Python MCP Server."
        ) from exc

    if body_error is not None:
        raise body_error

@asynccontextmanager
async def create_http_mcp_session(url: str):
    body_error = None

    try:
        async with streamable_http_client(url) as (read, write):
            async with ClientSession(
                read,
                write,
                read_timeout_seconds=120.0
            ) as session:

                await session.initialize()

                try:
                    yield session
                except Exception as exc:
                    body_error = exc

    except Exception as exc:
        raise MCPConnectionError(
            f"Could not communicate with MCP Server at {url}."
        ) from exc

    if body_error is not None:
        raise body_error

@asynccontextmanager
async def create_multi_mcp_sessions():
    async with AsyncExitStack() as stack:
        sessions = {}

        sessions["python"] = await stack.enter_async_context(
            create_mcp_session()
        )

        sessions["banking"] = await stack.enter_async_context(
            create_http_mcp_session(MCP_TOOLBOX_URL)
        )

        yield sessions

@asynccontextmanager
async def create_schema_linking_sessions():
    """
    Create MCP sessions for the schema-aware
    Text-to-SQL agent.

    Python MCP provides custom schema tools.
    Google MCP Toolbox provides SQL execution.
    """

    async with create_mcp_session() as python_session:
        async with create_text_to_sql_sessions() as sql_sessions:
            yield {
                "python": python_session,
                **sql_sessions,
            }

async def discover_tools(
    sessions: dict[str, ClientSession]
) -> tuple[list[Tool], dict[str, str]]:

    all_tools = []
    tool_registry = {}

    for server_name, session in sessions.items():
        tools = await list_tools(session)

        for tool in tools:
            if tool.name in tool_registry:
                raise MCPError(
                    f"Duplicate MCP tool name: '{tool.name}'."
                )

            all_tools.append(tool)
            tool_registry[tool.name] = server_name

    return all_tools, tool_registry

async def route_tool_call(
    sessions: dict[str, ClientSession],
    tool_registry: dict[str, str],
    name: str,
    arguments: dict
):
    server_name = tool_registry.get(name)

    if server_name is None:
        raise MCPError(
            f"Unknown MCP tool: '{name}'."
        )

    session = sessions.get(server_name)

    if session is None:
        raise MCPConnectionError(
            f"MCP session '{server_name}' is unavailable."
        )

    return await call_tool(
        session,
        name,
        arguments
    )


def normalize_tool_result(result: CallToolResult):
    if result.structured_content is not None:
        return result.structured_content

    records = []

    for item in result.content:
        if item.type == "text":
            try:
                records.append(json.loads(item.text))

            except json.JSONDecodeError:
                records.append(item.text)

        else:
            records.append(
                item.model_dump(exclude_none=True)
            )

    if len(records) == 1:
        return records[0]

    return records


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
    async with create_mcp_session() as session:
        result = await call_tool(session, name, arguments)

    if result.is_error:
        raise MCPError(
            f"MCP tool '{name}' execution failed."
        )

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
        raise MCPError(
            "No content returned from MCP Server."
        )

    try:
        return json.loads(result.content[0].text)

    except (json.JSONDecodeError, AttributeError, IndexError) as exc:
        raise MCPError(
            "Invalid response from MCP Server."
        ) from exc

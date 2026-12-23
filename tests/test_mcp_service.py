import json
import pytest

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from app.services.exceptions import (
    MCPError,
    MCPConnectionError,
    AgentError,
)
from app.services.mcp_service import (
    create_mcp_session,
    create_http_mcp_session,
    create_multi_mcp_sessions,
    discover_tools,
    route_tool_call,
    normalize_tool_result,
    list_tools,
    call_tool,
    count_words,
    summarize_text,
    generate_embedding,
)
from shared.openrouter import LLMError


@pytest.fixture
def mock_mcp(monkeypatch):
    session = AsyncMock()
    session.initialize.return_value = None

    session_context = MagicMock()
    session_context.__aenter__ = AsyncMock(
        return_value=session
    )
    session_context.__aexit__ = AsyncMock(
        return_value=False
    )

    stdio_context = MagicMock()
    stdio_context.__aenter__ = AsyncMock(
        return_value=(MagicMock(), MagicMock())
    )
    stdio_context.__aexit__ = AsyncMock(
        return_value=False
    )

    monkeypatch.setattr(
        "app.services.mcp_service.stdio_client",
        MagicMock(return_value=stdio_context)
    )

    monkeypatch.setattr(
        "app.services.mcp_service.ClientSession",
        MagicMock(return_value=session_context)
    )

    return session


def make_result(data=None, content=None, is_error=False):
    result = MagicMock()
    result.is_error = is_error
    result.structured_content = data
    result.content = content if content is not None else []

    return result


# ==================================================
# Legacy tool tests
# ==================================================

@pytest.mark.asyncio
async def test_count_words_success(mock_mcp):
    expected = {"word_count": 4}

    mock_mcp.call_tool.return_value = make_result(
        data=expected
    )

    result = await count_words("Hello world from AI")

    assert result == expected

    mock_mcp.initialize.assert_awaited_once()
    mock_mcp.call_tool.assert_awaited_once_with(
        "count_words",
        arguments={"text": "Hello world from AI"}
    )


@pytest.mark.asyncio
async def test_summarize_text_success(mock_mcp):
    expected = "This is a sample summary."

    mock_mcp.call_tool.return_value = make_result(
        data=expected
    )

    result = await summarize_text("A long text to summarize")

    assert result == expected

    mock_mcp.call_tool.assert_awaited_once_with(
        "summarize_text",
        arguments={"text": "A long text to summarize"}
    )


@pytest.mark.asyncio
async def test_generate_embedding_success(mock_mcp):
    expected = {
        "model": "test-model",
        "dimensions": 3,
        "embedding": [0.1, 0.2, 0.3]
    }

    mock_mcp.call_tool.return_value = make_result(
        content=[MagicMock(text=json.dumps(expected))]
    )

    result = await generate_embedding("Hello AI")

    assert result == expected

    mock_mcp.call_tool.assert_awaited_once_with(
        "generate_embedding",
        arguments={"text": "Hello AI"}
    )


@pytest.mark.asyncio
async def test_count_words_tool_error(mock_mcp):
    mock_mcp.call_tool.return_value = make_result(
        is_error=True
    )

    with pytest.raises(MCPError):
        await count_words("Hello world")


@pytest.mark.asyncio
async def test_count_words_connection_error(
    monkeypatch
):
    stdio_context = MagicMock()
    stdio_context.__aenter__ = AsyncMock(
        side_effect=Exception("Connection failed")
    )

    monkeypatch.setattr(
        "app.services.mcp_service.stdio_client",
        MagicMock(return_value=stdio_context)
    )

    with pytest.raises(MCPConnectionError):
        await count_words("Hello world")


@pytest.mark.asyncio
async def test_generate_embedding_empty_response(mock_mcp):
    mock_mcp.call_tool.return_value = make_result()

    with pytest.raises(MCPError):
        await generate_embedding("Hello AI")


@pytest.mark.asyncio
async def test_generate_embedding_invalid_json(mock_mcp):
    mock_mcp.call_tool.return_value = make_result(
        content=[MagicMock(text="invalid json")]
    )

    with pytest.raises(MCPError):
        await generate_embedding("Hello AI")


# ==================================================
# Dynamic MCP tests
# ==================================================

@pytest.mark.asyncio
async def test_list_tools(mock_mcp):
    tools = [
        MagicMock(name="count_words"),
        MagicMock(name="get_weather")
    ]

    mock_mcp.list_tools.return_value = MagicMock(
        tools=tools
    )

    result = await list_tools(mock_mcp)

    assert result == tools
    mock_mcp.list_tools.assert_awaited_once()


@pytest.mark.asyncio
async def test_call_tool(mock_mcp):
    expected = make_result(
        data={"word_count": 2}
    )

    mock_mcp.call_tool.return_value = expected

    result = await call_tool(
        mock_mcp,
        "count_words",
        {"text": "Hello world"}
    )

    assert result is expected

    mock_mcp.call_tool.assert_awaited_once_with(
        "count_words",
        arguments={"text": "Hello world"}
    )


@pytest.mark.asyncio
async def test_call_tool_returns_tool_error(mock_mcp):
    expected = make_result(is_error=True)
    mock_mcp.call_tool.return_value = expected

    result = await call_tool(
        mock_mcp,
        "get_weather",
        {"city": "Unknown city"}
    )

    assert result is expected
    assert result.is_error is True


@pytest.mark.asyncio
async def test_list_tools_connection_error(mock_mcp):
    mock_mcp.list_tools.side_effect = Exception(
        "Connection lost"
    )

    with pytest.raises(MCPConnectionError):
        await list_tools(mock_mcp)


@pytest.mark.asyncio
async def test_call_tool_connection_error(mock_mcp):
    mock_mcp.call_tool.side_effect = Exception(
        "Connection lost"
    )

    with pytest.raises(MCPConnectionError):
        await call_tool(
            mock_mcp,
            "count_words",
            {"text": "Hello world"}
        )


# ==================================================
# Session management tests
# ==================================================

@pytest.mark.asyncio
async def test_create_mcp_session(mock_mcp):
    async with create_mcp_session() as session:
        assert session is mock_mcp

    mock_mcp.initialize.assert_awaited_once()


@pytest.mark.asyncio
async def test_session_initialization_failure(mock_mcp):
    mock_mcp.initialize.side_effect = Exception(
        "Initialization failed"
    )

    with pytest.raises(MCPConnectionError):
        async with create_mcp_session():
            pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exception_class",
    [LLMError, AgentError, MCPConnectionError]
)
async def test_session_exception_propagation(
    mock_mcp,
    exception_class
):
    error = exception_class("Test error")

    with pytest.raises(exception_class) as exc_info:
        async with create_mcp_session():
            raise error

    assert exc_info.value is error

# ==================================================
# HTTP MCP session tests
# ==================================================

@pytest.fixture
def mock_http_mcp(monkeypatch):
    session = AsyncMock()

    session_context = MagicMock()
    session_context.__aenter__ = AsyncMock(
        return_value=session
    )
    session_context.__aexit__ = AsyncMock(
        return_value=False
    )

    http_context = MagicMock()
    http_context.__aenter__ = AsyncMock(
        return_value=(MagicMock(), MagicMock())
    )
    http_context.__aexit__ = AsyncMock(
        return_value=False
    )

    mock_http_client = MagicMock(
        return_value=http_context
    )

    monkeypatch.setattr(
        "app.services.mcp_service.streamable_http_client",
        mock_http_client
    )

    monkeypatch.setattr(
        "app.services.mcp_service.ClientSession",
        MagicMock(return_value=session_context)
    )

    return session, session_context, http_context, mock_http_client

@pytest.mark.asyncio
async def test_create_http_mcp_session(mock_http_mcp):
    session, session_context, http_context, mock_client = (
        mock_http_mcp
    )

    url = "http://localhost:5000/mcp/banking-tools"

    async with create_http_mcp_session(url) as result:
        assert result is session

    mock_client.assert_called_once_with(url)
    session.initialize.assert_awaited_once()

    session_context.__aexit__.assert_awaited_once()
    http_context.__aexit__.assert_awaited_once()

@pytest.mark.asyncio
async def test_http_connection_failure(mock_http_mcp):
    _, _, http_context, _ = mock_http_mcp

    http_context.__aenter__.side_effect = ConnectionError(
        "Connection failed"
    )

    with pytest.raises(MCPConnectionError):
        async with create_http_mcp_session("http://test/mcp"):
            pass

@pytest.mark.asyncio
async def test_http_initialization_failure(mock_http_mcp):
    session, session_context, http_context, _ = mock_http_mcp

    session.initialize.side_effect = RuntimeError(
        "Initialization failed"
    )

    with pytest.raises(MCPConnectionError):
        async with create_http_mcp_session("http://test/mcp"):
            pass

    session_context.__aexit__.assert_awaited_once()
    http_context.__aexit__.assert_awaited_once()

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exception_class",
    [LLMError, AgentError, MCPError, MCPConnectionError]
)
async def test_http_session_exception_propagation(
    mock_http_mcp,
    exception_class
):
    _, session_context, http_context, _ = mock_http_mcp

    error = exception_class("Test error")

    with pytest.raises(exception_class) as exc_info:
        async with create_http_mcp_session("http://test/mcp"):
            raise error

    assert exc_info.value is error

    session_context.__aexit__.assert_awaited_once()
    http_context.__aexit__.assert_awaited_once()

# ==================================================
# Multi-MCP session tests
# ==================================================

@pytest.fixture
def mock_multi_mcp(monkeypatch):
    python_session = MagicMock()
    banking_session = MagicMock()

    python_context = MagicMock()
    python_context.__aenter__ = AsyncMock(
        return_value=python_session
    )
    python_context.__aexit__ = AsyncMock(
        return_value=False
    )

    banking_context = MagicMock()
    banking_context.__aenter__ = AsyncMock(
        return_value=banking_session
    )
    banking_context.__aexit__ = AsyncMock(
        return_value=False
    )

    monkeypatch.setattr(
        "app.services.mcp_service.create_mcp_session",
        MagicMock(return_value=python_context)
    )

    monkeypatch.setattr(
        "app.services.mcp_service.create_http_mcp_session",
        MagicMock(return_value=banking_context)
    )

    return (
        python_session,
        banking_session,
        python_context,
        banking_context
    )

@pytest.mark.asyncio
async def test_create_multi_mcp_sessions(mock_multi_mcp):
    (
        python_session,
        banking_session,
        python_context,
        banking_context
    ) = mock_multi_mcp

    async with create_multi_mcp_sessions() as sessions:
        assert sessions == {
            "python": python_session,
            "banking": banking_session
        }

    python_context.__aenter__.assert_awaited_once()
    banking_context.__aenter__.assert_awaited_once()

    python_context.__aexit__.assert_awaited_once()
    banking_context.__aexit__.assert_awaited_once()

@pytest.mark.asyncio
async def test_multi_mcp_partial_connection_failure(
    mock_multi_mcp
):
    _, _, python_context, banking_context = mock_multi_mcp

    banking_context.__aenter__.side_effect = (
        MCPConnectionError("Toolbox connection failed")
    )

    with pytest.raises(
        MCPConnectionError,
        match="Toolbox connection failed"
    ):
        async with create_multi_mcp_sessions():
            pass

    python_context.__aexit__.assert_awaited_once()
    banking_context.__aexit__.assert_not_awaited()

@pytest.mark.asyncio
async def test_multi_mcp_exception_cleanup(mock_multi_mcp):
    _, _, python_context, banking_context = mock_multi_mcp

    error = AgentError("Agent execution failed")

    with pytest.raises(AgentError) as exc_info:
        async with create_multi_mcp_sessions():
            raise error

    assert exc_info.value is error

    python_context.__aexit__.assert_awaited_once()
    banking_context.__aexit__.assert_awaited_once()

# ==================================================
# Tool discovery tests
# ==================================================

@pytest.mark.asyncio
async def test_discover_tools():
    python_tool = SimpleNamespace(name="count_words")
    banking_tool = SimpleNamespace(name="search_customers")

    python_session = AsyncMock()
    banking_session = AsyncMock()

    python_session.list_tools.return_value = SimpleNamespace(
        tools=[python_tool]
    )

    banking_session.list_tools.return_value = SimpleNamespace(
        tools=[banking_tool]
    )

    sessions = {
        "python": python_session,
        "banking": banking_session
    }

    tools, registry = await discover_tools(sessions)

    assert tools == [python_tool, banking_tool]

    assert registry == {
        "count_words": "python",
        "search_customers": "banking"
    }

    python_session.list_tools.assert_awaited_once()
    banking_session.list_tools.assert_awaited_once()

@pytest.mark.asyncio
async def test_discover_tools_duplicate_name():
    python_session = AsyncMock()
    banking_session = AsyncMock()

    python_session.list_tools.return_value = SimpleNamespace(
        tools=[SimpleNamespace(name="count_words")]
    )

    banking_session.list_tools.return_value = SimpleNamespace(
        tools=[SimpleNamespace(name="count_words")]
    )

    sessions = {
        "python": python_session,
        "banking": banking_session
    }

    with pytest.raises(MCPError, match="Duplicate MCP tool name"):
        await discover_tools(sessions)

@pytest.mark.asyncio
async def test_discover_tools_empty():
    session = AsyncMock()

    session.list_tools.return_value = SimpleNamespace(
        tools=[]
    )

    tools, registry = await discover_tools({
        "python": session
    })

    assert tools == []
    assert registry == {}

# ==================================================
# Tool routing tests
# ==================================================

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server_name, tool_name, arguments",
    [
        (
            "python",
            "count_words",
            {"text": "Hello world"}
        ),
        (
            "banking",
            "search_customers",
            {"customer_name": "Customer 12"}
        )
    ]
)
async def test_route_tool_call(
    server_name,
    tool_name,
    arguments
):
    sessions = {
        "python": AsyncMock(),
        "banking": AsyncMock()
    }

    registry = {
        "count_words": "python",
        "search_customers": "banking"
    }

    expected = make_result(data={"status": "success"})

    sessions[server_name].call_tool.return_value = expected

    result = await route_tool_call(
        sessions,
        registry,
        tool_name,
        arguments
    )

    assert result is expected

    sessions[server_name].call_tool.assert_awaited_once_with(
        tool_name,
        arguments=arguments
    )

    for name, session in sessions.items():
        if name != server_name:
            session.call_tool.assert_not_awaited()

@pytest.mark.asyncio
async def test_route_unknown_tool():
    sessions = {
        "python": AsyncMock()
    }

    registry = {
        "count_words": "python"
    }

    with pytest.raises(MCPError, match="Unknown MCP tool"):
        await route_tool_call(
            sessions,
            registry,
            "unknown_tool",
            {}
        )

    sessions["python"].call_tool.assert_not_awaited()

@pytest.mark.asyncio
async def test_route_missing_session():
    sessions = {
        "python": AsyncMock()
    }

    registry = {
        "search_customers": "banking"
    }

    with pytest.raises(MCPConnectionError, match="unavailable"):
        await route_tool_call(
            sessions,
            registry,
            "search_customers",
            {"customer_name": "Customer 12"}
        )

    sessions["python"].call_tool.assert_not_awaited()

# ==================================================
# Tool result normalization tests
# ==================================================

def test_normalize_structured_content():
    result = make_result(
        data={"word_count": 5},
        content=[
            SimpleNamespace(
                type="text",
                text='{"word_count": 99}'
            )
        ]
    )

    assert normalize_tool_result(result) == {
        "word_count": 5
    }

def test_normalize_single_json_record():
    result = make_result(
        content=[
            SimpleNamespace(
                type="text",
                text='{"customer_id": 12}'
            )
        ]
    )

    assert normalize_tool_result(result) == {
        "customer_id": 12
    }

def test_normalize_multiple_json_records():
    result = make_result(
        content=[
            SimpleNamespace(
                type="text",
                text='{"customer_id": 12}'
            ),
            SimpleNamespace(
                type="text",
                text='{"customer_id": 121}'
            )
        ]
    )

    assert normalize_tool_result(result) == [
        {"customer_id": 12},
        {"customer_id": 121}
    ]

def test_normalize_plain_text():
    result = make_result(
        content=[
            SimpleNamespace(
                type="text",
                text="No records found."
            )
        ]
    )

    assert normalize_tool_result(result) == (
        "No records found."
    )

def test_normalize_empty_content():
    result = make_result()

    assert normalize_tool_result(result) == []

def test_normalize_non_text_content():
    item = MagicMock()
    item.type = "image"

    item.model_dump.return_value = {
        "type": "image",
        "data": "sample-data",
        "mime_type": "image/png"
    }

    result = make_result(content=[item])

    assert normalize_tool_result(result) == {
        "type": "image",
        "data": "sample-data",
        "mime_type": "image/png"
    }

    item.model_dump.assert_called_once_with(
        exclude_none=True
    )
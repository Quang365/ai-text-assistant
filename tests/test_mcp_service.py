import json
import pytest

from unittest.mock import AsyncMock, MagicMock

from app.services.exceptions import (
    MCPError,
    MCPConnectionError,
    AgentError,
)
from app.services.mcp_service import (
    create_mcp_session,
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
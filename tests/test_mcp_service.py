
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.services.exceptions import MCPError, MCPConnectionError
from app.services.mcp_service import count_words, summarize_text, generate_embedding

@pytest.mark.asyncio
async def test_count_words_success():
    expected = {"word_count": 4}

    # Mock MCP tool result
    mock_result = MagicMock()
    mock_result.is_error = False
    mock_result.structured_content = expected

    # Mock MCP session
    mock_session = AsyncMock()
    mock_session.initialize.return_value = None
    mock_session.call_tool.return_value = mock_result

    # Mock ClientSession context manager
    mock_session_context = MagicMock()
    mock_session_context.__aenter__ = AsyncMock(
        return_value=mock_session
    )
    mock_session_context.__aexit__ = AsyncMock(
        return_value=False
    )

    # Mock stdio_client context manager
    mock_stdio = MagicMock()
    mock_stdio.__aenter__ = AsyncMock(
        return_value=(MagicMock(), MagicMock())
    )
    mock_stdio.__aexit__ = AsyncMock(
        return_value=False
    )

    with patch(
        "app.services.mcp_service.stdio_client",
        return_value=mock_stdio
    ), patch(
        "app.services.mcp_service.ClientSession",
        return_value=mock_session_context
    ):
        result = await count_words("Hello world from AI")

    assert result == expected

    mock_session.initialize.assert_awaited_once()
    mock_session.call_tool.assert_awaited_once_with(
        "count_words",
        arguments={"text": "Hello world from AI"}
    )


@pytest.mark.asyncio
async def test_summarize_text_success():
    expected = "This is a sample summary."

    mock_result = MagicMock()
    mock_result.is_error = False
    mock_result.structured_content = expected

    mock_session = AsyncMock()
    mock_session.initialize.return_value = None
    mock_session.call_tool.return_value = mock_result

    mock_session_context = MagicMock()
    mock_session_context.__aenter__ = AsyncMock(
        return_value=mock_session
    )
    mock_session_context.__aexit__ = AsyncMock(
        return_value=False
    )

    mock_stdio = MagicMock()
    mock_stdio.__aenter__ = AsyncMock(
        return_value=(MagicMock(), MagicMock())
    )
    mock_stdio.__aexit__ = AsyncMock(
        return_value=False
    )

    with patch(
        "app.services.mcp_service.stdio_client",
        return_value=mock_stdio
    ), patch(
        "app.services.mcp_service.ClientSession",
        return_value=mock_session_context
    ):
        result = await summarize_text("A long text to summarize")

    assert result == expected
    mock_session.call_tool.assert_awaited_once_with(
        "summarize_text",
        arguments={"text": "A long text to summarize"}
    )


@pytest.mark.asyncio
async def test_generate_embedding_success():
    import json

    expected = {
        "model": "test-model",
        "dimensions": 3,
        "embedding": [0.1, 0.2, 0.3]
    }

    mock_result = MagicMock()
    mock_result.is_error = False
    mock_result.content = [
        MagicMock(text=json.dumps(expected))
    ]

    mock_session = AsyncMock()
    mock_session.initialize.return_value = None
    mock_session.call_tool.return_value = mock_result

    mock_session_context = MagicMock()
    mock_session_context.__aenter__ = AsyncMock(
        return_value=mock_session
    )
    mock_session_context.__aexit__ = AsyncMock(
        return_value=False
    )

    mock_stdio = MagicMock()
    mock_stdio.__aenter__ = AsyncMock(
        return_value=(MagicMock(), MagicMock())
    )
    mock_stdio.__aexit__ = AsyncMock(
        return_value=False
    )

    with patch(
        "app.services.mcp_service.stdio_client",
        return_value=mock_stdio
    ), patch(
        "app.services.mcp_service.ClientSession",
        return_value=mock_session_context
    ):
        result = await generate_embedding("Hello AI")

    assert result == expected
    mock_session.call_tool.assert_awaited_once_with(
        "generate_embedding",
        arguments={"text": "Hello AI"}
    )


@pytest.mark.asyncio
async def test_count_words_tool_error():
    mock_result = MagicMock()
    mock_result.is_error = True

    mock_session = AsyncMock()
    mock_session.initialize.return_value = None
    mock_session.call_tool.return_value = mock_result

    mock_session_context = MagicMock()
    mock_session_context.__aenter__ = AsyncMock(
        return_value=mock_session
    )
    mock_session_context.__aexit__ = AsyncMock(
        return_value=False
    )

    mock_stdio = MagicMock()
    mock_stdio.__aenter__ = AsyncMock(
        return_value=(MagicMock(), MagicMock())
    )
    mock_stdio.__aexit__ = AsyncMock(
        return_value=False
    )

    with patch(
        "app.services.mcp_service.stdio_client",
        return_value=mock_stdio
    ), patch(
        "app.services.mcp_service.ClientSession",
        return_value=mock_session_context
    ):
        with pytest.raises(MCPError):
            await count_words("Hello world")


@pytest.mark.asyncio
async def test_count_words_connection_error():
    mock_stdio = MagicMock()
    mock_stdio.__aenter__ = AsyncMock(
        side_effect=Exception("Connection failed")
    )
    mock_stdio.__aexit__ = AsyncMock(
        return_value=False
    )

    with patch(
        "app.services.mcp_service.stdio_client",
        return_value=mock_stdio
    ):
        with pytest.raises(MCPConnectionError):
            await count_words("Hello world")


@pytest.mark.asyncio
async def test_generate_embedding_empty_response():
    mock_result = MagicMock()
    mock_result.is_error = False
    mock_result.content = []

    mock_session = AsyncMock()
    mock_session.initialize.return_value = None
    mock_session.call_tool.return_value = mock_result

    mock_session_context = MagicMock()
    mock_session_context.__aenter__ = AsyncMock(
        return_value=mock_session
    )
    mock_session_context.__aexit__ = AsyncMock(
        return_value=False
    )

    mock_stdio = MagicMock()
    mock_stdio.__aenter__ = AsyncMock(
        return_value=(MagicMock(), MagicMock())
    )
    mock_stdio.__aexit__ = AsyncMock(
        return_value=False
    )

    with patch(
        "app.services.mcp_service.stdio_client",
        return_value=mock_stdio
    ), patch(
        "app.services.mcp_service.ClientSession",
        return_value=mock_session_context
    ):
        with pytest.raises(MCPError):
            await generate_embedding("Hello AI")


@pytest.mark.asyncio
async def test_generate_embedding_invalid_json():
    mock_result = MagicMock()
    mock_result.is_error = False
    mock_result.content = [
        MagicMock(text="invalid json")
    ]

    mock_session = AsyncMock()
    mock_session.initialize.return_value = None
    mock_session.call_tool.return_value = mock_result

    mock_session_context = MagicMock()
    mock_session_context.__aenter__ = AsyncMock(
        return_value=mock_session
    )
    mock_session_context.__aexit__ = AsyncMock(
        return_value=False
    )

    mock_stdio = MagicMock()
    mock_stdio.__aenter__ = AsyncMock(
        return_value=(MagicMock(), MagicMock())
    )
    mock_stdio.__aexit__ = AsyncMock(
        return_value=False
    )

    with patch(
        "app.services.mcp_service.stdio_client",
        return_value=mock_stdio
    ), patch(
        "app.services.mcp_service.ClientSession",
        return_value=mock_session_context
    ):
        with pytest.raises(MCPError):
            await generate_embedding("Hello AI")

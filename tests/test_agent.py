import json
import pytest

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, call

from app.services.agent_service import (
    run_agent,
    format_tool_result,
    MAX_ITERATIONS,
)
from app.services.exceptions import (
    AgentError,
    MCPError,
    MCPConnectionError,
)
from shared.openrouter import LLMError


# ==================================================
# Fixtures and helpers
# ==================================================

@pytest.fixture
def mock_agent(monkeypatch):
    sessions = {
        "python": MagicMock(),
        "banking": MagicMock()
    }

    @asynccontextmanager
    async def mock_sessions():
        yield sessions

    tool = MagicMock()
    tool.name = "count_words"
    tool.description = "Count words in text"
    tool.input_schema = {
        "type": "object",
        "properties": {
            "text": {"type": "string"}
        },
        "required": ["text"]
    }

    tool_registry = {
        "count_words": "python"
    }

    mock_discover_tools = AsyncMock(
        return_value=([tool], tool_registry)
    )

    mock_route_tool_call = AsyncMock()
    mock_chat = AsyncMock()

    monkeypatch.setattr(
        "app.services.agent_service.create_multi_mcp_sessions",
        mock_sessions
    )
    monkeypatch.setattr(
        "app.services.agent_service.discover_tools",
        mock_discover_tools
    )
    monkeypatch.setattr(
        "app.services.agent_service.route_tool_call",
        mock_route_tool_call
    )
    monkeypatch.setattr(
        "app.services.agent_service.chat_completion",
        mock_chat
    )

    return sessions, mock_chat, mock_route_tool_call


def make_message(content=None, tool_calls=None):
    message = MagicMock()
    message.content = content
    message.tool_calls = tool_calls

    message.model_dump.return_value = {
        "role": "assistant",
        "content": content
    }

    return message


def make_tool_call(
    name="count_words",
    arguments='{"text": "Hello world"}',
    call_id="call_1"
):
    tool_call = MagicMock()
    tool_call.id = call_id
    tool_call.function.name = name
    tool_call.function.arguments = arguments

    return tool_call


def make_tool_result(data, is_error=False):
    result = MagicMock()
    result.is_error = is_error
    result.structured_content = data
    result.model_dump_json.return_value = json.dumps(data)

    return result


# ==================================================
# Agent Service tests
# ==================================================

@pytest.mark.asyncio
async def test_agent_without_tools(mock_agent):
    _, mock_chat, mock_route_tool_call = mock_agent

    mock_chat.return_value = make_message(
        content="Hello! How can I help?"
    )

    response = await run_agent("Hello")

    assert response == "Hello! How can I help?"
    mock_chat.assert_awaited_once()
    mock_route_tool_call.assert_not_awaited()


@pytest.mark.asyncio
async def test_agent_single_tool(mock_agent):
    sessions, mock_chat, mock_route_tool_call = mock_agent

    mock_chat.side_effect = [
        make_message(tool_calls=[make_tool_call()]),
        make_message(content="The text contains 2 words.")
    ]

    mock_route_tool_call.return_value = make_tool_result(
        {"word_count": 2}
    )

    response = await run_agent("Count words in Hello world")

    assert response == "The text contains 2 words."
    assert mock_chat.await_count == 2

    mock_route_tool_call.assert_awaited_once_with(
        sessions,
        {"count_words": "python"},
        "count_words",
        {"text": "Hello world"}
    )

    messages = mock_chat.await_args.args[0]

    assert messages[-1]["role"] == "tool"
    assert messages[-1]["tool_call_id"] == "call_1"
    assert json.loads(messages[-1]["content"]) == {
        "word_count": 2
    }


@pytest.mark.asyncio
async def test_agent_multiple_tools(mock_agent):
    sessions, mock_chat, mock_route_tool_call = mock_agent

    mock_chat.side_effect = [
        make_message(tool_calls=[
            make_tool_call(
                arguments='{"text": "Hello world"}',
                call_id="call_1"
            ),
            make_tool_call(
                arguments='{"text": "I love Python"}',
                call_id="call_2"
            )
        ]),
        make_message(content="The total is 5 words.")
    ]

    mock_route_tool_call.side_effect = [
        make_tool_result({"word_count": 2}),
        make_tool_result({"word_count": 3})
    ]

    response = await run_agent("Count both sentences")

    assert response == "The total is 5 words."
    assert mock_route_tool_call.await_count == 2

    tool_registry = {
        "count_words": "python"
    }

    mock_route_tool_call.assert_has_awaits([
        call(
            sessions,
            tool_registry,
            "count_words",
            {"text": "Hello world"}
        ),
        call(
            sessions,
            tool_registry,
            "count_words",
            {"text": "I love Python"}
        )
    ])

    messages = mock_chat.await_args.args[0]

    assert messages[-2]["tool_call_id"] == "call_1"
    assert messages[-1]["tool_call_id"] == "call_2"


@pytest.mark.asyncio
async def test_agent_unknown_tool(mock_agent):
    _, mock_chat, mock_route_tool_call = mock_agent

    mock_chat.side_effect = [
        make_message(tool_calls=[
            make_tool_call(name="unknown_tool")
        ]),
        make_message(content="The tool is unavailable.")
    ]

    response = await run_agent("Use an unknown tool")

    assert response == "The tool is unavailable."
    mock_route_tool_call.assert_not_awaited()

    messages = mock_chat.await_args.args[0]

    assert "Unknown tool" in messages[-1]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    ["invalid json", "[]", "null"]
)
async def test_agent_invalid_arguments(
    mock_agent,
    arguments
):
    _, mock_chat, mock_route_tool_call = mock_agent

    mock_chat.side_effect = [
        make_message(tool_calls=[
            make_tool_call(arguments=arguments)
        ]),
        make_message(content="Invalid arguments.")
    ]

    response = await run_agent("Count words")

    assert response == "Invalid arguments."
    mock_route_tool_call.assert_not_awaited()

    messages = mock_chat.await_args.args[0]

    assert "Invalid tool arguments" in messages[-1]["content"]


@pytest.mark.asyncio
async def test_agent_tool_failure_recovery(mock_agent):
    _, mock_chat, mock_route_tool_call = mock_agent

    mock_chat.side_effect = [
        make_message(tool_calls=[make_tool_call()]),
        make_message(tool_calls=[
            make_tool_call(
                arguments='{"text": "Hello"}',
                call_id="call_2"
            )
        ]),
        make_message(content="The text contains 1 word.")
    ]

    mock_route_tool_call.side_effect = [
        make_tool_result(
            {"error": "Tool execution failed"},
            is_error=True
        ),
        make_tool_result({"word_count": 1})
    ]

    response = await run_agent("Count words")

    assert response == "The text contains 1 word."
    assert mock_chat.await_count == 3
    assert mock_route_tool_call.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("content", [None, "", "   "])
async def test_agent_empty_response(mock_agent, content):
    _, mock_chat, _ = mock_agent

    mock_chat.return_value = make_message(content=content)

    with pytest.raises(AgentError, match="empty response"):
        await run_agent("Hello")


@pytest.mark.asyncio
async def test_agent_max_iterations(mock_agent):
    _, mock_chat, mock_route_tool_call = mock_agent

    mock_chat.return_value = make_message(
        tool_calls=[make_tool_call()]
    )

    mock_route_tool_call.return_value = make_tool_result(
        {"word_count": 2}
    )

    with pytest.raises(AgentError, match="maximum iterations"):
        await run_agent("Count words")

    assert mock_chat.await_count == MAX_ITERATIONS
    assert mock_route_tool_call.await_count == MAX_ITERATIONS


def test_embedding_result_optimization():
    result = make_tool_result({
        "model": "test-model",
        "dimensions": 3,
        "embedding": [0.1, 0.2, 0.3]
    })

    formatted = json.loads(format_tool_result(result))

    assert formatted["status"] == "success"
    assert formatted["model"] == "test-model"
    assert formatted["dimensions"] == 3
    assert "embedding" not in formatted


# ==================================================
# Chat API tests
# ==================================================

def test_chat_success(client, monkeypatch):
    mock_service = AsyncMock(
        return_value="Hello! How can I help?"
    )

    monkeypatch.setattr(
        "app.api.chat.run_agent",
        mock_service
    )

    response = client.post(
        "/chat",
        json={"message": "Hello"}
    )

    assert response.status_code == 200
    assert response.json() == {
        "response": "Hello! How can I help?"
    }

    mock_service.assert_awaited_once_with("Hello")


@pytest.mark.parametrize("message", ["", "   ", "\t\n"])
def test_chat_invalid_message(client, message):
    response = client.post(
        "/chat",
        json={"message": message}
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "exception_class, status_code",
    [
        (AgentError, 500),
        (LLMError, 502),
        (MCPError, 502),
        (MCPConnectionError, 503)
    ]
)
def test_chat_error(
    client,
    monkeypatch,
    exception_class,
    status_code
):
    mock_service = AsyncMock(
        side_effect=exception_class("Test error")
    )

    monkeypatch.setattr(
        "app.api.chat.run_agent",
        mock_service
    )

    response = client.post(
        "/chat",
        json={"message": "Hello"}
    )

    assert response.status_code == status_code
    assert response.json() == {"detail": "Test error"}
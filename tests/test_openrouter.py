
import httpx
import pytest
from unittest.mock import AsyncMock, MagicMock, call, patch

from openai import (
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    APIConnectionError,
)

from shared.openrouter import call_with_retry, LLMError
from app.services.llm_service import (
    chat_completion,
    convert_mcp_tools,
)



def make_status_error(status_code):
    request = httpx.Request(
        "POST",
        "https://openrouter.ai/api/v1/chat/completions"
    )
    response = httpx.Response(
        status_code,
        request=request
    )

    return APIStatusError(
        "OpenRouter API error",
        response=response,
        body=None
    )


def make_authentication_error():
    request = httpx.Request(
        "POST",
        "https://openrouter.ai/api/v1/chat/completions"
    )
    response = httpx.Response(401, request=request)

    return AuthenticationError(
        "Invalid API key",
        response=response,
        body=None
    )


@pytest.mark.asyncio
async def test_call_with_retry_success():
    request_func = AsyncMock(return_value="success")

    result = await call_with_retry(request_func)

    assert result == "success"
    request_func.assert_awaited_once()


@pytest.mark.asyncio
async def test_call_with_retry_rate_limit():
    request_func = AsyncMock(
        side_effect=[
            make_status_error(429),
            "success"
        ]
    )

    with patch(
        "shared.openrouter.asyncio.sleep",
        new_callable=AsyncMock
    ) as mock_sleep:
        result = await call_with_retry(request_func)

    assert result == "success"
    assert request_func.await_count == 2
    mock_sleep.assert_awaited_once_with(1)


@pytest.mark.asyncio
async def test_call_with_retry_max_attempts():
    request_func = AsyncMock(
        side_effect=[
            make_status_error(503),
            make_status_error(503),
            make_status_error(503)
        ]
    )

    with patch(
        "shared.openrouter.asyncio.sleep",
        new_callable=AsyncMock
    ) as mock_sleep:
        with pytest.raises(
            LLMError,
            match="OpenRouter service is unavailable"
        ):
            await call_with_retry(request_func)

    assert request_func.await_count == 3
    mock_sleep.assert_has_awaits([
        call(1),
        call(2)
    ])


@pytest.mark.asyncio
async def test_call_with_retry_authentication_error():
    request_func = AsyncMock(
        side_effect=make_authentication_error()
    )

    with patch(
        "shared.openrouter.asyncio.sleep",
        new_callable=AsyncMock
    ) as mock_sleep:
        with pytest.raises(
            LLMError,
            match="Invalid OpenRouter API key"
        ):
            await call_with_retry(request_func)

    request_func.assert_awaited_once()
    mock_sleep.assert_not_awaited()


@pytest.mark.asyncio
async def test_call_with_retry_connection_error():
    request = httpx.Request(
        "POST",
        "https://openrouter.ai/api/v1/chat/completions"
    )

    request_func = AsyncMock(
        side_effect=[
            APIConnectionError(
                message="Connection failed",
                request=request
            ),
            "success"
        ]
    )

    with patch(
        "shared.openrouter.asyncio.sleep",
        new_callable=AsyncMock
    ) as mock_sleep:
        result = await call_with_retry(request_func)

    assert result == "success"
    assert request_func.await_count == 2
    mock_sleep.assert_awaited_once_with(1)

@pytest.mark.asyncio
async def test_call_with_retry_timeout():
    request = httpx.Request(
        "POST",
        "https://openrouter.ai/api/v1/chat/completions"
    )

    request_func = AsyncMock(
        side_effect=[
            APITimeoutError(request=request),
            "success"
        ]
    )

    with patch(
        "shared.openrouter.asyncio.sleep",
        new_callable=AsyncMock
    ) as mock_sleep:
        result = await call_with_retry(request_func)

    assert result == "success"
    assert request_func.await_count == 2
    mock_sleep.assert_awaited_once_with(1)

# ==================================================
# LLM Service tests
# ==================================================

def test_convert_mcp_tools():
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

    result = convert_mcp_tools([tool])

    assert result == [
        {
            "type": "function",
            "function": {
                "name": "count_words",
                "description": "Count words in text",
                "parameters": tool.input_schema
            }
        }
    ]


def test_convert_empty_tools():
    assert convert_mcp_tools([]) == []


@pytest.mark.asyncio
async def test_chat_completion_success(monkeypatch):
    message = MagicMock()
    message.content = "Hello!"
    message.tool_calls = None

    response = MagicMock()
    response.choices = [
        MagicMock(message=message)
    ]

    mock_create = AsyncMock(return_value=response)

    monkeypatch.setattr(
        "app.services.llm_service.client.chat.completions.create",
        mock_create
    )

    messages = [
        {"role": "user", "content": "Hello"}
    ]

    tools = []

    result = await chat_completion(messages, tools)

    assert result is message

    mock_create.assert_awaited_once()

    kwargs = mock_create.await_args.kwargs

    assert kwargs["messages"] == messages
    assert kwargs["tools"] == tools
    assert kwargs["tool_choice"] == "auto"


@pytest.mark.asyncio
async def test_chat_completion_empty_choices(monkeypatch):
    response = MagicMock()
    response.choices = []

    monkeypatch.setattr(
        "app.services.llm_service.client.chat.completions.create",
        AsyncMock(return_value=response)
    )

    with pytest.raises(LLMError, match="no choices"):
        await chat_completion([], [])


@pytest.mark.asyncio
async def test_chat_completion_retry(monkeypatch):
    message = MagicMock()

    response = MagicMock()
    response.choices = [
        MagicMock(message=message)
    ]

    mock_create = AsyncMock(
        side_effect=[
            make_status_error(429),
            response
        ]
    )

    monkeypatch.setattr(
        "app.services.llm_service.client.chat.completions.create",
        mock_create
    )

    with patch(
        "shared.openrouter.asyncio.sleep",
        new_callable=AsyncMock
    ) as mock_sleep:
        result = await chat_completion([], [])

    assert result is message
    assert mock_create.await_count == 2
    mock_sleep.assert_awaited_once_with(1)
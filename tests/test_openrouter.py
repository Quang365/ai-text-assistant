
import httpx
import pytest
from unittest.mock import AsyncMock, call, patch

from openai import (
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    APIConnectionError,
)

from shared.openrouter import call_with_retry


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
            RuntimeError,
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
            RuntimeError,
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

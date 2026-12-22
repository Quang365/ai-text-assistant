import pytest
import httpx

from unittest.mock import AsyncMock, MagicMock
from mcp_server.tools.weather import fetch_weather
from app.services.exceptions import MCPError, MCPConnectionError

def test_count_words(client, monkeypatch):
    expected = {"word_count": 5}

    mock_service = AsyncMock(return_value=expected)
    monkeypatch.setattr(
        "app.api.tools.count_words",
        mock_service
    )

    response = client.post(
        "/tools/count-words",
        json={"text": "Hello world from AI assistant"}
    )

    assert response.status_code == 200
    assert response.json() == expected
    mock_service.assert_awaited_once_with(
        "Hello world from AI assistant"
    )


def test_summarize_text(client, monkeypatch):
    expected = {
        "result": "This is a sample summary."
    }

    mock_service = AsyncMock(return_value=expected)
    monkeypatch.setattr(
        "app.api.tools.summarize_text",
        mock_service
    )

    response = client.post(
        "/tools/summarize",
        json={"text": "A long text to summarize"}
    )

    assert response.status_code == 200
    assert response.json() == expected
    mock_service.assert_awaited_once_with(
        "A long text to summarize"
    )


def test_generate_embedding(client, monkeypatch):
    expected = {
        "model": "test-model",
        "dimensions": 3,
        "embedding": [0.1, 0.2, 0.3]
    }

    mock_service = AsyncMock(return_value=expected)
    monkeypatch.setattr(
        "app.api.tools.generate_embedding",
        mock_service
    )

    response = client.post(
        "/tools/embeddings",
        json={"text": "Hello AI"}
    )

    assert response.status_code == 200
    assert response.json() == expected
    mock_service.assert_awaited_once_with("Hello AI")

@pytest.mark.parametrize(
    "endpoint",
    [
        "/tools/count-words",
        "/tools/summarize",
        "/tools/embeddings",
    ]
)
@pytest.mark.parametrize(
    "text",
    ["", "   ", "\t\n"]
)
def test_invalid_text(client, endpoint, text):
    response = client.post(
        endpoint,
        json={"text": text}
    )

    assert response.status_code == 422

def test_mcp_tool_error(client, monkeypatch):
    mock_service = AsyncMock(
        side_effect=MCPError("MCP tool execution failed")
    )

    monkeypatch.setattr(
        "app.api.tools.count_words",
        mock_service
    )

    response = client.post(
        "/tools/count-words",
        json={"text": "Hello AI"}
    )

    assert response.status_code == 502
    assert "detail" in response.json()

def test_mcp_connection_error(client, monkeypatch):
    mock_service = AsyncMock(
        side_effect=MCPConnectionError("MCP server unavailable")
    )

    monkeypatch.setattr(
        "app.api.tools.count_words",
        mock_service
    )

    response = client.post(
        "/tools/count-words",
        json={"text": "Hello AI"}
    )

    assert response.status_code == 503
    assert "detail" in response.json()

# ==================================================
# Weather Tool tests
# ==================================================

@pytest.fixture
def mock_weather_client(monkeypatch):
    mock_client = AsyncMock()

    client_context = MagicMock()
    client_context.__aenter__ = AsyncMock(
        return_value=mock_client
    )
    client_context.__aexit__ = AsyncMock(
        return_value=False
    )

    monkeypatch.setattr(
        "mcp_server.tools.weather.httpx.AsyncClient",
        MagicMock(return_value=client_context)
    )

    return mock_client


@pytest.mark.asyncio
async def test_fetch_weather_success(mock_weather_client):
    geo_response = MagicMock()

    geo_response.json.return_value = {
        "results": [
            {
                "name": "Hanoi",
                "country": "Vietnam",
                "latitude": 21.0285,
                "longitude": 105.8542
            }
        ]
    }

    weather_response = MagicMock()

    weather_response.json.return_value = {
        "current": {
            "temperature_2m": 25,
            "relative_humidity_2m": 80,
            "wind_speed_10m": 10
        },
        "current_units": {
            "temperature_2m": "°C",
            "relative_humidity_2m": "%",
            "wind_speed_10m": "km/h"
        }
    }

    mock_weather_client.get.side_effect = [
        geo_response,
        weather_response
    ]

    result = await fetch_weather("Hanoi")

    assert result["city"] == "Hanoi"
    assert result["country"] == "Vietnam"
    assert result["current"]["temperature_2m"] == 25
    assert result["units"]["temperature_2m"] == "°C"

    assert mock_weather_client.get.await_count == 2

    geo_call, weather_call = (
        mock_weather_client.get.await_args_list
    )

    assert geo_call.kwargs["params"]["name"] == "Hanoi"

    weather_params = weather_call.kwargs["params"]

    assert weather_params["latitude"] == 21.0285
    assert weather_params["longitude"] == 105.8542


@pytest.mark.asyncio
async def test_fetch_weather_city_not_found(
    mock_weather_client
):
    response = MagicMock()
    response.json.return_value = {"results": []}

    mock_weather_client.get.return_value = response

    with pytest.raises(ValueError, match="City not found"):
        await fetch_weather("Unknown city")

    mock_weather_client.get.assert_awaited_once()


@pytest.mark.asyncio
async def test_fetch_weather_connection_error(
    mock_weather_client
):
    mock_weather_client.get.side_effect = (
        httpx.ConnectError("Connection failed")
    )

    with pytest.raises(httpx.ConnectError):
        await fetch_weather("Hanoi")


@pytest.mark.asyncio
async def test_fetch_weather_http_error(
    mock_weather_client
):
    request = httpx.Request(
        "GET",
        "https://geocoding-api.open-meteo.com/v1/search"
    )

    response = httpx.Response(
        503,
        request=request
    )

    mock_weather_client.get.return_value = response

    with pytest.raises(httpx.HTTPStatusError):
        await fetch_weather("Hanoi")
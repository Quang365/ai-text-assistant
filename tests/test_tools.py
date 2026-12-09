import pytest
from unittest.mock import AsyncMock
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
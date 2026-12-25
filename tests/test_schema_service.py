import json
import pytest

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

from app.services.schema_service import (
    normalize_column,
    normalize_table,
    build_schema_catalog,
    load_schema_catalog,
    MCP_TEXT_TO_SQL_URL,
)

from app.services.exceptions import MCPError

@pytest.fixture
def raw_table():
    return {
        "schema_name": "public",
        "object_name": "accounts",
        "object_details": {
            "object_type": "TABLE",
            "comment": None,
            "columns": [
                {
                    "column_name": "account_id",
                    "data_type": "integer",
                    "is_not_nullable": True,
                    "column_comment": None
                },
                {
                    "column_name": "customer_id",
                    "data_type": "integer",
                    "is_not_nullable": True,
                    "column_comment": None
                },
                {
                    "column_name": "balance",
                    "data_type": "numeric(18,2)",
                    "is_not_nullable": True,
                    "column_comment": None
                }
            ],
            "constraints": [
                {
                    "constraint_type": "PRIMARY KEY",
                    "constraint_columns": [
                        "account_id"
                    ]
                },
                {
                    "constraint_type": "FOREIGN KEY",
                    "constraint_columns": [
                        "customer_id"
                    ],
                    "foreign_key_referenced_table": "customers",
                    "foreign_key_referenced_columns": [
                        "customer_id"
                    ]
                },
                {
                    "constraint_type": "CHECK",
                    "constraint_definition": "CHECK (balance >= 0)"
                }
            ]
        }
    }

def test_normalize_column():
    raw_column = {
        "column_name": "balance",
        "data_type": "numeric(18,2)",
        "is_not_nullable": True,
        "column_comment": None
    }

    result = normalize_column(raw_column)

    assert result == {
        "name": "balance",
        "data_type": "numeric(18,2)",
        "nullable": False,
        "description": None
    }

def test_normalize_table(raw_table):
    result = normalize_table(raw_table)

    assert result["schema_name"] == "public"
    assert result["table_name"] == "accounts"
    assert result["description"] is None

    assert len(result["columns"]) == 3

    assert result["primary_key"] == [
        "account_id"
    ]

    assert result["foreign_keys"] == [
        {
            "columns": ["customer_id"],
            "referenced_table": "customers",
            "referenced_columns": ["customer_id"]
        }
    ]

    assert result["check_constraints"] == [
        "CHECK (balance >= 0)"
    ]

def test_build_schema_catalog(raw_table):
    catalog = build_schema_catalog([
        raw_table
    ])

    assert len(catalog) == 1

    assert "accounts" in catalog

    assert catalog["accounts"]["table_name"] == "accounts"

    assert len(
        catalog["accounts"]["columns"]
    ) == 3

def test_build_schema_catalog_filters_objects(raw_table):
    system_table = {
        "schema_name": "pg_catalog",
        "object_name": "pg_tables",
        "object_details": {
            "object_type": "TABLE"
        }
    }

    database_view = {
        "schema_name": "public",
        "object_name": "account_summary",
        "object_details": {
            "object_type": "VIEW"
        }
    }

    catalog = build_schema_catalog([
        raw_table,
        system_table,
        database_view
    ])

    assert list(catalog.keys()) == [
        "accounts"
    ]

@pytest.mark.asyncio
async def test_load_schema_catalog(
    monkeypatch,
    raw_table
):
    session = MagicMock()

    @asynccontextmanager
    async def mock_session(url):
        assert url == MCP_TEXT_TO_SQL_URL
        yield session

    mock_result = MagicMock()
    mock_result.is_error = False
    mock_result.structured_content = None

    content = MagicMock()
    content.type = "text"
    content.text = json.dumps(raw_table)

    mock_result.content = [content]

    mock_call = AsyncMock(
        return_value=mock_result
    )

    monkeypatch.setattr(
        "app.services.schema_service.create_http_mcp_session",
        mock_session
    )

    monkeypatch.setattr(
        "app.services.schema_service.call_tool",
        mock_call
    )

    catalog = await load_schema_catalog()

    assert "accounts" in catalog

    assert catalog["accounts"]["primary_key"] == [
        "account_id"
    ]

    mock_call.assert_awaited_once_with(
        session,
        "list_tables",
        {
            "output_format": "detailed"
        }
    )

@pytest.mark.asyncio
async def test_load_schema_catalog_error(monkeypatch):
    session = MagicMock()

    @asynccontextmanager
    async def mock_session(url):
        yield session

    mock_result = MagicMock()
    mock_result.is_error = True

    mock_call = AsyncMock(
        return_value=mock_result
    )

    monkeypatch.setattr(
        "app.services.schema_service.create_http_mcp_session",
        mock_session
    )

    monkeypatch.setattr(
        "app.services.schema_service.call_tool",
        mock_call
    )

    with pytest.raises(
        MCPError,
        match="Failed to retrieve database schema"
    ):
        await load_schema_catalog()
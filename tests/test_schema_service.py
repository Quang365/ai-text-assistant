import json
import pytest

from copy import deepcopy
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from app.services import schema_index_service as schema_index
from app.services import schema_linking_service as schema_linking
from shared import voyage as voyage_service

from app.services.schema_service import (
    normalize_column,
    normalize_table,
    build_schema_catalog,
    load_schema_catalog,
    MCP_TEXT_TO_SQL_URL,
    enrich_schema_catalog,
    load_business_metadata,
)

from app.services.schema_index_service import (
    build_table_document,
    build_column_document,
    build_schema_documents,
    build_schema_vector_index,
    generate_schema_fingerprint,
    load_cached_schema_index,
    save_schema_index_cache,
    load_or_build_schema_vector_index,
)

from app.services.schema_linking_service import (
    tokenize,
    score_schema_item,
    rank_columns,
    lexical_schema_linking,
    rank_schema_documents,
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

def test_load_business_metadata():
    metadata = load_business_metadata()

    assert isinstance(metadata, dict)
    assert "accounts" in metadata
    assert "loans" in metadata

    assert "description" in metadata["accounts"]
    assert "balance" in metadata["accounts"]["columns"]

def test_enrich_schema_catalog(raw_table):
    catalog = build_schema_catalog([raw_table])

    metadata = {
        "accounts": {
            "description": "Bank customer accounts",
            "synonyms": ["bank account"],
            "columns": {
                "balance": {
                    "description": "Account balance in VND",
                    "synonyms": ["funds"]
                }
            }
        }
    }

    result = enrich_schema_catalog(
        catalog,
        metadata
    )

    account = result["accounts"]

    assert account["description"] == (
        "Bank customer accounts"
    )

    assert account["synonyms"] == [
        "bank account"
    ]

    balance = next(
        column
        for column in account["columns"]
        if column["name"] == "balance"
    )

    assert balance["description"] == (
        "Account balance in VND"
    )

    assert balance["synonyms"] == ["funds"]

    assert account["primary_key"] == (
        catalog["accounts"]["primary_key"]
    )

    assert account["foreign_keys"] == (
        catalog["accounts"]["foreign_keys"]
    )

def test_enrichment_preserves_original_catalog(raw_table):
    catalog = build_schema_catalog([raw_table])

    metadata = {
        "accounts": {
            "description": "Bank accounts",
            "columns": {
                "balance": {
                    "description": "Account balance"
                }
            }
        }
    }

    enriched = enrich_schema_catalog(
        catalog,
        metadata
    )

    assert catalog["accounts"]["description"] is None

    original_balance = next(
        column
        for column in catalog["accounts"]["columns"]
        if column["name"] == "balance"
    )

    assert original_balance["description"] is None

    assert enriched["accounts"]["description"] == (
        "Bank accounts"
    )

def test_enrich_schema_missing_metadata(raw_table):
    catalog = build_schema_catalog([raw_table])

    result = enrich_schema_catalog(
        catalog,
        {}
    )

    assert "accounts" in result

    assert result["accounts"]["description"] is None

    assert result["accounts"]["synonyms"] == []

    for column in result["accounts"]["columns"]:
        assert column["synonyms"] == []

# ==================================================
# Lexical Schema Linking fixtures
# ==================================================

@pytest.fixture
def lexical_catalog():
    return {
        "customers": {
            "description": "Bank customers",
            "synonyms": ["customer", "client"],
            "columns": [
                {
                    "name": "customer_id",
                    "description": "Unique customer identifier",
                },
                {
                    "name": "full_name",
                    "synonyms": ["customer name"],
                },
            ],
        },
        "accounts": {
            "description": "Bank accounts",
            "synonyms": ["account", "bank account"],
            "columns": [
                {
                    "name": "account_id",
                    "description": "Unique account identifier",
                },
                {
                    "name": "balance",
                    "description": "Current available funds",
                    "synonyms": ["account balance", "deposit balance"],
                },
                {
                    "name": "status",
                    "synonyms": ["account state"],
                },
            ],
        },
        "loans": {
            "description": "Loans issued to customers",
            "synonyms": ["loan", "credit"],
            "columns": [
                {
                    "name": "loan_id",
                },
                {
                    "name": "outstanding_balance",
                    "description": "Remaining principal of a loan",
                    "synonyms": [
                        "unpaid loan amount",
                        "outstanding debt",
                    ],
                },
            ],
        },
    }

def test_tokenize_text_normalization():
    result = tokenize("ACCOUNT Balance, Customer!")

    assert result == {
        "account",
        "balance",
        "customer",
    }


def test_tokenize_snake_case():
    result = tokenize("outstanding_balance")

    assert result == {
        "outstanding",
        "balance",
    }


def test_tokenize_stop_words():
    result = tokenize(
        "What is the balance of an account?"
    )

    assert result == {
        "balance",
        "account",
    }


@pytest.mark.parametrize("text", ["", "   ", "?!.,"])
def test_tokenize_empty_text(text):
    assert tokenize(text) == set()

@pytest.mark.parametrize(
    "query, name, description, synonyms, expected_score",
    [
        ("balance", "balance", None, None, 3),
        ("deposit", "balance", None, ["deposit"], 2),
        ("funds", "balance", "Available funds", None, 1),
        ("weather", "balance", None, None, 0),
    ],
)
def test_score_schema_item(
    query,
    name,
    description,
    synonyms,
    expected_score,
):
    result = score_schema_item(
        query_tokens=tokenize(query),
        name=name,
        description=description,
        synonyms=synonyms,
    )

    assert result["score"] == expected_score

    if expected_score > 0:
        assert result["matched_tokens"] == [query]
    else:
        assert result["matched_tokens"] == []

def test_score_schema_item_weight_priority():
    result = score_schema_item(
        query_tokens={"balance"},
        name="balance",
        description="Current account balance",
        synonyms=["deposit balance"],
    )

    assert result["score"] == 3
    assert result["matched_tokens"] == ["balance"]

def test_score_schema_item_multiple_tokens():
    result = score_schema_item(
        query_tokens=tokenize(
            "unpaid loan amount"
        ),
        name="outstanding_balance",
        description="Remaining principal of a loan",
        synonyms=["unpaid loan amount"],
    )

    assert result["score"] == 6

    assert result["matched_tokens"] == [
        "amount",
        "loan",
        "unpaid",
    ]

def test_rank_columns_relevance(lexical_catalog):
    columns = lexical_catalog["accounts"]["columns"]

    results = rank_columns(
        query_tokens=tokenize("account balance"),
        columns=columns,
    )

    assert results[0]["column_name"] == "balance"
    assert results[0]["score"] == 5

    scores = [item["score"] for item in results]

    assert scores == sorted(scores, reverse=True)

def test_rank_columns_excludes_zero_scores(
    lexical_catalog,
):
    columns = lexical_catalog["accounts"]["columns"]

    results = rank_columns(
        query_tokens={"balance"},
        columns=columns,
    )

    assert len(results) == 1
    assert results[0]["column_name"] == "balance"

def test_rank_columns_tie_breaking():
    columns = [
        {"name": "branch_name"},
        {"name": "branch_id"},
    ]

    results = rank_columns(
        query_tokens={"branch"},
        columns=columns,
    )

    assert [item["column_name"] for item in results] == [
        "branch_id",
        "branch_name",
    ]

    assert results[0]["score"] == results[1]["score"]

def test_lexical_schema_linking_table_ranking(
    lexical_catalog,
):
    results = lexical_schema_linking(
        question="What is the total account balance?",
        catalog=lexical_catalog,
    )

    assert results[0]["table_name"] == "accounts"

    assert (
        results[0]["matched_columns"][0]["column_name"]
        == "balance"
    )

    scores = [item["score"] for item in results]

    assert scores == sorted(scores, reverse=True)

def test_lexical_schema_linking_business_synonyms(
    lexical_catalog,
):
    results = lexical_schema_linking(
        question="Show unpaid loan amount",
        catalog=lexical_catalog,
    )

    assert results[0]["table_name"] == "loans"

    assert (
        results[0]["matched_columns"][0]["column_name"]
        == "outstanding_balance"
    )

def test_lexical_schema_linking_top_k(
    lexical_catalog,
):
    results = lexical_schema_linking(
        question="Show account balance and status",
        catalog=lexical_catalog,
        top_k_tables=1,
        top_k_columns=1,
    )

    assert len(results) == 1
    assert results[0]["table_name"] == "accounts"

    assert len(results[0]["matched_columns"]) == 1

@pytest.mark.parametrize(
    "question",
    [
        "",
        "   ",
        "Hello, how are you?",
        "What is the weather?",
        "Please show all",
    ],
)
def test_lexical_schema_linking_no_matches(
    lexical_catalog,
    question,
):
    results = lexical_schema_linking(
        question=question,
        catalog=lexical_catalog,
    )

    assert results == []

def test_lexical_schema_linking_empty_catalog():
    results = lexical_schema_linking(
        question="Show account balance",
        catalog={},
    )

    assert results == []

@pytest.mark.parametrize(
    "top_k_tables, top_k_columns",
    [
        (0, 5),
        (5, 0),
        (-1, 5),
        (5, -1),
    ],
)
def test_lexical_schema_linking_invalid_top_k(
    lexical_catalog,
    top_k_tables,
    top_k_columns,
):
    with pytest.raises(
        ValueError,
        match="Top-k values must be positive",
    ):
        lexical_schema_linking(
            question="Show account balance",
            catalog=lexical_catalog,
            top_k_tables=top_k_tables,
            top_k_columns=top_k_columns,
        )

def test_lexical_schema_linking_preserves_catalog(
    lexical_catalog,
):
    original_catalog = deepcopy(lexical_catalog)

    lexical_schema_linking(
        question="Show account balance",
        catalog=lexical_catalog,
    )

    assert lexical_catalog == original_catalog

# ==================================================
# Schema Document Construction tests
# ==================================================

def test_build_table_document():
    table = {
        "description": "Bank customer accounts",
        "synonyms": ["bank account", "deposit account"],
        "columns": [
            {"name": "account_id"},
            {"name": "balance"},
        ],
    }

    result = build_table_document(
        "accounts",
        table,
    )

    assert result["id"] == "table:accounts"
    assert result["type"] == "table"
    assert result["table_name"] == "accounts"

    assert "Table: accounts" in result["text"]
    assert "Bank customer accounts" in result["text"]
    assert "bank account, deposit account" in result["text"]
    assert "Columns: account_id, balance" in result["text"]

def test_build_column_document():
    column = {
        "name": "outstanding_balance",
        "data_type": "numeric(18,2)",
        "description": "Remaining loan principal",
        "synonyms": ["unpaid loan amount"],
    }

    result = build_column_document(
        "loans",
        column,
    )

    assert (
        result["id"]
        == "column:loans.outstanding_balance"
    )

    assert result["type"] == "column"
    assert result["table_name"] == "loans"
    assert result["column_name"] == "outstanding_balance"

    assert "Table: loans" in result["text"]
    assert "Column: outstanding_balance" in result["text"]
    assert "Data type: numeric(18,2)" in result["text"]
    assert "Remaining loan principal" in result["text"]
    assert "unpaid loan amount" in result["text"]

def test_build_documents_missing_metadata():
    table_document = build_table_document(
        "accounts",
        {
            "description": None,
            "synonyms": None,
            "columns": [
                {"name": "account_id"},
            ],
        },
    )

    column_document = build_column_document(
        "accounts",
        {
            "name": "account_id",
            "description": None,
            "synonyms": None,
        },
    )

    assert table_document["id"] == "table:accounts"

    assert (
        column_document["id"]
        == "column:accounts.account_id"
    )

    assert "Description: None" not in table_document["text"]
    assert "Description: None" not in column_document["text"]

def test_build_schema_documents_count(
    lexical_catalog,
):
    documents = build_schema_documents(
        lexical_catalog
    )

    table_documents = [
        doc for doc in documents
        if doc["type"] == "table"
    ]

    column_documents = [
        doc for doc in documents
        if doc["type"] == "column"
    ]

    expected_tables = len(lexical_catalog)

    expected_columns = sum(
        len(table["columns"])
        for table in lexical_catalog.values()
    )

    assert len(table_documents) == expected_tables
    assert len(column_documents) == expected_columns

    assert len(documents) == (
        expected_tables + expected_columns
    )

def test_build_schema_documents_unique_ids():
    catalog = {
        "accounts": {
            "columns": [
                {"name": "status"},
            ],
        },
        "loans": {
            "columns": [
                {"name": "status"},
            ],
        },
    }

    documents = build_schema_documents(catalog)

    document_ids = [
        doc["id"]
        for doc in documents
    ]

    assert len(document_ids) == len(set(document_ids))

    assert "column:accounts.status" in document_ids
    assert "column:loans.status" in document_ids

def test_build_schema_documents_empty_catalog():
    assert build_schema_documents({}) == []

@pytest.fixture
def embedding_documents():
    return [
        {
            "id": "table:accounts",
            "type": "table",
            "table_name": "accounts",
            "text": "Table: accounts"
        },
        {
            "id": "column:accounts.balance",
            "type": "column",
            "table_name": "accounts",
            "column_name": "balance",
            "text": "Column: balance"
        }
    ]

@pytest.mark.asyncio
async def test_voyage_batch_embedding(monkeypatch):
    monkeypatch.setenv("VOYAGE_API_KEY", "test-key")

    mock_client = MagicMock()

    mock_client.embed = AsyncMock(side_effect=[
        SimpleNamespace(embeddings=[
            [0.1, 0.2],
            [0.3, 0.4]
        ]),
        SimpleNamespace(embeddings=[
            [0.5, 0.6]
        ])
    ])

    monkeypatch.setattr(
        voyage_service.voyageai,
        "AsyncClient",
        MagicMock(return_value=mock_client)
    )

    embeddings = await voyage_service.generate_embeddings(
        texts=["First", "Second", "Third"],
        input_type="document",
        batch_size=2
    )

    assert embeddings == [
        [0.1, 0.2],
        [0.3, 0.4],
        [0.5, 0.6]
    ]

    assert mock_client.embed.await_count == 2

@pytest.mark.asyncio
async def test_voyage_invalid_input_type():
    with pytest.raises(ValueError, match="Input type"):
        await voyage_service.generate_embeddings(
            texts=["Test"],
            input_type="invalid"
        )

@pytest.mark.asyncio
async def test_voyage_invalid_response_count(monkeypatch):
    monkeypatch.setenv("VOYAGE_API_KEY", "test-key")

    mock_client = MagicMock()

    mock_client.embed = AsyncMock(
        return_value=SimpleNamespace(
            embeddings=[[0.1, 0.2]]
        )
    )

    monkeypatch.setattr(
        voyage_service.voyageai,
        "AsyncClient",
        MagicMock(return_value=mock_client)
    )

    with pytest.raises(
        voyage_service.LLMError,
        match="response count"
    ):
        await voyage_service.generate_embeddings(
            texts=["First", "Second"]
        )

@pytest.mark.asyncio
async def test_build_schema_vector_index(
    monkeypatch,
    embedding_documents
):
    mock_generate = AsyncMock(return_value=[
        [0.1, 0.2],
        [0.3, 0.4]
    ])

    monkeypatch.setattr(
        schema_index,
        "generate_embeddings",
        mock_generate
    )

    index = await schema_index.build_schema_vector_index(
        documents=embedding_documents,
        batch_size=2
    )

    assert index["model"] == schema_index.EMBEDDING_MODEL
    assert index["dimensions"] == 2
    assert index["document_count"] == 2

    assert index["documents"][0]["id"] == "table:accounts"
    assert index["documents"][0]["embedding"] == [0.1, 0.2]

    assert index["documents"][1]["embedding"] == [0.3, 0.4]

    mock_generate.assert_awaited_once_with(
        texts=[
            "Table: accounts",
            "Column: balance"
        ],
        input_type="document",
        batch_size=2
    )

    assert "embedding" not in embedding_documents[0]

@pytest.mark.asyncio
async def test_build_schema_vector_index_empty():
    with pytest.raises(ValueError, match="must not be empty"):
        await schema_index.build_schema_vector_index([])

@pytest.mark.asyncio
async def test_build_schema_vector_index_duplicate_ids(
    embedding_documents
):
    documents = [
        embedding_documents[0],
        embedding_documents[0]
    ]

    with pytest.raises(ValueError, match="Duplicate"):
        await schema_index.build_schema_vector_index(
            documents
        )

@pytest.mark.asyncio
async def test_schema_vector_index_cache_hit(
    monkeypatch,
    tmp_path,
    embedding_documents
):
    cache_path = tmp_path / "schema_embeddings.json"

    mock_generate = AsyncMock(return_value=[
        [0.1, 0.2],
        [0.3, 0.4]
    ])

    monkeypatch.setattr(
        schema_index,
        "generate_embeddings",
        mock_generate
    )

    first_index, first_hit = (
        await schema_index.load_or_build_schema_vector_index(
            documents=embedding_documents,
            cache_path=cache_path
        )
    )

    assert first_hit is False
    assert cache_path.exists()

    second_index, second_hit = (
        await schema_index.load_or_build_schema_vector_index(
            documents=embedding_documents,
            cache_path=cache_path
        )
    )

    assert second_hit is True
    assert first_index == second_index

    mock_generate.assert_awaited_once()

@pytest.mark.asyncio
async def test_schema_vector_index_cache_invalidation(
    monkeypatch,
    tmp_path,
    embedding_documents
):
    cache_path = tmp_path / "schema_embeddings.json"

    mock_generate = AsyncMock(return_value=[
        [0.1, 0.2],
        [0.3, 0.4]
    ])

    monkeypatch.setattr(
        schema_index,
        "generate_embeddings",
        mock_generate
    )

    await schema_index.load_or_build_schema_vector_index(
        documents=embedding_documents,
        cache_path=cache_path
    )

    embedding_documents[0]["text"] = (
        "Table: accounts\nDescription: Updated description"
    )

    index, cache_hit = (
        await schema_index.load_or_build_schema_vector_index(
            documents=embedding_documents,
            cache_path=cache_path
        )
    )

    assert cache_hit is False
    assert mock_generate.await_count == 2

    assert index["documents"][0]["text"] == (
        embedding_documents[0]["text"]
    )

@pytest.mark.asyncio
async def test_schema_vector_index_corrupted_cache(
    monkeypatch,
    tmp_path,
    embedding_documents
):
    cache_path = tmp_path / "schema_embeddings.json"

    cache_path.write_text(
        "invalid JSON",
        encoding="utf-8"
    )

    mock_generate = AsyncMock(return_value=[
        [0.1, 0.2],
        [0.3, 0.4]
    ])

    monkeypatch.setattr(
        schema_index,
        "generate_embeddings",
        mock_generate
    )

    index, cache_hit = (
        await schema_index.load_or_build_schema_vector_index(
            documents=embedding_documents,
            cache_path=cache_path
        )
    )

    assert cache_hit is False
    assert index["document_count"] == 2

    mock_generate.assert_awaited_once()

    cached_data = json.loads(
        cache_path.read_text(encoding="utf-8")
    )

    assert cached_data["index"] == index

@pytest.fixture
def semantic_vector_index():
    return {
        "model": schema_linking.EMBEDDING_MODEL,
        "dimensions": 2,
        "document_count": 4,
        "documents": [
            {
                "id": "table:loans",
                "type": "table",
                "table_name": "loans",
                "text": "Loan records",
                "embedding": [0.8, 0.6],
            },
            {
                "id": "column:loans.outstanding_balance",
                "type": "column",
                "table_name": "loans",
                "column_name": "outstanding_balance",
                "text": "Remaining loan principal",
                "embedding": [1.0, 0.0],
            },
            {
                "id": "table:customers",
                "type": "table",
                "table_name": "customers",
                "text": "Customer information",
                "embedding": [0.0, 1.0],
            },
            {
                "id": "column:customers.full_name",
                "type": "column",
                "table_name": "customers",
                "column_name": "full_name",
                "text": "Customer name",
                "embedding": [0.0, 1.0],
            },
        ],
    }

def test_rank_schema_documents(semantic_vector_index):
    results = schema_linking.rank_schema_documents(
        query_embedding=[1.0, 0.0],
        vector_index=semantic_vector_index,
    )

    assert len(results) == 4

    assert results[0]["id"] == (
        "column:loans.outstanding_balance"
    )

    assert results[0]["score"] == pytest.approx(1.0)

    assert results[1]["id"] == "table:loans"
    assert results[1]["score"] == pytest.approx(0.8)

    assert all(
        "embedding" not in document
        for document in results
    )

def test_rank_schema_documents_dimension_mismatch(
    semantic_vector_index,
):
    with pytest.raises(ValueError, match="dimensions"):
        schema_linking.rank_schema_documents(
            query_embedding=[1.0, 0.0, 0.5],
            vector_index=semantic_vector_index,
        )

def test_rank_schema_documents_model_mismatch(
    semantic_vector_index,
):
    semantic_vector_index["model"] = "different-model"

    with pytest.raises(ValueError, match="model mismatch"):
        schema_linking.rank_schema_documents(
            query_embedding=[1.0, 0.0],
            vector_index=semantic_vector_index,
        )

def test_rank_semantic_tables_max_pooling(
    semantic_vector_index,
):
    documents = schema_linking.rank_schema_documents(
        query_embedding=[1.0, 0.0],
        vector_index=semantic_vector_index,
    )

    results = schema_linking.rank_semantic_tables(documents)

    assert len(results) == 2
    assert results[0]["table_name"] == "loans"

    assert results[0]["score"] == pytest.approx(1.0)
    assert results[0]["table_score"] == pytest.approx(0.8)

    assert results[0]["matched_columns"][0] == {
        "column_name": "outstanding_balance",
        "score": pytest.approx(1.0),
    }

    assert results[1]["table_name"] == "customers"

def test_rank_semantic_tables_top_k(
    semantic_vector_index,
):
    documents = schema_linking.rank_schema_documents(
        query_embedding=[1.0, 0.0],
        vector_index=semantic_vector_index,
    )

    documents.append({
        "id": "column:loans.principal_amount",
        "type": "column",
        "table_name": "loans",
        "column_name": "principal_amount",
        "score": 0.7,
    })

    results = schema_linking.rank_semantic_tables(
        documents,
        top_k_tables=1,
        top_k_columns=1,
    )

    assert len(results) == 1
    assert results[0]["table_name"] == "loans"

    assert len(results[0]["matched_columns"]) == 1

    assert (
        results[0]["matched_columns"][0]["column_name"]
        == "outstanding_balance"
    )

@pytest.mark.parametrize(
    "top_k_tables, top_k_columns",
    [
        (0, 5),
        (5, 0),
        (-1, 5),
        (5, -1),
    ],
)
def test_rank_semantic_tables_invalid_top_k(
    top_k_tables,
    top_k_columns,
):
    with pytest.raises(ValueError, match="Top-k"):
        schema_linking.rank_semantic_tables(
            ranked_documents=[],
            top_k_tables=top_k_tables,
            top_k_columns=top_k_columns,
        )

@pytest.mark.asyncio
async def test_semantic_schema_linking(
    monkeypatch,
    semantic_vector_index,
):
    mock_generate = AsyncMock(
        return_value=[[1.0, 0.0]]
    )

    monkeypatch.setattr(
        schema_linking,
        "generate_embeddings",
        mock_generate,
    )

    results = await schema_linking.semantic_schema_linking(
        question="What is the unpaid loan amount?",
        vector_index=semantic_vector_index,
        top_k_tables=2,
        top_k_columns=2,
    )

    assert results[0]["table_name"] == "loans"

    assert (
        results[0]["matched_columns"][0]["column_name"]
        == "outstanding_balance"
    )

    mock_generate.assert_awaited_once_with(
        texts=["What is the unpaid loan amount?"],
        input_type="query",
        batch_size=1,
    )

@pytest.mark.asyncio
@pytest.mark.parametrize("question", ["", "   ", "\t\n"])
async def test_semantic_schema_linking_empty_question(
    monkeypatch,
    semantic_vector_index,
    question,
):
    mock_generate = AsyncMock()

    monkeypatch.setattr(
        schema_linking,
        "generate_embeddings",
        mock_generate,
    )

    results = await schema_linking.semantic_schema_linking(
        question=question,
        vector_index=semantic_vector_index,
    )

    assert results == []
    mock_generate.assert_not_awaited()

def test_reciprocal_rank_fusion():
    results = schema_linking.reciprocal_rank_fusion(
        rankings=[
            ["loans", "customers", "accounts"],
            ["loans", "accounts", "branches"],
        ],
        k=60,
    )

    assert [item["item"] for item in results] == [
        "loans",
        "accounts",
        "customers",
        "branches",
    ]

    assert results[0]["score"] == pytest.approx(
        1 / 61 + 1 / 61
    )

    assert results[1]["score"] == pytest.approx(
        1 / 63 + 1 / 62
    )

def test_reciprocal_rank_fusion_empty():
    results = schema_linking.reciprocal_rank_fusion(
        rankings=[[], []]
    )

    assert results == []

def test_reciprocal_rank_fusion_single_ranking():
    results = schema_linking.reciprocal_rank_fusion(
        rankings=[
            [],
            ["customers", "accounts", "loans"],
        ]
    )

    assert [item["item"] for item in results] == [
        "customers",
        "accounts",
        "loans",
    ]

def test_reciprocal_rank_fusion_duplicate_items():
    results = schema_linking.reciprocal_rank_fusion(
        rankings=[
            ["loans", "loans", "accounts"],
        ],
        k=60,
    )

    assert len(results) == 2

    assert results[0]["item"] == "loans"
    assert results[0]["score"] == pytest.approx(1 / 61)

    assert results[1]["item"] == "accounts"
    assert results[1]["score"] == pytest.approx(1 / 62)

@pytest.mark.parametrize("k", [0, -1])
def test_reciprocal_rank_fusion_invalid_constant(k):
    with pytest.raises(ValueError, match="positive"):
        schema_linking.reciprocal_rank_fusion(
            rankings=[["loans"]],
            k=k,
        )

@pytest.mark.parametrize("k", [0, -1])
def test_reciprocal_rank_fusion_invalid_constant(k):
    with pytest.raises(ValueError, match="positive"):
        schema_linking.reciprocal_rank_fusion(
            rankings=[["loans"]],
            k=k,
        )

def test_reciprocal_rank_fusion_tie_breaking():
    results = schema_linking.reciprocal_rank_fusion(
        rankings=[
            ["loans", "accounts"],
            ["accounts", "loans"],
        ]
    )

    assert results[0]["score"] == pytest.approx(
        results[1]["score"]
    )

    assert results[0]["item"] == "accounts"
    assert results[1]["item"] == "loans"

def test_fuse_schema_rankings():
    lexical_results = [
        {
            "table_name": "cards",
            "score": 5,
            "matched_columns": [
                {
                    "column_name": "card_type",
                    "score": 1,
                }
            ],
        }
    ]

    semantic_results = [
        {
            "table_name": "cards",
            "score": 0.42,
            "matched_columns": [
                {"column_name": "status", "score": 0.42},
                {"column_name": "card_id", "score": 0.39},
                {"column_name": "account_id", "score": 0.37},
                {"column_name": "card_type", "score": 0.35},
            ],
        },
        {
            "table_name": "accounts",
            "score": 0.27,
            "matched_columns": [
                {"column_name": "balance", "score": 0.27}
            ],
        },
    ]

    results = schema_linking.fuse_schema_rankings(
        lexical_results=lexical_results,
        semantic_results=semantic_results,
        top_k_tables=2,
        top_k_columns=3,
    )

    assert len(results) == 2
    assert results[0]["table_name"] == "cards"

    assert results[0]["lexical_score"] == 5
    assert results[0]["semantic_score"] == 0.42

    assert [
        column["column_name"]
        for column in results[0]["matched_columns"]
    ] == [
        "card_type",
        "status",
        "card_id",
    ]

    assert results[1]["table_name"] == "accounts"
    assert results[1]["lexical_score"] is None

@pytest.mark.asyncio
async def test_hybrid_schema_linking(monkeypatch):
    catalog = {
        "loans": {
            "columns": [
                {"name": "loan_id"},
                {"name": "outstanding_balance"},
            ]
        },
        "customers": {
            "columns": [
                {"name": "customer_id"},
            ]
        },
    }

    vector_index = {
        "model": schema_linking.EMBEDDING_MODEL
    }

    mock_lexical = MagicMock(return_value=[
        {
            "table_name": "loans",
            "score": 5,
            "matched_columns": [
                {
                    "column_name": "outstanding_balance",
                    "score": 3,
                }
            ],
        }
    ])

    mock_semantic = AsyncMock(return_value=[
        {
            "table_name": "loans",
            "score": 0.55,
            "matched_columns": [
                {
                    "column_name": "outstanding_balance",
                    "score": 0.55,
                }
            ],
        }
    ])

    monkeypatch.setattr(
        schema_linking,
        "lexical_schema_linking",
        mock_lexical,
    )

    monkeypatch.setattr(
        schema_linking,
        "semantic_schema_linking",
        mock_semantic,
    )

    results = await schema_linking.hybrid_schema_linking(
        question="What is the unpaid loan amount?",
        catalog=catalog,
        vector_index=vector_index,
        top_k_tables=1,
        top_k_columns=1,
    )

    assert len(results) == 1
    assert results[0]["table_name"] == "loans"

    assert results[0]["score"] == pytest.approx(
        2 / 61
    )

    mock_lexical.assert_called_once_with(
        question="What is the unpaid loan amount?",
        catalog=catalog,
        top_k_tables=2,
        top_k_columns=2,
    )

    mock_semantic.assert_awaited_once_with(
        question="What is the unpaid loan amount?",
        vector_index=vector_index,
        top_k_tables=2,
        top_k_columns=2,
    )

@pytest.mark.asyncio
async def test_hybrid_schema_linking_empty_question(
    monkeypatch,
):
    mock_semantic = AsyncMock()
    mock_lexical = MagicMock()

    monkeypatch.setattr(
        schema_linking,
        "semantic_schema_linking",
        mock_semantic,
    )

    monkeypatch.setattr(
        schema_linking,
        "lexical_schema_linking",
        mock_lexical,
    )

    results = await schema_linking.hybrid_schema_linking(
        question="   ",
        catalog={"loans": {"columns": []}},
        vector_index={},
    )

    assert results == []
    mock_semantic.assert_not_awaited()
    mock_lexical.assert_not_called()
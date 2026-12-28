import hashlib
import json
import math
import os
import tempfile

from pathlib import Path

from shared.voyage import (
    generate_embeddings,
    EMBEDDING_MODEL,
    DEFAULT_BATCH_SIZE,
)


SCHEMA_INDEX_CACHE_PATH = (
    Path(__file__).resolve().parents[2]
    / ".cache"
    / "schema_embeddings.json"
)

CACHE_VERSION = 1


def build_table_document(
    table_name: str,
    table: dict,
) -> dict:

    column_names = [
        column["name"]
        for column in table["columns"]
    ]

    text = "\n".join([
        f"Table: {table_name}",
        f"Description: {table.get('description') or ''}",
        f"Synonyms: {', '.join(table.get('synonyms') or [])}",
        f"Columns: {', '.join(column_names)}",
    ])

    return {
        "id": f"table:{table_name}",
        "type": "table",
        "table_name": table_name,
        "text": text,
    }


def build_column_document(
    table_name: str,
    column: dict,
) -> dict:

    column_name = column["name"]

    text = "\n".join([
        f"Table: {table_name}",
        f"Column: {column_name}",
        f"Data type: {column.get('data_type', '')}",
        f"Description: {column.get('description') or ''}",
        f"Synonyms: {', '.join(column.get('synonyms') or [])}",
    ])

    return {
        "id": f"column:{table_name}.{column_name}",
        "type": "column",
        "table_name": table_name,
        "column_name": column_name,
        "text": text,
    }


def build_schema_documents(
    catalog: dict,
) -> list[dict]:

    documents = []

    for table_name, table in sorted(catalog.items()):

        documents.append(
            build_table_document(
                table_name,
                table,
            )
        )

        for column in table["columns"]:

            documents.append(
                build_column_document(
                    table_name,
                    column,
                )
            )

    return documents


async def build_schema_vector_index(
    documents: list[dict],
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict:
    """
    Build an in-memory vector index from schema documents.
    """

    if not documents:
        raise ValueError(
            "Schema documents must not be empty."
        )

    if batch_size < 1:
        raise ValueError(
            "Batch size must be positive."
        )

    document_ids = [
        document["id"]
        for document in documents
    ]

    if len(document_ids) != len(set(document_ids)):
        raise ValueError(
            "Duplicate schema document IDs."
        )

    texts = [
        document["text"]
        for document in documents
    ]

    embeddings = await generate_embeddings(
        texts=texts,
        input_type="document",
        batch_size=batch_size,
    )

    if len(embeddings) != len(documents):
        raise ValueError(
            "Document and embedding counts do not match."
        )

    indexed_documents = []

    for document, embedding in zip(
        documents,
        embeddings,
        strict=True,
    ):

        indexed_documents.append({
            **document,
            "embedding": embedding,
        })

    return {
        "model": EMBEDDING_MODEL,
        "dimensions": len(embeddings[0]),
        "document_count": len(indexed_documents),
        "documents": indexed_documents,
    }


def generate_schema_fingerprint(
    documents: list[dict],
) -> str:

    payload = {
        "cache_version": CACHE_VERSION,
        "provider": "voyage",
        "embedding_model": EMBEDDING_MODEL,
        "input_type": "document",
        "truncation": False,
        "documents": documents,
    }

    serialized = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def load_cached_schema_index(
    documents: list[dict],
    fingerprint: str,
    cache_path: Path = SCHEMA_INDEX_CACHE_PATH,
) -> dict | None:

    try:
        with cache_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            cache = json.load(file)

    except (OSError, ValueError):
        return None

    if not isinstance(cache, dict):
        return None

    if cache.get("fingerprint") != fingerprint:
        return None

    index = cache.get("index")

    if not isinstance(index, dict):
        return None

    if index.get("model") != EMBEDDING_MODEL:
        return None

    indexed_documents = index.get("documents")
    dimensions = index.get("dimensions")

    if not isinstance(indexed_documents, list):
        return None

    if type(dimensions) is not int or dimensions < 1:
        return None

    if index.get("document_count") != len(documents):
        return None

    if len(indexed_documents) != len(documents):
        return None

    for original, cached in zip(
        documents,
        indexed_documents,
        strict=True,
    ):

        if not isinstance(cached, dict):
            return None

        cached_metadata = {
            key: value
            for key, value in cached.items()
            if key != "embedding"
        }

        if cached_metadata != original:
            return None

        vector = cached.get("embedding")

        if not isinstance(vector, list):
            return None

        if len(vector) != dimensions:
            return None

        if not all(
            type(value) in (int, float)
            and math.isfinite(value)
            for value in vector
        ):
            return None

        if not any(value != 0 for value in vector):
            return None

    return index


def save_schema_index_cache(
    index: dict,
    fingerprint: str,
    cache_path: Path = SCHEMA_INDEX_CACHE_PATH,
) -> None:

    cache_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = {
        "fingerprint": fingerprint,
        "index": index,
    }

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=cache_path.parent,
            suffix=".tmp",
            delete=False,
        ) as file:

            temp_path = Path(file.name)

            json.dump(
                payload,
                file,
                ensure_ascii=False,
                allow_nan=False,
            )

        os.replace(
            temp_path,
            cache_path,
        )

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


async def load_or_build_schema_vector_index(
    documents: list[dict],
    batch_size: int = DEFAULT_BATCH_SIZE,
    cache_path: Path = SCHEMA_INDEX_CACHE_PATH,
) -> tuple[dict, bool]:

    if not documents:
        raise ValueError(
            "Schema documents must not be empty."
        )

    if batch_size < 1:
        raise ValueError(
            "Batch size must be positive."
        )

    fingerprint = generate_schema_fingerprint(
        documents
    )

    cached_index = load_cached_schema_index(
        documents=documents,
        fingerprint=fingerprint,
        cache_path=cache_path,
    )

    if cached_index is not None:
        return cached_index, True

    index = await build_schema_vector_index(
        documents=documents,
        batch_size=batch_size,
    )

    save_schema_index_cache(
        index=index,
        fingerprint=fingerprint,
        cache_path=cache_path,
    )

    return index, False

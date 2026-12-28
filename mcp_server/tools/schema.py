from typing import Literal

from app.services.schema_service import (
    load_enriched_schema_catalog,
)

from app.services.schema_index_service import (
    build_schema_documents,
    load_or_build_schema_vector_index,
)

from app.services.schema_linking_service import (
    lexical_schema_linking,
    semantic_schema_linking,
    hybrid_schema_linking,
)

async def search_schema(
    question: str,
    method: Literal[
        "lexical",
        "semantic",
        "hybrid",
    ] = "semantic",
    top_k_tables: int = 3,
    top_k_columns: int = 3,
) -> dict:
    """
    Search the banking database schema for tables and
    columns relevant to a natural language question.

    Use this tool before generating SQL to identify
    candidate tables and columns.

    Args:
        question: Natural language database question.
        method: Schema linking method.
        top_k_tables: Maximum number of retrieved tables.
        top_k_columns: Maximum columns per table.
    """

    question = question.strip()

    if not question:
        raise ValueError("Question must not be empty.")

    if method not in ("lexical", "semantic", "hybrid"):
        raise ValueError("Unsupported schema linking method.")

    if top_k_tables < 1 or top_k_columns < 1:
        raise ValueError("Top-K values must be positive.")

    catalog = await load_enriched_schema_catalog()

    if not catalog:
        raise RuntimeError("Schema catalog is empty.")

    top_k_tables = min(top_k_tables, len(catalog))

    if method == "lexical":
        results = lexical_schema_linking(
            question=question,
            catalog=catalog,
            top_k_tables=top_k_tables,
            top_k_columns=top_k_columns,
        )

    else:
        documents = build_schema_documents(catalog)

        vector_index, _ = (
            await load_or_build_schema_vector_index(
                documents=documents,
                batch_size=len(documents),
            )
        )

        if method == "semantic":
            results = await semantic_schema_linking(
                question=question,
                vector_index=vector_index,
                top_k_tables=top_k_tables,
                top_k_columns=top_k_columns,
            )

        else:
            results = await hybrid_schema_linking(
                question=question,
                catalog=catalog,
                vector_index=vector_index,
                top_k_tables=top_k_tables,
                top_k_columns=top_k_columns,
            )

    return {
        "question": question,
        "method": method,
        "table_count": len(results),
        "results": results,
    }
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

from app.services.schema_graph_service import (
    build_schema_graph,
    find_join_paths,
    DEFAULT_MAX_HOPS,
    DEFAULT_MAX_PATHS,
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

async def get_table_schema(
    table_names: list[str],
) -> dict:
    """
    Retrieve detailed schema metadata for selected
    banking database tables.

    Use this tool after searching the schema to inspect
    relevant tables before generating SQL.

    The result includes columns, data types, business
    descriptions, synonyms, primary keys, foreign keys,
    and check constraints stored in the schema catalog.

    Args:
        table_names: Names of the database tables
            to inspect.
    """

    if not table_names:
        raise ValueError("At least one table name is required.")

    normalized_names = list(dict.fromkeys(
        table_name.strip()
        for table_name in table_names
        if table_name.strip()
    ))

    if not normalized_names:
        raise ValueError("Table names must not be empty.")

    catalog = await load_enriched_schema_catalog()

    if not catalog:
        raise RuntimeError("Schema catalog is empty.")

    tables = []
    unknown_tables = []

    for table_name in normalized_names:
        if table_name not in catalog:
            unknown_tables.append(table_name)
            continue

        tables.append(catalog[table_name])

    return {
        "requested_tables": normalized_names,
        "table_count": len(tables),
        "tables": tables,
        "unknown_tables": unknown_tables,
    }

async def find_schema_join_paths(
    source_table: str,
    target_table: str,
    max_hops: int = DEFAULT_MAX_HOPS,
    max_paths: int = DEFAULT_MAX_PATHS,
) -> dict:
    """
    Discover foreign key join paths between two
    banking database tables.

    Use this tool when generating SQL that requires
    multiple tables, especially when intermediate
    tables or join relationships are unclear.

    The tool returns candidate paths, bridge tables,
    and foreign key relationships.

    A shorter path is not necessarily the correct
    path for the business question.

    Args:
        source_table: Starting table name.
        target_table: Destination table name.
        max_hops: Maximum number of relationships
            in a path.
        max_paths: Maximum candidate paths to return.
    """

    source_table = source_table.strip()
    target_table = target_table.strip()

    if not source_table or not target_table:
        raise ValueError("Table names must not be empty.")

    if source_table == target_table:
        raise ValueError(
            "Source and target tables must be different."
        )

    if not 1 <= max_hops <= DEFAULT_MAX_HOPS:
        raise ValueError(
            f"max_hops must be between 1 and "
            f"{DEFAULT_MAX_HOPS}."
        )

    if not 1 <= max_paths <= DEFAULT_MAX_PATHS:
        raise ValueError(
            f"max_paths must be between 1 and "
            f"{DEFAULT_MAX_PATHS}."
        )

    catalog = await load_enriched_schema_catalog()

    if not catalog:
        raise RuntimeError("Schema catalog is empty.")

    graph = build_schema_graph(catalog)

    paths = find_join_paths(
        graph=graph,
        source_table=source_table,
        target_table=target_table,
        max_hops=max_hops,
        max_paths=max_paths,
    )

    return {
        "source_table": source_table,
        "target_table": target_table,
        "path_count": len(paths),
        "paths": paths,
    }
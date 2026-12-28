import asyncio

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
)


TOP_K_TABLES = 5
TOP_K_COLUMNS = 3


def print_results(
    title: str,
    results: list[dict],
):
    print(f"\n{'=' * 60}")
    print(title)
    print("=" * 60)

    if not results:
        print("No relevant schema found.")
        return

    for rank, table in enumerate(results, start=1):
        print(
            f"\n{rank}. {table['table_name']} "
            f"(score: {table['score']:.4f})"
        )

        print(
            f"   Table score: "
            f"{table['table_score']:.4f}"
        )

        for column in table["matched_columns"]:
            print(
                f"   - {column['column_name']}: "
                f"{column['score']:.4f}"
            )


async def main():
    question = input("Question: ").strip()

    if not question:
        print("Question must not be empty.")
        return

    catalog = await load_enriched_schema_catalog()

    print("\nSchema catalog loaded successfully.")
    print(f"Total tables: {len(catalog)}")

    documents = build_schema_documents(catalog)

    vector_index, cache_hit = (
        await load_or_build_schema_vector_index(
            documents=documents,
            batch_size=len(documents),
        )
    )

    print(f"Cache: {'HIT' if cache_hit else 'MISS'}")
    print(f"Embedding model: {vector_index['model']}")
    print(f"Dimensions: {vector_index['dimensions']}")
    print(f"Indexed documents: {vector_index['document_count']}")

    lexical_results = lexical_schema_linking(
        question=question,
        catalog=catalog,
        top_k_tables=TOP_K_TABLES,
        top_k_columns=TOP_K_COLUMNS,
    )

    print_results(
        "Lexical Schema Linking",
        lexical_results,
    )

    semantic_results = await semantic_schema_linking(
        question=question,
        vector_index=vector_index,
        top_k_tables=TOP_K_TABLES,
        top_k_columns=TOP_K_COLUMNS,
    )

    print_results(
        "Semantic Schema Linking",
        semantic_results,
    )


if __name__ == "__main__":
    asyncio.run(main())
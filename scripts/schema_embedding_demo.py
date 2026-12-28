import asyncio
import json

from app.services.schema_service import (
    load_enriched_schema_catalog,
)

from app.services.schema_linking_service import (
    build_schema_documents,
    load_or_build_schema_vector_index,
)

from shared.voyage import (
    generate_embeddings,
    EMBEDDING_MODEL,
)


async def main():

    catalog = await load_enriched_schema_catalog()

    documents = build_schema_documents(catalog)

    table_documents = [
        doc for doc in documents
        if doc["type"] == "table"
    ]

    column_documents = [
        doc for doc in documents
        if doc["type"] == "column"
    ]

    print("Schema documents generated successfully.")

    print(f"Table documents: {len(table_documents)}")
    print(f"Column documents: {len(column_documents)}")
    print(f"Total documents: {len(documents)}")

    print("\nExample table document:")

    print(json.dumps(
        table_documents[0],
        indent=2,
        ensure_ascii=False,
    ))

    print("\nExample column document:")

    example = next(
        doc for doc in column_documents
        if doc["id"] == "column:loans.outstanding_balance"
    )

    print(json.dumps(
        example,
        indent=2,
        ensure_ascii=False,
    ))

    print("\nLoading schema vector index...")

    vector_index, cache_hit = (
        await load_or_build_schema_vector_index(
            documents=documents,
            batch_size=len(documents),
        )
    )

    if cache_hit:
        print("Cache status: HIT")
    else:
        print("Cache status: MISS")

    print(f"Model: {vector_index['model']}")
    print(f"Dimensions: {vector_index['dimensions']}")
    print(f"Indexed documents: {vector_index['document_count']}")

    print("\nExample indexed document:")

    example = vector_index["documents"][0]

    preview = {
        **example,
        "embedding": example["embedding"][:5],
    }

    print(json.dumps(
        preview,
        indent=2,
        ensure_ascii=False,
    ))


if __name__ == "__main__":
    asyncio.run(main())
import asyncio
import json

from app.services.schema_service import (
    load_enriched_schema_catalog,
)
from app.services.schema_linking_service import (
    lexical_schema_linking,
)


async def main():
    catalog = await load_enriched_schema_catalog()

    print("Schema catalog loaded successfully.")
    print(f"Total tables: {len(catalog)}")

    question = input("\nQuestion: ")

    results = lexical_schema_linking(
        question=question,
        catalog=catalog,
        top_k_tables=5,
        top_k_columns=5,
    )

    print("\nLexical Schema Linking Results:")

    print(
        json.dumps(
            results,
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
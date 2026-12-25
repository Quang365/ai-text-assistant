import asyncio
import json

from app.services.schema_service import (
    load_enriched_schema_catalog
)


async def main():
    catalog = await load_enriched_schema_catalog()

    total_tables = len(catalog)

    total_columns = sum(
        len(table["columns"])
        for table in catalog.values()
    )

    described_tables = sum(
        bool(table.get("description"))
        for table in catalog.values()
    )

    described_columns = sum(
        bool(column.get("description"))
        for table in catalog.values()
        for column in table["columns"]
    )

    total_foreign_keys = sum(
        len(table["foreign_keys"])
        for table in catalog.values()
    )

    print("Enriched schema catalog loaded successfully.")

    print(f"Total tables: {total_tables}")
    print(f"Total columns: {total_columns}")
    print(f"Total foreign keys: {total_foreign_keys}")

    print(
        f"Tables with descriptions: "
        f"{described_tables}/{total_tables}"
    )

    print(
        f"Columns with descriptions: "
        f"{described_columns}/{total_columns}"
    )

    print("\nExample enriched schema: loans")

    print(json.dumps(
        catalog["loans"],
        indent=2,
        ensure_ascii=False
    ))


if __name__ == "__main__":
    asyncio.run(main())
import asyncio
import json

from app.services.schema_service import (
    load_schema_catalog
)


async def main():
    catalog = await load_schema_catalog()

    total_tables = len(catalog)

    total_columns = sum(
        len(table["columns"])
        for table in catalog.values()
    )

    total_foreign_keys = sum(
        len(table["foreign_keys"])
        for table in catalog.values()
    )

    print("Schema catalog loaded successfully.")

    print(f"Total tables: {total_tables}")
    print(f"Total columns: {total_columns}")
    print(f"Total foreign keys: {total_foreign_keys}")

    print("\nAvailable tables:")

    for table_name, table in catalog.items():
        print(
            f"- {table_name}: "
            f"{len(table['columns'])} columns, "
            f"{len(table['foreign_keys'])} foreign keys"
        )

    print("\nExample schema: accounts")

    print(json.dumps(
        catalog["accounts"],
        indent=2,
        ensure_ascii=False
    ))


if __name__ == "__main__":
    asyncio.run(main())
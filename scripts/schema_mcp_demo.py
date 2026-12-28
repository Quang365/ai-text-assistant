import asyncio
import json

from app.services.mcp_service import (
    create_mcp_session,
    list_tools,
    call_tool,
    normalize_tool_result,
)


async def main():
    question = input("Question: ").strip()

    method = (
        input("Method [semantic]: ").strip()
        or "semantic"
    )

    async with create_mcp_session() as session:
        tools = await list_tools(session)

        print("\nAvailable tools:")

        for tool in tools:
            print(f"- {tool.name}")

        print("\nCalling schema search tool...")

        result = await call_tool(
            session,
            "search_schema",
            {
                "question": question,
                "method": method,
                "top_k_tables": 3,
                "top_k_columns": 3,
            },
        )

        print(f"\nIs error: {result.is_error}")

        data = normalize_tool_result(result)

        print("\nTool result:")

        print(json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
        ))

        print("\n" + "=" * 60)
        print("Table Schema Inspection")
        print("=" * 60)

        table_input = input(
            "Tables to inspect (comma-separated): "
        ).strip()

        table_names = [
            table_name.strip()
            for table_name in table_input.split(",")
            if table_name.strip()
        ]

        if not table_names:
            print("No tables selected.")
            return

        schema_result = await call_tool(
            session,
            "get_table_schema",
            {
                "table_names": table_names,
            },
        )

        print(f"\nIs error: {schema_result.is_error}")

        schema_data = normalize_tool_result(
            schema_result
        )

        print("\nTable schema:")

        print(json.dumps(
            schema_data,
            indent=2,
            ensure_ascii=False,
        ))


if __name__ == "__main__":
    asyncio.run(main())
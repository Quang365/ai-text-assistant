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


if __name__ == "__main__":
    asyncio.run(main())
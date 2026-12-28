
import asyncio
import json

from app.services.mcp_service import (
    create_multi_mcp_sessions,
    discover_tools,
    route_tool_call,
    normalize_tool_result
)


TEST_CASES = [
    (
        "count_words",
        {"text": "Hello from multiple MCP servers"}
    ),
    (
        "search_customers",
        {"customer_name": "Customer 12"}
    ),
    (
        "get_customer_accounts",
        {"customer_id": 12}
    ),
    (
        "get_customer_financial_summary",
        {"customer_id": 12}
    ),
    (
        "get_customer_loans",
        {"customer_id": 12}
    )
]


async def main():
    async with create_multi_mcp_sessions() as sessions:

        tools, tool_registry = await discover_tools(sessions)

        print(f"Total tools: {len(tools)}")

        for name, arguments in TEST_CASES:
            print("\n" + "=" * 60)
            print(f"Tool: {name}")
            print(f"Arguments: {arguments}")

            result = await route_tool_call(
                sessions,
                tool_registry,
                name,
                arguments
            )

            if result.is_error:
                raise RuntimeError(
                    f"Tool execution failed: {name}"
                )

            normalized = normalize_tool_result(result)

            print(f"Result type: {type(normalized).__name__}")

            print(json.dumps(
                normalized,
                indent=2,
                ensure_ascii=False
            ))

    print("\nAll MCP sessions closed successfully.")


if __name__ == "__main__":
    asyncio.run(main())

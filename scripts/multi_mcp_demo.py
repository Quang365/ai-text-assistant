
import asyncio
import json

from app.services.mcp_service import (
    create_multi_mcp_sessions,
    discover_tools,
    route_tool_call
)


async def main():
    async with create_multi_mcp_sessions() as sessions:

        print("MCP sessions initialized successfully.")

        # Discover tools from all MCP servers
        tools, tool_registry = await discover_tools(sessions)

        print(f"\nTotal tools: {len(tools)}")

        print("\nTool registry:")
        print(json.dumps(tool_registry, indent=2))

        # Execute Python tool without specifying server
        python_result = await route_tool_call(
            sessions,
            tool_registry,
            "count_words",
            {"text": "Hello from multiple MCP servers"}
        )

        print("\nPython tool result:")
        print(python_result.model_dump_json(indent=2))

        # Execute banking tool without specifying server
        banking_result = await route_tool_call(
            sessions,
            tool_registry,
            "get_customer_financial_summary",
            {"customer_id": 12}
        )

        print("\nBanking tool result:")
        print(banking_result.model_dump_json(indent=2))

        if python_result.is_error or banking_result.is_error:
            raise RuntimeError("MCP tool execution failed.")

    print("\nAll MCP sessions closed successfully.")


if __name__ == "__main__":
    asyncio.run(main())

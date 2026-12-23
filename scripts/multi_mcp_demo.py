
import asyncio

from app.services.mcp_service import (
    create_multi_mcp_sessions,
    list_tools,
    call_tool
)


async def main():
    async with create_multi_mcp_sessions() as sessions:
        print("MCP sessions initialized successfully.")

        total_tools = 0

        for server_name, session in sessions.items():
            tools = await list_tools(session)

            print(f"\nServer: {server_name}")

            for tool in tools:
                print(f"- {tool.name}")

            total_tools += len(tools)

        print(f"\nTotal tools: {total_tools}")

        # Test Python MCP Server
        python_result = await call_tool(
            sessions["python"],
            "count_words",
            {"text": "Hello from multiple MCP servers"}
        )

        print("\nPython tool result:")
        print(python_result.model_dump_json(indent=2))

        # Test Google MCP Toolbox
        banking_result = await call_tool(
            sessions["banking"],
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

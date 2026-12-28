
import asyncio

from app.services.mcp_service import (
    MCP_TOOLBOX_URL,
    create_http_mcp_session,
    list_tools,
    call_tool
)


async def main():
    async with create_http_mcp_session(
        MCP_TOOLBOX_URL
    ) as session:

        tools = await list_tools(session)

        print("Available tools:")

        for tool in tools:
            print(f"- {tool.name}")

        result = await call_tool(
            session,
            "get_customer_financial_summary",
            {"customer_id": 12}
        )

        print("\nTool result:")
        print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    asyncio.run(main())

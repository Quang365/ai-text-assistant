import asyncio
import json

from app.services.mcp_service import (
    create_http_mcp_session,
    list_tools,
)


TEXT_TO_SQL_URL = (
    "http://localhost:5000/mcp/text-to-sql-tools"
)


async def main():
    async with create_http_mcp_session(
        TEXT_TO_SQL_URL
    ) as session:

        print("MCP session initialized successfully.")

        tools = await list_tools(session)

        print("\nAvailable tools:")

        for tool in tools:
            print(f"\nTool: {tool.name}")
            print(f"Description: {tool.description}")

            print("Input schema:")
            print(
                json.dumps(
                    tool.input_schema,
                    indent=2
                )
            )

        print(f"\nTotal tools: {len(tools)}")


if __name__ == "__main__":
    asyncio.run(main())
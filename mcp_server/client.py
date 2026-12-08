import asyncio

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    server_params = StdioServerParameters(
        command="python",
        args=["mcp_server/server.py"],
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:

            # Initialize the connection
            await session.initialize()

            # Discover available tools
            tools = await session.list_tools()

            print("Available tools:")
            for tool in tools.tools:
                print(f"- {tool.name}: {tool.description}")

            # Call a tool
            result = await session.call_tool(
                "summarize_text",
                arguments={
                    "text": (
                        "Artificial intelligence is changing many industries. "
                        "It can automate repetitive tasks, help people analyze data, "
                        "and support decision-making. However, AI systems still need "
                        "careful evaluation because they can make mistakes."
                    ),
                },
            )

            print("\nTool result:")
            print(result)


if __name__ == "__main__":
    asyncio.run(main())
import asyncio
import json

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
                "generate_embedding",
                arguments={
                    "text": "Artificial intelligence is transforming the world.",
                    "input_type": "query",
                },
            )

            print("Embedding result:")
            print("Is error:", result.is_error)

            if result.is_error:
                print("Embedding generation failed.")

            elif result.content:
                data = json.loads(result.content[0].text)

                print("Model:", data["model"])
                print("Dimensions:", data["dimensions"])
                print("Actual vector length:", len(data["embedding"]))
                print("Data type:", type(data["embedding"][0]))
                print("First 5 values:", data["embedding"][:5])

            else:
                print("No content returned.")

if __name__ == "__main__":
    asyncio.run(main())
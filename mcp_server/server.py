from mcp.server.mcpserver import MCPServer

# Tạo MCP Server
mcp = MCPServer("AI Text Assistant")

@mcp.tool()
def count_words(text: str) -> dict[str, int]:
    """
    Count the number of words in input text.

    Args:
        text: The text to cound words from.
    """
    words = text.split()
    return {"word_count": len(words)}

if __name__ == "__main__":
    mcp.run(transport="stdio")

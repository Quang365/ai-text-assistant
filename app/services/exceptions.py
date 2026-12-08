class MCPError(Exception):
    """Raised when an MCP operation fails."""
    pass

class MCPConnectionError(Exception):
    """Raised when connection to the MCP Server fails."""
    pass
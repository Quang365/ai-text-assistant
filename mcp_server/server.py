import os
from pathlib import Path

from openai import AsyncOpenAI
from dotenv import load_dotenv
from mcp.server.mcpserver import MCPServer

from mcp_server.tools.schema import (
    search_schema,
    get_table_schema,
    find_schema_join_paths,
)
from mcp_server.tools.weather import fetch_weather
from shared.openrouter import call_with_retry, LLMError
from shared.voyage import (
    generate_embeddings,
    EMBEDDING_MODEL,
)

# Load .env from the project root
env_path = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(env_path)

api_key = os.getenv("OPENROUTER_API_KEY")
model = os.getenv("OPENROUTER_MODEL")

if not api_key:
    raise RuntimeError("OPENROUTER_API_KEY is missing from .env")

if not model:
    raise RuntimeError("OPENROUTER_MODEL is missing from .env")

client = AsyncOpenAI(
    api_key=api_key,
    base_url="https://openrouter.ai/api/v1",
    timeout=30.0,
    max_retries=0
)

# Create MCP Server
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

@mcp.tool()
async def summarize_text(text: str) -> str:
    """Summarize the provided text using an LLM."""

    response = await call_with_retry(
        lambda: client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "Summarize the user's text clearly and concisely."
                },
                {"role": "user", "content": text},
            ],
            max_tokens=300,
        )
    )

    if not response.choices:
        raise LLMError("The model returned no choices.")

    summary = response.choices[0].message.content

    if not summary:
        raise LLMError("The model returned an empty summary.")

    return summary

@mcp.tool()
async def generate_embedding(
    text: str,
    input_type: str = "query",
) -> dict:
    """
    Generate an embedding vector for the provided text.

    Args:
        text: Text to embed.
        input_type: Either 'query' or 'passage'.
    """

    if input_type not in {"query", "passage"}:
        raise ValueError(
            "input_type must be 'query' or 'passage'."
        )

    voyage_input_type = (
        "document"
        if input_type == "passage"
        else "query"
    )

    embeddings = await generate_embeddings(
        texts=[text],
        input_type=voyage_input_type,
        batch_size=1,
    )

    embedding = embeddings[0]

    return {
        "model": EMBEDDING_MODEL,
        "dimensions": len(embedding),
        "embedding": embedding,
    }

@mcp.tool()
async def get_weather(city: str) -> dict:
    """
    Get current weather information for a city.

    Args:
        city: Name of the city.
    """
    return await fetch_weather(city)

# Register schema linking tools
mcp.tool()(search_schema)
mcp.tool()(get_table_schema)
mcp.tool()(find_schema_join_paths)

if __name__ == "__main__":
    mcp.run(transport="stdio")

import asyncio
import os
from openai import (
    AsyncOpenAI,
    APIStatusError,
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
)
from pathlib import Path

from dotenv import load_dotenv
from mcp.server.mcpserver import MCPServer
from mcp_server.tools.weather import fetch_weather

# Load .env from the project root
env_path = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(env_path)

api_key = os.getenv("OPENROUTER_API_KEY")
model = os.getenv("OPENROUTER_MODEL")
embedding_model = os.getenv("OPENROUTER_EMBEDDING_MODEL")

if not api_key:
    raise RuntimeError("OPENROUTER_API_KEY is missing from .env")

if not model:
    raise RuntimeError("OPENROUTER_MODEL is missing from .env")

if not embedding_model:
    raise RuntimeError("OPENROUTER_EMBEDDING_MODEL is missing from .env")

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
    try:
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

        summary = response.choices[0].message.content
        if not summary:
            raise RuntimeError("The model returned an empty summary.")

        return summary

    except Exception:
        raise

@mcp.tool()
async def generate_embedding(
    text: str,
    input_type: str = "query",
) -> dict:
    """Generate an embedding vector for the provided text."""

    if input_type not in ["query", "passage"]:
        raise ValueError("input_type must be 'query' or 'passage'.")

    response = await call_with_retry(
        lambda: client.embeddings.create(
            model=embedding_model,
            input=text,
        )
    )

    embedding = response.data[0].embedding

    return {
        "model": embedding_model,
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

async def call_with_retry(request_func, max_retries=3):
    for attempt in range(max_retries):
        try:
            return await request_func()

        except (AuthenticationError, APIStatusError) as exc:
            if isinstance(exc, AuthenticationError):
                raise RuntimeError("Invalid OpenRouter API key.") from exc

            if exc.status_code not in (429, 500, 502, 503, 504):
                raise RuntimeError(
                    f"OpenRouter API error: {exc.status_code}"
                ) from exc

            if attempt == max_retries - 1:
                raise RuntimeError("OpenRouter service is unavailable.") from exc

        except (APIConnectionError, APITimeoutError) as exc:
            if attempt == max_retries - 1:
                raise RuntimeError("Could not connect to OpenRouter.") from exc

        await asyncio.sleep(2 ** attempt)

if __name__ == "__main__":
    mcp.run(transport="stdio")

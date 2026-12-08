import sys
import traceback
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI
from mcp.server.mcpserver import MCPServer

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
        response = await client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "Summarize the user's text clearly and concisely.",
                },
                {"role": "user", "content": text},
            ],
            max_tokens=300,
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

    response = await client.embeddings.create(
        model=embedding_model,
        input=text,
        extra_body={
            "input_type": input_type,
        },
    )

    embedding = response.data[0].embedding

    return {
        "model": embedding_model,
        "dimensions": len(embedding),
        "embedding": embedding,
    }

if __name__ == "__main__":
    mcp.run(transport="stdio")

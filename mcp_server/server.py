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

if not api_key:
    raise RuntimeError("OPENROUTER_API_KEY is missing from .env")

if not model:
    raise RuntimeError("OPENROUTER_MODEL is missing from .env")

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

if __name__ == "__main__":
    mcp.run(transport="stdio")

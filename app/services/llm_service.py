import math
import os

from dotenv import load_dotenv
from openai import AsyncOpenAI
from mcp.types import Tool
from shared.openrouter import call_with_retry, LLMError

load_dotenv()

client = AsyncOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    timeout=30.0,
    max_retries=0
)

MODEL = os.getenv("OPENROUTER_MODEL")

async def chat_completion(messages: list, tools: list):
    response = await call_with_retry(
        lambda: client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto"
        )
    )

    if not response.choices:
        raise LLMError("The model returned no choices.")

    return response.choices[0].message


def convert_mcp_tools(tools: list[Tool]) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": (tool.description or "").strip(),
                "parameters": tool.input_schema
            }
        }
        for tool in tools
    ]
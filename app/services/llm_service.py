import os

from dotenv import load_dotenv
from openai import AsyncOpenAI
from mcp.types import Tool

load_dotenv()

client = AsyncOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    timeout=30.0,
    max_retries=0
)

MODEL = os.getenv("OPENROUTER_MODEL")


async def chat_completion(messages: list, tools: list):
    response = await client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=tools,
        tool_choice="auto"
    )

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
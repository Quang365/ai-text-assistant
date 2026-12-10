import json
import time

from app.services.llm_service import chat_completion, convert_mcp_tools
from app.services.mcp_service import create_mcp_session, list_tools, call_tool


MAX_ITERATIONS = 5

SYSTEM_PROMPT = (
    "You are a helpful text assistant. "
    "Use available tools when appropriate. "
    "Do not fabricate tool results."
)


async def run_agent(user_message: str) -> str:
    async with create_mcp_session() as session:

        mcp_tools = await list_tools(session)
        tools = convert_mcp_tools(mcp_tools)

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": user_message
            }
        ]

        for i in range(MAX_ITERATIONS):
            print(f"Iteration {i + 1}")

            message = await chat_completion(
                messages,
                tools
            )

            if not message.tool_calls:
                return message.content or ""

            messages.append(
                message.model_dump(exclude_none=True)
            )

            for tool_call in message.tool_calls:
                name = tool_call.function.name

                arguments = json.loads(
                    tool_call.function.arguments
                )

                print(f"Calling tool: {name}")

                result = await call_tool(
                    session,
                    name,
                    arguments
                )

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": format_tool_result(result)
                })

        raise RuntimeError(
            "Agent exceeded maximum iterations."
        )

def format_tool_result(result) -> str:
    if result.is_error:
        return result.model_dump_json(exclude_none=True)

    if result.structured_content is not None:
        data = result.structured_content
    else:
        try:
            data = json.loads(result.content[0].text)
        except (IndexError, AttributeError, json.JSONDecodeError):
            return result.model_dump_json(exclude_none=True)

    if isinstance(data, dict) and isinstance(data.get("embedding"), list):
        return json.dumps({
            "status": "success",
            "model": data.get("model"),
            "dimensions": len(data["embedding"]),
            "message": "Embedding generated successfully."
        })

    return json.dumps(data)
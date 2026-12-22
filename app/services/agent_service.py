import json

from app.services.llm_service import chat_completion, convert_mcp_tools
from app.services.mcp_service import create_mcp_session, list_tools, call_tool
from app.services.exceptions import AgentError


MAX_ITERATIONS = 5

SYSTEM_PROMPT = (
    "You are a helpful text assistant. "
    "Use available tools when appropriate. "
    "Do not fabricate tool results. "
    "If a tool fails, try to correct the issue "
    "when possible, otherwise explain the failure."
)


async def run_agent(user_message: str) -> str:
    async with create_mcp_session() as session:

        mcp_tools = await list_tools(session)
        tools = convert_mcp_tools(mcp_tools)

        available_tools = {
            tool.name for tool in mcp_tools
        }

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
                if not message.content or not message.content.strip():
                    raise AgentError(
                        "The agent returned an empty response."
                    )

                return message.content

            messages.append(
                message.model_dump(exclude_none=True)
            )

            for tool_call in message.tool_calls:
                name = tool_call.function.name

                if name not in available_tools:
                    content = json.dumps({
                        "error": f"Unknown tool: {name}"
                    })

                else:
                    try:
                        arguments = json.loads(
                            tool_call.function.arguments
                        )

                        if not isinstance(arguments, dict):
                            raise ValueError(
                                "Arguments must be a JSON object."
                            )

                    except (ValueError, TypeError):
                        content = json.dumps({
                            "error": "Invalid tool arguments."
                        })

                    else:
                        print(f"Calling tool: {name}")

                        result = await call_tool(
                            session,
                            name,
                            arguments
                        )

                        content = format_tool_result(result)

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": content
                })

        raise AgentError(
            "Agent exceeded maximum iterations."
        )

def format_tool_result(result) -> str:
    if result.is_error:
        return json.dumps({
            "status": "error",
            "message": result.model_dump_json(
                exclude_none=True
            )
        })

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
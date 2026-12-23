
import json

from app.services.llm_service import (
    chat_completion,
    convert_mcp_tools
)

from app.services.mcp_service import (
    create_multi_mcp_sessions,
    discover_tools,
    route_tool_call,
    normalize_tool_result
)

from app.services.exceptions import AgentError


MAX_ITERATIONS = 5

SYSTEM_PROMPT = (
    "You are a helpful AI assistant. "
    "Use available tools when appropriate. "
    "Do not fabricate tool results. "
    "Use banking tools to retrieve banking information. "
    "The banking database contains synthetic demonstration data. "
    "When a customer name is provided, use search_customers "
    "to identify the customer before retrieving their records. "
    "When a customer ID is explicitly provided, use it directly. "
    "If multiple customers match a search, prefer an exact "
    "name match when available. "
    "Use the results of previous tool calls as arguments "
    "for subsequent tool calls when necessary. "
    "Do not ask for information that can be retrieved "
    "using available tools. "
    "Ask for clarification only when necessary. "
    "If a tool fails, try to correct the issue "
    "when possible, otherwise explain the failure."
)


async def run_agent(user_message: str) -> str:
    async with create_multi_mcp_sessions() as sessions:

        mcp_tools, tool_registry = await discover_tools(
            sessions
        )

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

                if name not in tool_registry:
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
                        server_name = tool_registry[name]

                        print(
                            f"Calling tool: {name} "
                            f"(server: {server_name})"
                        )

                        result = await route_tool_call(
                            sessions,
                            tool_registry,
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
            "message": normalize_tool_result(result)
        }, ensure_ascii=False)

    data = normalize_tool_result(result)

    # Avoid sending large embedding vectors to the LLM
    if isinstance(data, dict) and isinstance(
        data.get("embedding"), list
    ):
        return json.dumps({
            "status": "success",
            "model": data.get("model"),
            "dimensions": len(data["embedding"]),
            "message": "Embedding generated successfully."
        })

    return json.dumps(
        data,
        ensure_ascii=False
    )

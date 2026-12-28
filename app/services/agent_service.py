
import json
from typing import Literal

from app.services.llm_service import (
    chat_completion,
    convert_mcp_tools
)

from app.services.mcp_service import (
    create_multi_mcp_sessions,
    create_text_to_sql_sessions,
    create_schema_linking_sessions,
    discover_tools,
    route_tool_call,
    normalize_tool_result,
)

from app.services.sql_guard import (
    prepare_sql,
    SQLValidationError,
    MAX_RESULT_ROWS,
)

from app.services.exceptions import AgentError

AgentMode = Literal[
    "default",
    "text_to_sql",
    "schema_linking",
]

MAX_ITERATIONS = 5
SCHEMA_LINKING_MAX_ITERATIONS = 10

SCHEMA_LINKING_TOOLS = {
    "search_schema",
    "get_table_schema",
    "find_schema_join_paths",
    "execute_sql",
}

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

TEXT_TO_SQL_SYSTEM_PROMPT = (
    "You are a Text-to-SQL assistant for a synthetic "
    "PostgreSQL banking database. "
    "Use available database tools to answer questions. "
    "Do not fabricate database records or query results. "
    "Before generating SQL, discover available tables "
    "and inspect the schemas of relevant tables. "
    "Use actual table names, column names, data types, "
    "and foreign key relationships from the schema. "
    "Generate read-only SELECT queries only. "
    "Use explicit column names instead of SELECT *. "
    "Use SQL aggregation when the user asks for totals, "
    "counts, averages, or other database-wide statistics. "
    "If a query fails, inspect the error, correct the SQL, "
    "and retry when appropriate. "
    "Do not attempt to bypass SQL validation or database "
    "permissions. "
    "Answer based only on returned database results. "
    "Do not claim that a limited result contains every "
    "matching record. "
    "All monetary amounts are in VND. "
    "Ask for clarification if the question is ambiguous."
    "If a tool result has row_limit_reached set to true, "
    "explicitly state that the result may be incomplete. "
    "Report the number of returned rows without treating "
    "it as the total number of matching database records. "
)

SCHEMA_LINKING_SYSTEM_PROMPT = """
You are a schema-aware Text-to-SQL agent for a
synthetic banking database.

Your task is to answer natural language database
questions using the available tools.

Schema discovery:

- Use search_schema to identify candidate tables
  and columns relevant to the user's question.
- Use semantic schema linking by default.
- Search results are candidates, not confirmed
  requirements.
- Select only tables relevant to the question.
- Use get_table_schema to inspect selected tables,
  including their columns, data types, constraints,
  and business descriptions.

Relationship discovery:

- For queries involving multiple tables, use
  find_schema_join_paths when join relationships
  or intermediate tables are unclear.
- A shorter join path is not necessarily the
  correct business relationship.
- Inspect any additional bridge tables when needed.
- Do not join unrelated tables merely because they
  appeared in the schema search results.

SQL generation:

- Generate read-only PostgreSQL SELECT queries.
- Use only verified table and column names.
- Respect data types and check constraints.
- Use explicit column names instead of SELECT *.
- Apply aggregation, filtering, and joins according
  to the user's question.
- Avoid duplicate counting caused by unnecessary joins.
- Banking monetary amounts are expressed in VND.

Execution:

- Execute SQL using execute_sql.
- If execution fails, inspect the error and correct
  the query when possible.
- Ask for clarification when the business meaning
  of the question is ambiguous.
- Never fabricate database results.
- Base the final answer on actual query results.
- If row_limit_reached is true, explicitly state
  that the returned result may be incomplete.
- Do not treat the number of returned rows as the
  total number of matching database records.
"""

async def run_agent(
    user_message: str,
    mode: AgentMode = "default",
    *,
    trace: dict | None = None,
    iteration_limit: int | None = None,
) -> str:

    if iteration_limit is not None and iteration_limit < 1:
        raise ValueError(
            "Iteration limit must be positive."
        )

    if trace is not None:
        trace.update({
            "mode": mode,
            "iterations": 0,
            "tool_calls": [],
            "sql_executions": [],
        })

    if mode == "default":
        session_context = create_multi_mcp_sessions()
        system_prompt = SYSTEM_PROMPT

    elif mode == "text_to_sql":
        session_context = create_text_to_sql_sessions()
        system_prompt = TEXT_TO_SQL_SYSTEM_PROMPT

    elif mode == "schema_linking":
        session_context = create_schema_linking_sessions()
        system_prompt = SCHEMA_LINKING_SYSTEM_PROMPT

    else:
        raise AgentError(
            f"Unsupported agent mode: {mode}"
        )

    async with session_context as sessions:

        mcp_tools, tool_registry = await discover_tools(
            sessions
        )

        if mode == "schema_linking":
            mcp_tools = [
                tool
                for tool in mcp_tools
                if tool.name in SCHEMA_LINKING_TOOLS
            ]

            tool_registry = {
                name: server
                for name, server in tool_registry.items()
                if name in SCHEMA_LINKING_TOOLS
            }

            discovered_names = {
                tool.name
                for tool in mcp_tools
            }

            missing_tools = (
                SCHEMA_LINKING_TOOLS - discovered_names
            )

            if missing_tools:
                raise AgentError(
                    f"Required schema tools unavailable: "
                    f"{', '.join(sorted(missing_tools))}"
                )

        tools = convert_mcp_tools(mcp_tools)

        messages = [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_message
            }
        ]

        max_iterations = (
            SCHEMA_LINKING_MAX_ITERATIONS
            if mode == "schema_linking"
            else MAX_ITERATIONS
        )

        if iteration_limit is not None:
            max_iterations = iteration_limit

        for i in range(max_iterations):
            print(f"Iteration {i + 1}")

            if trace is not None:
                trace["iterations"] = i + 1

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

                if trace is not None:
                    trace["tool_calls"].append({
                        "iteration": i + 1,
                        "name": name,
                        "server": tool_registry.get(name),
                    })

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

                        sql_execution = None

                        if (
                            trace is not None
                            and mode in ("text_to_sql", "schema_linking")
                            and name == "execute_sql"
                        ):
                            sql_execution = {
                                "original_sql": arguments.get("sql"),
                                "validated_sql": None,
                                "is_error": True,
                                "result": None,
                                "error": None,
                            }

                            trace["sql_executions"].append(
                                sql_execution
                            )

                        try:
                            if (
                                    mode in ("text_to_sql", "schema_linking")
                                    and name == "execute_sql"
                                ):
                                arguments = {
                                    **arguments,
                                    "sql": prepare_sql(
                                        arguments.get("sql")
                                    )
                                }

                                print(f"Validated SQL: {arguments['sql']}")

                                if sql_execution is not None:
                                    sql_execution["validated_sql"] = arguments["sql"]

                            result = await route_tool_call(
                                sessions,
                                tool_registry,
                                name,
                                arguments
                            )

                            if sql_execution is not None:
                                data = normalize_tool_result(result)

                                sql_execution["is_error"] = result.is_error

                                if result.is_error:
                                    sql_execution["error"] = data
                                else:
                                    sql_execution["result"] = data

                            content = format_tool_result(result)

                            if (
                                mode in ("text_to_sql", "schema_linking")
                                and name == "execute_sql"
                                and not result.is_error
                            ):
                                data = normalize_tool_result(result)

                                if isinstance(data, list):
                                    row_count = len(data)

                                elif isinstance(data, dict):
                                    row_count = 1

                                else:
                                    row_count = None

                                content = json.dumps({
                                    "data": data,
                                    "returned_rows": row_count,
                                    "maximum_rows": MAX_RESULT_ROWS,
                                    "row_limit_reached": (
                                        row_count is not None
                                        and row_count >= MAX_RESULT_ROWS
                                    )
                                }, ensure_ascii=False)

                        except SQLValidationError as exc:
                            if sql_execution is not None:
                                sql_execution["error"] = str(exc)

                            content = json.dumps({
                                "status": "error",
                                "message": f"SQL validation failed: {exc}"
                            })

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

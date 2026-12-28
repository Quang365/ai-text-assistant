import json
import pytest

from contextlib import asynccontextmanager
from pglast import parse_sql
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call

from app.services.agent_service import (
    run_agent,
    format_tool_result,
    MAX_ITERATIONS,
)
from app.services.exceptions import (
    AgentError,
    MCPError,
    MCPConnectionError,
)

from app.services.sql_guard import (
    MAX_RESULT_ROWS,
    prepare_sql,
)

from shared.openrouter import LLMError


# ==================================================
# Fixtures and helpers
# ==================================================

@pytest.fixture
def mock_agent(monkeypatch):
    sessions = {
        "python": MagicMock(),
        "banking": MagicMock()
    }

    @asynccontextmanager
    async def mock_sessions():
        yield sessions

    tool = MagicMock()
    tool.name = "count_words"
    tool.description = "Count words in text"
    tool.input_schema = {
        "type": "object",
        "properties": {
            "text": {"type": "string"}
        },
        "required": ["text"]
    }

    tool_registry = {
        "count_words": "python"
    }

    mock_discover_tools = AsyncMock(
        return_value=([tool], tool_registry)
    )

    mock_route_tool_call = AsyncMock()
    mock_chat = AsyncMock()

    monkeypatch.setattr(
        "app.services.agent_service.create_multi_mcp_sessions",
        mock_sessions
    )
    monkeypatch.setattr(
        "app.services.agent_service.discover_tools",
        mock_discover_tools
    )
    monkeypatch.setattr(
        "app.services.agent_service.route_tool_call",
        mock_route_tool_call
    )
    monkeypatch.setattr(
        "app.services.agent_service.chat_completion",
        mock_chat
    )

    return sessions, mock_chat, mock_route_tool_call


@pytest.fixture
def mock_multi_agent(monkeypatch):
    python_session = AsyncMock()
    banking_session = AsyncMock()

    sessions = {
        "python": python_session,
        "banking": banking_session
    }

    @asynccontextmanager
    async def mock_sessions():
        yield sessions

    def make_tool(name, description, parameter, parameter_type):
        return SimpleNamespace(
            name=name,
            description=description,
            input_schema={
                "type": "object",
                "properties": {
                    parameter: {"type": parameter_type}
                },
                "required": [parameter]
            }
        )

    python_session.list_tools.return_value = SimpleNamespace(
        tools=[
            make_tool(
                "count_words",
                "Count words in text",
                "text",
                "string"
            )
        ]
    )

    banking_session.list_tools.return_value = SimpleNamespace(
        tools=[
            make_tool(
                "search_customers",
                "Search customers by name",
                "customer_name",
                "string"
            ),
            make_tool(
                "get_customer_accounts",
                "Get customer bank accounts",
                "customer_id",
                "integer"
            )
        ]
    )

    mock_chat = AsyncMock()

    monkeypatch.setattr(
        "app.services.agent_service.create_multi_mcp_sessions",
        mock_sessions
    )

    monkeypatch.setattr(
        "app.services.agent_service.chat_completion",
        mock_chat
    )

    return sessions, mock_chat


def make_message(content=None, tool_calls=None):
    message = MagicMock()
    message.content = content
    message.tool_calls = tool_calls

    message.model_dump.return_value = {
        "role": "assistant",
        "content": content
    }

    return message


def make_tool_call(
    name="count_words",
    arguments='{"text": "Hello world"}',
    call_id="call_1"
):
    tool_call = MagicMock()
    tool_call.id = call_id
    tool_call.function.name = name
    tool_call.function.arguments = arguments

    return tool_call


def make_tool_result(data, is_error=False):
    result = MagicMock()
    result.is_error = is_error
    result.structured_content = data
    result.model_dump_json.return_value = json.dumps(data)

    return result


def make_toolbox_result(records, is_error=False):
    result = MagicMock()

    result.is_error = is_error
    result.structured_content = None

    result.content = [
        SimpleNamespace(
            type="text",
            text=json.dumps(record)
        )
        for record in records
    ]

    return result

@pytest.fixture
def mock_text_to_sql_agent(monkeypatch):
    session = MagicMock()

    sessions = {
        "text_to_sql": session
    }

    @asynccontextmanager
    async def mock_sessions():
        yield sessions

    list_tables_tool = MagicMock()
    list_tables_tool.name = "list_tables"
    list_tables_tool.description = "Discover database schema"
    list_tables_tool.input_schema = {
        "type": "object",
        "properties": {
            "output_format": {
                "type": "string"
            },
            "table_names": {
                "type": "string"
            }
        },
        "required": []
    }

    execute_sql_tool = MagicMock()
    execute_sql_tool.name = "execute_sql"
    execute_sql_tool.description = "Execute read-only SQL"
    execute_sql_tool.input_schema = {
        "type": "object",
        "properties": {
            "sql": {
                "type": "string"
            }
        },
        "required": ["sql"]
    }

    tool_registry = {
        "list_tables": "text_to_sql",
        "execute_sql": "text_to_sql"
    }

    mock_discover = AsyncMock(
        return_value=(
            [list_tables_tool, execute_sql_tool],
            tool_registry
        )
    )

    mock_route = AsyncMock()
    mock_chat = AsyncMock()

    mock_default_sessions = MagicMock(
        side_effect=AssertionError(
            "Default MCP sessions should not be used."
        )
    )

    monkeypatch.setattr(
        "app.services.agent_service.create_text_to_sql_sessions",
        mock_sessions
    )

    monkeypatch.setattr(
        "app.services.agent_service.create_multi_mcp_sessions",
        mock_default_sessions
    )

    monkeypatch.setattr(
        "app.services.agent_service.discover_tools",
        mock_discover
    )

    monkeypatch.setattr(
        "app.services.agent_service.route_tool_call",
        mock_route
    )

    monkeypatch.setattr(
        "app.services.agent_service.chat_completion",
        mock_chat
    )

    return sessions, tool_registry, mock_chat, mock_route

# ==================================================
# Agent Service tests
# ==================================================

@pytest.mark.asyncio
async def test_agent_without_tools(mock_agent):
    _, mock_chat, mock_route_tool_call = mock_agent

    mock_chat.return_value = make_message(
        content="Hello! How can I help?"
    )

    response = await run_agent("Hello")

    assert response == "Hello! How can I help?"
    mock_chat.assert_awaited_once()
    mock_route_tool_call.assert_not_awaited()


@pytest.mark.asyncio
async def test_agent_single_tool(mock_agent):
    sessions, mock_chat, mock_route_tool_call = mock_agent

    mock_chat.side_effect = [
        make_message(tool_calls=[make_tool_call()]),
        make_message(content="The text contains 2 words.")
    ]

    mock_route_tool_call.return_value = make_tool_result(
        {"word_count": 2}
    )

    response = await run_agent("Count words in Hello world")

    assert response == "The text contains 2 words."
    assert mock_chat.await_count == 2

    mock_route_tool_call.assert_awaited_once_with(
        sessions,
        {"count_words": "python"},
        "count_words",
        {"text": "Hello world"}
    )

    messages = mock_chat.await_args.args[0]

    assert messages[-1]["role"] == "tool"
    assert messages[-1]["tool_call_id"] == "call_1"
    assert json.loads(messages[-1]["content"]) == {
        "word_count": 2
    }


@pytest.mark.asyncio
async def test_agent_multiple_tools(mock_agent):
    sessions, mock_chat, mock_route_tool_call = mock_agent

    mock_chat.side_effect = [
        make_message(tool_calls=[
            make_tool_call(
                arguments='{"text": "Hello world"}',
                call_id="call_1"
            ),
            make_tool_call(
                arguments='{"text": "I love Python"}',
                call_id="call_2"
            )
        ]),
        make_message(content="The total is 5 words.")
    ]

    mock_route_tool_call.side_effect = [
        make_tool_result({"word_count": 2}),
        make_tool_result({"word_count": 3})
    ]

    response = await run_agent("Count both sentences")

    assert response == "The total is 5 words."
    assert mock_route_tool_call.await_count == 2

    tool_registry = {
        "count_words": "python"
    }

    mock_route_tool_call.assert_has_awaits([
        call(
            sessions,
            tool_registry,
            "count_words",
            {"text": "Hello world"}
        ),
        call(
            sessions,
            tool_registry,
            "count_words",
            {"text": "I love Python"}
        )
    ])

    messages = mock_chat.await_args.args[0]

    assert messages[-2]["tool_call_id"] == "call_1"
    assert messages[-1]["tool_call_id"] == "call_2"


@pytest.mark.asyncio
async def test_agent_unknown_tool(mock_agent):
    _, mock_chat, mock_route_tool_call = mock_agent

    mock_chat.side_effect = [
        make_message(tool_calls=[
            make_tool_call(name="unknown_tool")
        ]),
        make_message(content="The tool is unavailable.")
    ]

    response = await run_agent("Use an unknown tool")

    assert response == "The tool is unavailable."
    mock_route_tool_call.assert_not_awaited()

    messages = mock_chat.await_args.args[0]

    assert "Unknown tool" in messages[-1]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    ["invalid json", "[]", "null"]
)
async def test_agent_invalid_arguments(
    mock_agent,
    arguments
):
    _, mock_chat, mock_route_tool_call = mock_agent

    mock_chat.side_effect = [
        make_message(tool_calls=[
            make_tool_call(arguments=arguments)
        ]),
        make_message(content="Invalid arguments.")
    ]

    response = await run_agent("Count words")

    assert response == "Invalid arguments."
    mock_route_tool_call.assert_not_awaited()

    messages = mock_chat.await_args.args[0]

    assert "Invalid tool arguments" in messages[-1]["content"]


@pytest.mark.asyncio
async def test_agent_tool_failure_recovery(mock_agent):
    _, mock_chat, mock_route_tool_call = mock_agent

    mock_chat.side_effect = [
        make_message(tool_calls=[make_tool_call()]),
        make_message(tool_calls=[
            make_tool_call(
                arguments='{"text": "Hello"}',
                call_id="call_2"
            )
        ]),
        make_message(content="The text contains 1 word.")
    ]

    mock_route_tool_call.side_effect = [
        make_tool_result(
            {"error": "Tool execution failed"},
            is_error=True
        ),
        make_tool_result({"word_count": 1})
    ]

    response = await run_agent("Count words")

    assert response == "The text contains 1 word."
    assert mock_chat.await_count == 3
    assert mock_route_tool_call.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("content", [None, "", "   "])
async def test_agent_empty_response(mock_agent, content):
    _, mock_chat, _ = mock_agent

    mock_chat.return_value = make_message(content=content)

    with pytest.raises(AgentError, match="empty response"):
        await run_agent("Hello")


@pytest.mark.asyncio
async def test_agent_max_iterations(mock_agent):
    _, mock_chat, mock_route_tool_call = mock_agent

    mock_chat.return_value = make_message(
        tool_calls=[make_tool_call()]
    )

    mock_route_tool_call.return_value = make_tool_result(
        {"word_count": 2}
    )

    with pytest.raises(AgentError, match="maximum iterations"):
        await run_agent("Count words")

    assert mock_chat.await_count == MAX_ITERATIONS
    assert mock_route_tool_call.await_count == MAX_ITERATIONS


def test_embedding_result_optimization():
    result = make_tool_result({
        "model": "test-model",
        "dimensions": 3,
        "embedding": [0.1, 0.2, 0.3]
    })

    formatted = json.loads(format_tool_result(result))

    assert formatted["status"] == "success"
    assert formatted["model"] == "test-model"
    assert formatted["dimensions"] == 3
    assert "embedding" not in formatted


# ==================================================
# Chat API tests
# ==================================================

def test_chat_success(client, monkeypatch):
    mock_service = AsyncMock(
        return_value="Hello! How can I help?"
    )

    monkeypatch.setattr(
        "app.api.chat.run_agent",
        mock_service
    )

    response = client.post(
        "/chat",
        json={"message": "Hello"}
    )

    assert response.status_code == 200

    assert response.json() == {
        "response": "Hello! How can I help?"
    }

    mock_service.assert_awaited_once_with(
        "Hello",
        mode="default"
    )


@pytest.mark.parametrize("message", ["", "   ", "\t\n"])
def test_chat_invalid_message(client, message):
    response = client.post(
        "/chat",
        json={"message": message}
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "exception_class, status_code",
    [
        (AgentError, 500),
        (LLMError, 502),
        (MCPError, 502),
        (MCPConnectionError, 503)
    ]
)
def test_chat_error(
    client,
    monkeypatch,
    exception_class,
    status_code
):
    mock_service = AsyncMock(
        side_effect=exception_class("Test error")
    )

    monkeypatch.setattr(
        "app.api.chat.run_agent",
        mock_service
    )

    response = client.post(
        "/chat",
        json={"message": "Hello"}
    )

    assert response.status_code == status_code
    assert response.json() == {"detail": "Test error"}


# ==================================================
# Multi-MCP agent integration tests
# ==================================================

@pytest.mark.asyncio
async def test_agent_banking_tool(mock_multi_agent):
    sessions, mock_chat = mock_multi_agent

    customer = {
        "customer_id": 12,
        "full_name": "Customer 12"
    }

    mock_chat.side_effect = [
        make_message(
            tool_calls=[
                make_tool_call(
                    name="search_customers",
                    arguments='{"customer_name": "Customer 12"}'
                )
            ]
        ),
        make_message(content="Customer 12 has ID 12.")
    ]

    sessions["banking"].call_tool.return_value = (
        make_toolbox_result([customer])
    )

    response = await run_agent("Find Customer 12")

    assert response == "Customer 12 has ID 12."

    sessions["banking"].call_tool.assert_awaited_once_with(
        "search_customers",
        arguments={"customer_name": "Customer 12"}
    )

    sessions["python"].call_tool.assert_not_awaited()

    messages = mock_chat.await_args.args[0]

    assert json.loads(messages[-1]["content"]) == customer

@pytest.mark.asyncio
async def test_agent_cross_server_tools(mock_multi_agent):
    sessions, mock_chat = mock_multi_agent

    mock_chat.side_effect = [
        make_message(
            tool_calls=[
                make_tool_call(
                    name="count_words",
                    arguments='{"text": "Hello world"}',
                    call_id="call_1"
                ),
                make_tool_call(
                    name="search_customers",
                    arguments='{"customer_name": "Customer 12"}',
                    call_id="call_2"
                )
            ]
        ),
        make_message(
            content="The text has 2 words. Customer ID is 12."
        )
    ]

    sessions["python"].call_tool.return_value = (
        make_tool_result({"word_count": 2})
    )

    sessions["banking"].call_tool.return_value = (
        make_toolbox_result([
            {
                "customer_id": 12,
                "full_name": "Customer 12"
            }
        ])
    )

    response = await run_agent(
        "Count the words in Hello world and find Customer 12."
    )

    assert response == (
        "The text has 2 words. Customer ID is 12."
    )

    sessions["python"].call_tool.assert_awaited_once_with(
        "count_words",
        arguments={"text": "Hello world"}
    )

    sessions["banking"].call_tool.assert_awaited_once_with(
        "search_customers",
        arguments={"customer_name": "Customer 12"}
    )

    assert mock_chat.await_count == 2

    messages = mock_chat.await_args.args[0]

    assert messages[-2]["tool_call_id"] == "call_1"
    assert messages[-1]["tool_call_id"] == "call_2"

    assert json.loads(messages[-2]["content"]) == {
        "word_count": 2
    }

    assert json.loads(messages[-1]["content"]) == {
        "customer_id": 12,
        "full_name": "Customer 12"
    }

@pytest.mark.asyncio
async def test_agent_sequential_tool_calls(mock_multi_agent):
    sessions, mock_chat = mock_multi_agent

    sessions["banking"].call_tool.side_effect = [
        make_toolbox_result([
            {
                "customer_id": 12,
                "full_name": "Customer 12"
            }
        ]),
        make_toolbox_result([
            {
                "account_id": 100,
                "balance": 5000000
            },
            {
                "account_id": 101,
                "balance": 10000000
            }
        ])
    ]

    async def mock_llm_response(messages, tools):
        if mock_chat.await_count == 1:
            return make_message(
                tool_calls=[
                    make_tool_call(
                        name="search_customers",
                        arguments='{"customer_name": "Customer 12"}',
                        call_id="call_1"
                    )
                ]
            )

        if mock_chat.await_count == 2:
            customer = json.loads(messages[-1]["content"])

            return make_message(
                tool_calls=[
                    make_tool_call(
                        name="get_customer_accounts",
                        arguments=json.dumps({
                            "customer_id": customer["customer_id"]
                        }),
                        call_id="call_2"
                    )
                ]
            )

        accounts = json.loads(messages[-1]["content"])

        return make_message(
            content=f"The customer has {len(accounts)} accounts."
        )

    mock_chat.side_effect = mock_llm_response

    response = await run_agent(
        "Find Customer 12 and retrieve their accounts."
    )

    assert response == "The customer has 2 accounts."
    assert mock_chat.await_count == 3

    sessions["banking"].call_tool.assert_has_awaits([
        call(
            "search_customers",
            arguments={"customer_name": "Customer 12"}
        ),
        call(
            "get_customer_accounts",
            arguments={"customer_id": 12}
        )
    ])

    assert sessions["banking"].call_tool.await_count == 2

    sessions["python"].call_tool.assert_not_awaited()

@pytest.mark.parametrize(
    "records",
    [
        [
            {"customer_id": 12},
            {"customer_id": 121}
        ],
        []
    ]
)
def test_format_toolbox_result(records):
    result = make_toolbox_result(records)

    formatted = format_tool_result(result)

    assert json.loads(formatted) == records

@pytest.mark.asyncio
async def test_agent_mcp_connection_failure(
    mock_multi_agent,
    monkeypatch
):
    _, mock_chat = mock_multi_agent

    error = MCPConnectionError(
        "Toolbox connection failed"
    )

    session_context = MagicMock()

    session_context.__aenter__ = AsyncMock(
        side_effect=error
    )

    monkeypatch.setattr(
        "app.services.agent_service.create_multi_mcp_sessions",
        MagicMock(return_value=session_context)
    )

    with pytest.raises(MCPConnectionError) as exc_info:
        await run_agent("Hello")

    assert exc_info.value is error

    mock_chat.assert_not_awaited()

# ==================================================
# Text-to-SQL Agent tests
# ==================================================

@pytest.mark.asyncio
async def test_text_to_sql_mode(mock_text_to_sql_agent):
    _, _, mock_chat, mock_route = mock_text_to_sql_agent

    mock_chat.return_value = make_message(
        content="How can I help with the database?"
    )

    response = await run_agent(
        "Hello",
        mode="text_to_sql"
    )

    assert response == "How can I help with the database?"

    mock_chat.assert_awaited_once()
    mock_route.assert_not_awaited()

    tools = mock_chat.await_args.args[1]

    tool_names = {
        tool["function"]["name"]
        for tool in tools
    }

    assert tool_names == {
        "list_tables",
        "execute_sql"
    }

@pytest.mark.asyncio
async def test_agent_sql_validation(mock_text_to_sql_agent):
    sessions, registry, mock_chat, mock_route = (
        mock_text_to_sql_agent
    )

    sql = "SELECT COUNT(*) FROM customers"

    mock_chat.side_effect = [
        make_message(
            tool_calls=[
                make_tool_call(
                    name="execute_sql",
                    arguments=json.dumps({
                        "sql": sql
                    })
                )
            ]
        ),
        make_message(
            content="There are 1000 customers."
        )
    ]

    mock_route.return_value = make_tool_result({
        "count": 1000
    })

    response = await run_agent(
        "How many customers are there?",
        mode="text_to_sql"
    )

    assert response == "There are 1000 customers."

    mock_route.assert_awaited_once_with(
        sessions,
        registry,
        "execute_sql",
        {
            "sql": prepare_sql(sql)
        }
    )

    assert mock_chat.await_count == 2

@pytest.mark.asyncio
async def test_agent_invalid_sql_rejected(
    mock_text_to_sql_agent
):
    _, _, mock_chat, mock_route = mock_text_to_sql_agent

    mock_chat.side_effect = [
        make_message(
            tool_calls=[
                make_tool_call(
                    name="execute_sql",
                    arguments=json.dumps({
                        "sql": "DELETE FROM customers"
                    })
                )
            ]
        ),
        make_message(
            content="Only read-only queries are allowed."
        )
    ]

    response = await run_agent(
        "Delete all customers",
        mode="text_to_sql"
    )

    assert response == "Only read-only queries are allowed."

    mock_route.assert_not_awaited()

    messages = mock_chat.await_args.args[0]

    tool_message = json.loads(
        messages[-1]["content"]
    )

    assert tool_message["status"] == "error"
    assert "SQL validation failed" in tool_message["message"]

@pytest.mark.asyncio
async def test_agent_sql_limit_rewriting(
    mock_text_to_sql_agent
):
    _, _, mock_chat, mock_route = mock_text_to_sql_agent

    mock_chat.side_effect = [
        make_message(
            tool_calls=[
                make_tool_call(
                    name="execute_sql",
                    arguments=json.dumps({
                        "sql": """
                            SELECT customer_id, full_name
                            FROM customers
                            LIMIT 1000
                        """
                    })
                )
            ]
        ),
        make_message(
            content="Customers retrieved successfully."
        )
    ]

    mock_route.return_value = make_tool_result([])

    await run_agent(
        "List customers",
        mode="text_to_sql"
    )

    mock_route.assert_awaited_once()

    arguments = mock_route.await_args.args[3]

    executed_sql = arguments["sql"]

    statement = parse_sql(executed_sql)[0].stmt

    assert (
        statement.limitCount.val.ival
        == MAX_RESULT_ROWS
    )

@pytest.mark.asyncio
async def test_agent_sql_error_recovery(
    mock_text_to_sql_agent
):
    sessions, registry, mock_chat, mock_route = (
        mock_text_to_sql_agent
    )

    corrected_sql = """
        SELECT COUNT(*) FROM customers
    """

    mock_chat.side_effect = [
        make_message(
            tool_calls=[
                make_tool_call(
                    name="execute_sql",
                    arguments=json.dumps({
                        "sql": "SELECT pg_sleep(10)"
                    }),
                    call_id="call_1"
                )
            ]
        ),
        make_message(
            tool_calls=[
                make_tool_call(
                    name="execute_sql",
                    arguments=json.dumps({
                        "sql": corrected_sql
                    }),
                    call_id="call_2"
                )
            ]
        ),
        make_message(
            content="There are 1000 customers."
        )
    ]

    mock_route.return_value = make_tool_result({
        "count": 1000
    })

    response = await run_agent(
        "How many customers are there?",
        mode="text_to_sql"
    )

    assert response == "There are 1000 customers."

    assert mock_chat.await_count == 3

    mock_route.assert_awaited_once_with(
        sessions,
        registry,
        "execute_sql",
        {
            "sql": prepare_sql(corrected_sql)
        }
    )

    messages = mock_chat.await_args.args[0]

    tool_messages = [
        message
        for message in messages
        if message["role"] == "tool"
    ]

    assert len(tool_messages) == 2

    first_result = json.loads(
        tool_messages[0]["content"]
    )

    assert first_result["status"] == "error"
    assert "SQL validation failed" in first_result["message"]

    second_result = json.loads(
        tool_messages[1]["content"]
    )

    assert second_result["data"]["count"] == 1000

@pytest.mark.asyncio
async def test_agent_sql_result_metadata(
    mock_text_to_sql_agent
):
    _, _, mock_chat, mock_route = mock_text_to_sql_agent

    mock_chat.side_effect = [
        make_message(
            tool_calls=[
                make_tool_call(
                    name="execute_sql",
                    arguments=json.dumps({
                        "sql": "SELECT customer_id FROM customers"
                    })
                )
            ]
        ),
        make_message(
            content="100 customers returned. "
                    "The result may be incomplete."
        )
    ]

    records = [
        {"customer_id": i}
        for i in range(1, MAX_RESULT_ROWS + 1)
    ]

    mock_result = MagicMock()
    mock_result.is_error = False
    mock_result.structured_content = None

    mock_result.content = []

    for record in records:
        item = MagicMock()
        item.type = "text"
        item.text = json.dumps(record)

        mock_result.content.append(item)

    mock_route.return_value = mock_result

    response = await run_agent(
        "List all customers",
        mode="text_to_sql"
    )

    messages = mock_chat.await_args.args[0]

    result = json.loads(
        messages[-1]["content"]
    )

    assert result["returned_rows"] == MAX_RESULT_ROWS
    assert result["maximum_rows"] == MAX_RESULT_ROWS
    assert result["row_limit_reached"] is True

    assert len(result["data"]) == MAX_RESULT_ROWS
    assert result["data"] == records

    assert "incomplete" in response

@pytest.mark.parametrize(
    "mode",
    ["default", "text_to_sql"]
)
def test_chat_agent_mode(
    client,
    monkeypatch,
    mode
):
    mock_service = AsyncMock(
        return_value="Agent response"
    )

    monkeypatch.setattr(
        "app.api.chat.run_agent",
        mock_service
    )

    response = client.post(
        "/chat",
        json={
            "message": "How many customers are there?",
            "mode": mode
        }
    )

    assert response.status_code == 200

    assert response.json() == {
        "response": "Agent response"
    }

    mock_service.assert_awaited_once_with(
        "How many customers are there?",
        mode=mode
    )

@pytest.mark.parametrize(
    "mode",
    ["unknown", "", None]
)
def test_chat_invalid_mode(
    client,
    monkeypatch,
    mode
):
    mock_service = AsyncMock()

    monkeypatch.setattr(
        "app.api.chat.run_agent",
        mock_service
    )

    response = client.post(
        "/chat",
        json={
            "message": "Hello",
            "mode": mode
        }
    )

    assert response.status_code == 422

    mock_service.assert_not_awaited()
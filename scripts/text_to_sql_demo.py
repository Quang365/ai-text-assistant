import asyncio
import json
import os

from app.services.mcp_service import (
    create_http_mcp_session,
    list_tools,
    call_tool,
    normalize_tool_result,
)


TEXT_TO_SQL_URL = (
    "http://localhost:5000/mcp/text-to-sql-tools"
)

EXPECTED_DB_USER = os.getenv(
    "TOOLBOX_DB_USER",
    "toolbox_user"
)


async def test_tool(session, name, arguments):
    print("\n" + "=" * 60)
    print(f"Tool: {name}")

    print("Arguments:")
    print(json.dumps(arguments, indent=2))

    result = await call_tool(
        session,
        name,
        arguments
    )

    data = normalize_tool_result(result)

    print(
        "Status:",
        "FAILED" if result.is_error else "PASSED"
    )

    print("Result:")
    print(json.dumps(data, indent=2, ensure_ascii=False))

    return result, data


async def main():
    async with create_http_mcp_session(
        TEXT_TO_SQL_URL
    ) as session:

        print("MCP session initialized successfully.")

        tools = await list_tools(session)

        print("\nAvailable tools:")

        for tool in tools:
            print(f"- {tool.name}")

        # Test 1: Database permissions
        result, data = await test_tool(
            session,
            "execute_sql",
            {
                "sql": """
                    SELECT
                        current_user AS database_user,
                        rolsuper AS is_superuser,
                        rolcreaterole AS can_create_role,
                        rolcreatedb AS can_create_database,
                        has_schema_privilege(
                            current_user,
                            'public',
                            'CREATE'
                        ) AS can_create_in_public,
                        EXISTS (
                            SELECT 1
                            FROM pg_tables
                            WHERE schemaname = 'public'
                              AND (
                                has_table_privilege(
                                    current_user,
                                    format(
                                        '%I.%I',
                                        schemaname,
                                        tablename
                                    ),
                                    'INSERT,UPDATE,DELETE,TRUNCATE'
                                )
                                OR has_any_column_privilege(
                                    current_user,
                                    format(
                                        '%I.%I',
                                        schemaname,
                                        tablename
                                    ),
                                    'INSERT,UPDATE'
                                )
                              )
                        ) AS has_write_privileges
                    FROM pg_roles
                    WHERE rolname = current_user;
                """
            }
        )

        if result.is_error:
            raise RuntimeError(
                "Could not verify database permissions."
            )

        if not isinstance(data, dict):
            raise RuntimeError(
                "Unexpected permission check result."
            )

        if (
            data["database_user"] != EXPECTED_DB_USER
            or data["is_superuser"]
            or data["can_create_role"]
            or data["can_create_database"]
            or data["can_create_in_public"]
            or data["has_write_privileges"]
        ):
            raise RuntimeError(
                "Database user has unexpected privileges."
            )

        # Test 2: Discover table names
        await test_tool(
            session,
            "list_tables",
            {
                "output_format": "simple"
            }
        )

        # Test 3: Inspect selected table schemas
        await test_tool(
            session,
            "list_tables",
            {
                "table_names": "customers,accounts",
                "output_format": "detailed"
            }
        )

        # Test 4: Simple SQL query
        await test_tool(
            session,
            "execute_sql",
            {
                "sql": """
                    SELECT
                        customer_id,
                        full_name,
                        customer_type
                    FROM public.customers
                    LIMIT 5;
                """
            }
        )

        # Test 5: JOIN and aggregation
        await test_tool(
            session,
            "execute_sql",
            {
                "sql": """
                    SELECT
                        c.customer_id,
                        c.full_name,
                        SUM(a.balance) AS total_balance
                    FROM public.customers c
                    JOIN public.accounts a
                        ON c.customer_id = a.customer_id
                    GROUP BY
                        c.customer_id,
                        c.full_name
                    ORDER BY total_balance DESC
                    LIMIT 5;
                """
            }
        )

        # Test 6: Invalid SQL query
        await test_tool(
            session,
            "execute_sql",
            {
                "sql": """
                    SELECT nonexistent_column
                    FROM public.customers;
                """
            }
        )


if __name__ == "__main__":
    asyncio.run(main())
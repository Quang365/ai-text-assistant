
import asyncio
import json

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


MCP_SERVER_URL = "http://localhost:5000/mcp/banking-tools"

TEST_CASES = [
    ("search_customers", {"customer_name": "Customer 12"}),
    ("get_customer_accounts", {"customer_id": 12}),
    ("get_account_transactions", {"account_id": 12}),
    ("get_customer_loans", {"customer_id": 12}),
    ("get_branch_statistics", {"branch_id": 1}),
    ("get_customer_financial_summary", {"customer_id": 12}),
    # Customer with at least one loan
    ("get_customer_loans", {"customer_id": 1}),

    # Non-existent customer
    ("get_customer_accounts", {"customer_id": 999999}),

    # Non-existent branch
    ("get_branch_statistics", {"branch_id": 999999}),

    # Invalid parameter type
    ("get_customer_accounts", {"customer_id": "abc"}),

    # Missing required parameter
    ("get_customer_accounts", {}),
]


async def main():
    async with streamable_http_client(
        MCP_SERVER_URL
    ) as (read, write):

        async with ClientSession(read, write) as session:
            await session.initialize()

            print("MCP session initialized successfully.")

            response = await session.list_tools()

            print("\nAvailable tools:")
            for tool in response.tools:
                print(f"- {tool.name}")

            passed = 0

            for name, arguments in TEST_CASES:
                print("\n" + "=" * 60)
                print(f"Tool: {name}")
                print(f"Arguments: {arguments}")

                try:
                    result = await session.call_tool(
                        name,
                        arguments=arguments
                    )

                    if result.is_error:
                        print("Status: FAILED")
                        print(result.model_dump_json(indent=2))
                        continue

                    records = []

                    for item in result.content:
                        if item.type == "text":
                            try:
                                records.append(
                                    json.loads(item.text)
                                )
                            except json.JSONDecodeError:
                                records.append(item.text)

                    print("Status: PASSED")
                    print(f"Content items: {len(records)}")
                    print(json.dumps(
                        records,
                        indent=2,
                        ensure_ascii=False
                    ))

                    passed += 1

                except Exception as exc:
                    print("Status: FAILED")
                    print(f"Error: {exc}")

            print("\n" + "=" * 60)
            print(f"Passed: {passed}/{len(TEST_CASES)}")


if __name__ == "__main__":
    asyncio.run(main())

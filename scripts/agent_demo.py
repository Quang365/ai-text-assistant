import argparse
import asyncio

from app.services.agent_service import run_agent


async def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=[
            "default",
            "text_to_sql",
            "schema_linking",
        ],
        default="default",
    )

    args = parser.parse_args()

    message = input("User: ")

    response = await run_agent(
        message,
        mode=args.mode
    )

    print(f"Assistant: {response}")


if __name__ == "__main__":
    asyncio.run(main())
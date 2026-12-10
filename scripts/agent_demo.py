import asyncio

from app.services.agent_service import run_agent


async def main():
    message = input("User: ")

    response = await run_agent(message)

    print("Assistant:", response)


if __name__ == "__main__":
    asyncio.run(main())
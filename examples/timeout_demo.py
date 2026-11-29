import asyncio


async def execute_tool(
    name: str,
    duration: float,
    timeout: float,
) -> None:

    print(f"Starting {name}")

    try:
        async with asyncio.timeout(timeout):

            await asyncio.sleep(duration)

            print(f"{name}: Success")

    except TimeoutError:

        print(f"{name}: Timed out")


async def main() -> None:

    await asyncio.gather(
        execute_tool("Fast tool", 1, 5),
        execute_tool("Slow tool", 8, 3),
        execute_tool("Normal tool", 2, 5),
    )


if __name__ == "__main__":
    asyncio.run(main())
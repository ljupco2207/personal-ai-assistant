import asyncio
import time


async def get_weather() -> str:
    await asyncio.sleep(1)
    return "Sunny, 22°C"


async def get_exchange_rate() -> str:
    await asyncio.sleep(1)
    return "1 EUR = 1.10 USD"


async def main() -> None:
    start = time.perf_counter()

    weather, exchange_rate = await asyncio.gather(
        get_weather(),
        get_exchange_rate(),
    )

    elapsed = time.perf_counter() - start

    print(weather)
    print(exchange_rate)
    print(f"Elapsed: {elapsed:.2f}s")


if __name__ == "__main__":
    asyncio.run(main())
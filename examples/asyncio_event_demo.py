
import asyncio


async def worker(
    name: str,
    event: asyncio.Event,
) -> None:

    print(f"{name}: Waiting")

    await event.wait()

    print(f"{name}: Executing")


async def main() -> None:

    event = asyncio.Event()

    task_a = asyncio.create_task(
        worker("Task A", event)
    )

    task_b = asyncio.create_task(
        worker("Task B", event)
    )

    print("Main: Tasks created")

    await asyncio.sleep(1)

    print("Main: Sending signal")

    event.set()

    await asyncio.gather(
        task_a,
        task_b,
    )

    print("Main: All tasks completed")


if __name__ == "__main__":
    asyncio.run(main())

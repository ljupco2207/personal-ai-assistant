import argparse
import asyncio
import json
import os
from pathlib import Path
import httpx
from personal_ai_assistant.benchmarking.api_benchmark import benchmark

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--concurrency', type=int, default=1)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--standard', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    async with httpx.AsyncClient(base_url='http://127.0.0.1:8000', headers={'Authorization': 'Bearer '+os.environ['TOKEN']}, timeout=180, trust_env=False) as client:
        report = await benchmark(client, 'Explain dependency injection in exactly two short sentences.', args.concurrency, args.rounds, not args.standard)
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if args.output:
        args.output.write_text(text)
    return int(report['errors'] > 0)

if __name__ == '__main__':
    raise SystemExit(asyncio.run(main()))

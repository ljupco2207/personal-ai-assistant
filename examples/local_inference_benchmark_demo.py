import argparse
import asyncio
import json
from dataclasses import asdict
from pathlib import Path
import httpx
from personal_ai_assistant.benchmarking.benchmark_config import BenchmarkConfig
from personal_ai_assistant.benchmarking.ollama_benchmark_client import OllamaBenchmarkClient
from personal_ai_assistant.benchmarking.benchmark_runner import BenchmarkRunner

PROMPT = 'Explain Retrieval-Augmented Generation in 100 words.'


async def main(args):
    config = BenchmarkConfig()
    async with httpx.AsyncClient(timeout=config.timeout, trust_env=False) as http:
        client = OllamaBenchmarkClient(config, http)
        runner = BenchmarkRunner(client)
        reports = []
        if args.scenario == 'residency':
            await client.unload()
            reports.append(await runner.run('cold', PROMPT, 1))
            reports.append(await runner.run('warm', PROMPT, 5))
        elif args.scenario == 'context':
            for count in (1, 32, 128):
                prompt = ('Retrieval supplies external evidence to a language model. ' * count) + PROMPT
                reports.append(await runner.run(f'context_{count}', prompt, 3))
        else:
            reports.append(await runner.run('concurrency', PROMPT, args.concurrency*3, args.concurrency))
        data = {'config': asdict(config), 'reports': [r.to_dict() for r in reports]}
        for report in reports:
            print(json.dumps(report.summary(), indent=2))
        Path(args.output).write_text(json.dumps(data, indent=2, allow_nan=False))
        return int(any(r.summary()['failed'] for r in reports))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scenario', choices=['residency', 'context', 'concurrency'])
    parser.add_argument('--concurrency', type=int, choices=[1,2,4], default=1)
    parser.add_argument('--output', required=True)
    raise SystemExit(asyncio.run(main(parser.parse_args())))

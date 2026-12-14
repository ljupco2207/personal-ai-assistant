"""Opt-in HTTP benchmark. Separate fresh sessions; no token-count estimates."""
import asyncio
import json
from time import perf_counter
from .benchmark_metrics import percentile

async def measure(client, session_id, prompt, streaming):
    start = perf_counter()
    first = None
    error = None
    try:
        body = {'session_id': session_id, 'message': prompt, 'mode': 'chat'}
        if streaming:
            async with client.stream('POST', '/application/stream', json=body) as response:
                response.raise_for_status()
                event = None
                terminal = None
                async for line in response.aiter_lines():
                    if line.startswith('event: '):
                        event = line[7:]
                    elif line.startswith('data: '):
                        data = json.loads(line[6:])
                        if event == 'delta' and data.get('text') and first is None:
                            first = perf_counter() - start
                        if event in ('done', 'error'):
                            terminal = event
                            if event == 'done' and data.get('status') != 'completed':
                                terminal = 'error'
                if terminal != 'done' or first is None:
                    error = 'incomplete_stream'
        else:
            response = await client.post('/application/execute', json=body)
            response.raise_for_status()
            if not response.json().get('content', '').strip():
                error = 'empty_response'
    except Exception as exc:
        error = type(exc).__name__
    return {'latency': perf_counter()-start, 'first_delta': first, 'error': error}

async def benchmark(client, prompt, concurrency=1, rounds=3, streaming=True):
    if not 1 <= concurrency <= 8 or not 1 <= rounds <= 100:
        raise ValueError('Invalid benchmark bounds')
    rows = []
    elapsed = 0.0
    for _ in range(rounds):
        sessions = []
        try:
            for _ in range(concurrency):
                response = await client.post('/sessions')
                response.raise_for_status()
                sessions.append(response.json()['session_id'])
            start = perf_counter()
            rows.extend(await asyncio.gather(*(measure(client, s, prompt, streaming) for s in sessions)))
            elapsed += perf_counter()-start
        finally:
            for sid in sessions:
                response = await client.delete(f'/sessions/{sid}')
                response.raise_for_status()
    successful = [r for r in rows if r['error'] is None]
    latencies = [r['latency'] for r in successful]
    first = [r['first_delta'] for r in successful if r['first_delta'] is not None]
    return {'concurrency': concurrency, 'rounds': rounds, 'streaming': streaming,
            'attempts': len(rows), 'successes': len(successful), 'errors': len(rows)-len(successful),
            'p50_seconds': percentile(latencies,50), 'p95_seconds': percentile(latencies,95),
            'first_delta_p95_seconds': percentile(first,95),
            'successful_requests_per_second': len(successful)/elapsed if elapsed else None,
            'samples': rows}

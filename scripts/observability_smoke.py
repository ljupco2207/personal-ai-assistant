"""Run against the local Compose stack after an authenticated agent request."""
import json
from urllib.request import urlopen
from urllib.parse import urlencode


def get(url):
    with urlopen(url, timeout=10) as response:
        return response.read().decode()


def main():
    assert json.loads(get('http://127.0.0.1:8000/ready'))['status'] == 'ready'
    metrics = get('http://127.0.0.1:8000/metrics')
    assert 'assistant_http_requests_total' in metrics
    assert 'assistant_operation_executions_total{' in metrics, 'Execute an agent request first'
    assert any('le="20000.0"' in line or 'le="20000"' in line for line in metrics.splitlines() if line.startswith('assistant_operation_duration_milliseconds_bucket{'))
    query = urlencode({'query': 'up{job="assistant"}'})
    data = json.loads(get('http://127.0.0.1:9090/api/v1/query?' + query))
    targets = data['data']['result']
    assert targets and all(float(t['value'][1]) == 1 for t in targets)
    assert json.loads(get('http://127.0.0.1:3000/api/health'))['database'] == 'ok'
    print('PASS: API readiness, operation metrics, AI buckets, Prometheus target, Grafana health')


if __name__ == '__main__':
    main()

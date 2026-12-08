"""JSON and JSONL storage; JSONL begins with a version header."""
import json
from dataclasses import asdict
from pathlib import Path
from .evaluation_case import EvaluationCase
from .evaluation_suite import EvaluationSuite

class DatasetStore:
    @staticmethod
    def save(suite: EvaluationSuite, path: str | Path):
        path = Path(path)
        rows = [asdict(c) for c in suite.cases]
        if path.suffix == '.json':
            data = json.dumps({'version': suite.version, 'cases': rows}, ensure_ascii=False, indent=2)
        elif path.suffix == '.jsonl':
            data = '\n'.join(json.dumps(row, ensure_ascii=False) for row in [{'version': suite.version}, *rows])
        else:
            raise ValueError('Expected .json or .jsonl')
        path.write_text(data + '\n', encoding='utf-8')

    @staticmethod
    def load(path: str | Path) -> EvaluationSuite:
        path = Path(path)
        if path.suffix not in ('.json', '.jsonl'):
            raise ValueError('Expected .json or .jsonl')
        data = path.read_text(encoding='utf-8')
        try:
            if path.suffix == '.json':
                obj = json.loads(data)
                if not isinstance(obj, dict) or set(obj) != {'version', 'cases'}:
                    raise ValueError('Invalid dataset envelope')
                version, rows = obj['version'], obj['cases']
            else:
                header, *rows = [json.loads(line) for line in data.splitlines() if line.strip()]
                if not isinstance(header, dict) or set(header) != {'version'}:
                    raise ValueError('Invalid JSONL header')
                version = header['version']
            if not isinstance(rows, list):
                raise ValueError('Cases must be an array')
            cases = []
            for row in rows:
                if not isinstance(row, dict):
                    raise ValueError('Case must be an object')
                row = dict(row)
                tags = row.pop('tags', [])
                if not isinstance(tags, list):
                    raise ValueError('Tags must be an array')
                cases.append(EvaluationCase(**row, tags=tuple(tags)))
            return EvaluationSuite(tuple(cases), version)
        except (TypeError, ValueError, KeyError) as exc:
            raise ValueError('Invalid evaluation dataset') from exc

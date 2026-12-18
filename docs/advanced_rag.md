# Advanced RAG demonstrations

Run from the repository root. The public corpus is the [Docling Technical Report, arXiv:2408.09869v5](https://arxiv.org/abs/2408.09869v5), rather than a claim about the latest Docling release.

## Prepare the local corpus

```sh
uv sync --locked --extra document-intelligence
uv run --extra document-intelligence python scripts/index_sample_documents.py
```

The repository contains the original versioned PDF at `data/samples/docling-report.pdf`, with [source and license attribution](../data/samples/ATTRIBUTION.md). There is no separate document download step. The index script validates the PDF structure and nine-page count, and fingerprints the local bytes to detect stale indexes.

The index script creates a dedicated Chroma index in `data/samples/docling-query-index/`, using local MiniLM embeddings and Docling hybrid chunking (200 contextualized tokens). It checks source fingerprint, path, chunking configuration and indexed chunk IDs when reusing it. It refuses unknown, stale or incomplete indexes. If necessary, close any running demo and remove **only** the generated sample index directory before running the index script again. Do not delete or repurpose application databases. The first model use may download models. Preparation is explicit, not part of API startup.

## Local demonstrations (no LLM API key needed)

```sh
uv run --extra document-intelligence python examples/docling/document_parsing_demo.py data/samples/docling-report.pdf
uv run --extra document-intelligence python examples/docling/chunking_demo.py data/samples/docling-report.pdf --strategy hybrid
uv run --extra document-intelligence python examples/parent_child_retrieval_demo.py data/samples/docling-report.pdf "How does Docling process a document?"
uv run --extra document-intelligence python examples/query_transformation_demo.py "What model recognizes table structure?" --strategy direct
uv run --extra document-intelligence python examples/advanced_rag_benchmark_demo.py data/samples/docling-report.pdf --output benchmark_results/docling_retrieval_local.json
```

The query transformation and corrective retrieval examples default to the dedicated sample index, not the application index. To use another explicitly prepared index, pass `--path`. The parsing, parent-child, end-to-end RAG and benchmark examples take an explicit PDF path; the latter two construct isolated temporary indexes internally and need no pre-existing sample index.

## Cloud demonstrations (optional)

Only run these with an authorized public corpus/query and a configured Anthropic API key. They may incur charges. Non-direct query transformation requires explicit permission to send the query. Corrective retrieval and answer evaluation also send retrieved evidence. Do not use private documents or secrets in cloud demos.

```sh
uv run --extra document-intelligence --env-file .env python examples/query_transformation_demo.py "How does Docling recognize tables?" --strategy multi_query --allow-cloud-transformation

uv run --extra document-intelligence --env-file .env python examples/corrective_retrieval_demo.py "What model recognizes table structure?" --allow-cloud-evaluation

uv run --extra document-intelligence --env-file .env python examples/advanced_rag_demo.py data/samples/docling-report.pdf "What model does Docling use for table structure recognition?" --allow-cloud-evaluation

uv run --extra document-intelligence --env-file .env python examples/advanced_rag_demo.py data/samples/docling-report.pdf "What is Docling's proprietary internal customer billing algorithm?" --allow-cloud-evaluation

uv run --extra document-intelligence --env-file .env python examples/advanced_rag_benchmark_demo.py data/samples/docling-report.pdf --allow-cloud-evaluation --limit 5 --output benchmark_results/docling_retrieval_live.json

uv run --extra document-intelligence --env-file .env python examples/advanced_rag_benchmark_demo.py data/samples/docling-report.pdf --mode generation --allow-cloud-evaluation --limit 5 --output benchmark_results/docling_generation.json
```

The benchmark uses page-and-anchor evidence labels for 15 questions (12 answerable, 3 unanswerable), with a five-question default for cloud evaluation. Ranking metrics are not answer-quality scores. Gate acceptance is not proof of factual support. Model-based judgments and the small sample are not production quality guarantees; compare configurations using matching questions, repeat performance measurements, and manually review answers and cited passages.

## Integration and safety boundaries

- Existing application retrieval remains scoped to sessions. Corrective RAG is opt-in via trusted application registration and uses privacy-restricted local inference inside the private knowledge path; the public cloud examples are separate.
- The corrective workflow bounds corrections, query fan-out and evidence context. Insufficient evidence produces an abstention. Citations are checked against available source IDs; valid IDs alone cannot prove factual support.
- Retrieved passages are treated as untrusted reference data. Prompt instructions reduce, but cannot eliminate, prompt-injection risk.
- The default Docker API is not automatically connected to the sample corpus. It does not download documents on startup.
- Commit source, tests, scripts, this guide, the original CC BY 4.0 Docling sample PDF and its attribution. Do not commit generated indexes, benchmark reports, credentials, private documents or local database contents.

Run the regression suite with:

```sh
uv run --extra document-intelligence pytest -q
```

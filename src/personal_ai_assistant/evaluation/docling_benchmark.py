"""Human-authored benchmark for Docling Technical Report v1.0, arXiv:2408.09869v5.

The reference answers describe that report, not the current Docling release.
Labels use physical, one-based PDF pages and short lexical anchors; the PDF
itself is not bundled. Source: https://arxiv.org/pdf/2408.09869v5
"""
from personal_ai_assistant.evaluation.document_benchmark import (
    DocumentBenchmark, DocumentBenchmarkCase, EvidenceLabel,
)


def build_docling_benchmark() -> DocumentBenchmark:
    E = EvidenceLabel
    C = DocumentBenchmarkCase
    # Interleave unanswerable cases so short live runs exercise abstention too.
    return DocumentBenchmark('Docling Technical Report v1.0 — evidence benchmark', (
        C('What model does Docling use for table structure recognition?', 'factual',
          'TableFormer.', (E(1, 2, ('TableFormer',)), E(3, 3, ('TableFormer',)), E(4, 3, ('TableFormer',)))),
        C('What two tasks must the PDF backend support?', 'multi_requirement',
          'Read page text with coordinates and render page images.', (E(2, 3, ('coordinates', 'render')),)),
        C("What is Docling's proprietary internal customer billing algorithm?", 'unanswerable', None),
        C('Which OCR library did the initial release described in the report use?', 'factual',
          'EasyOCR.', (E(4, 3, ('EasyOCR',)),)),
        C('Which two structured export formats does the report describe?', 'keyword',
          'JSON and Markdown.', (E(2, 3, ('JSON', 'Markdown')), E(4, 2, ('JSON', 'Markdown')))),
        C('Which annotated dataset was used to retrain the layout detector?', 'factual',
          'DocLayNet.', (E(1, 1, ('DocLayNet',)), E(3, 3, ('DocLayNet', 'RT-DETR')))),
        C('How can I configure Kubernetes cluster replication?', 'unanswerable', None),
        C('How are the recognized table structures connected back to original text?', 'paraphrase',
          'The predicted structure is aligned with the original PDF text cells so retranscription is unnecessary.',
          (E(4, 3, ('TableFormer', 'PDF cells')),)),
        C('Which PDF backend is suggested for resource-constrained systems, and what is the drawback?',
          'multi_requirement', 'pypdfium uses fewer resources but can reduce table recovery quality.',
          (E(4, 3, ('pypdfium', 'quality')), E(3, 1, ('pypdfium', 'backup')))),
        C('How large was the evaluation corpus in the performance section?', 'factual',
          '225 pages.', (E(4, 3, ('225',)), E(5, 3, ('225',)))),
        C('What was the quarterly revenue from Docling subscriptions in 2025?', 'unanswerable', None),
        C('Which package defines the assembled document representation?', 'keyword',
          'docling-core.', (E(4, 3, ('docling-core',)),)),
        C('Which package connects Docling document output to optimized chunking for RAG?', 'semantic',
          'quackling.', (E(5, 3, ('quackling',)),)),
        C('What type of information can the final document post-processing enrich?', 'semantic',
          'Language, reading order, caption associations, and descriptive metadata.',
          (E(2, 2, ('metadata', 'language')), E(4, 3, ('metadata', 'language')))),
        C('What thread counts were used in the performance comparison?', 'factual',
          '4 and 16 threads.', (E(4, 3, ('16', 'thread budget')), E(5, 2, ('16', 'threads')))),
    ))

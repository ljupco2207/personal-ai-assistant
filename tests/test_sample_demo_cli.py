"""Example CLI defaults and cloud opt-in, without a cloud SDK or model downloads."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from runpy import run_path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]


class SampleDemoCLITests(unittest.IsolatedAsyncioTestCase):
    async def test_direct_retrieval_does_not_use_cloud(self):
        main = run_path(str(ROOT / "examples/query_transformation_demo.py"))["main"]
        embedding = SimpleNamespace(model_id="model", dimensions=1, embed=Mock(return_value=[[1.0]]))
        store = SimpleNamespace(count=lambda: 1, search=Mock(return_value=[]))
        modules = {
            "personal_ai_assistant.rag.chroma_vector_store": SimpleNamespace(ChromaVectorStore=Mock(return_value=store)),
            "personal_ai_assistant.rag.local_embedding_provider": SimpleNamespace(LocalEmbeddingProvider=Mock(return_value=embedding)),
            "anthropic": None,  # Any attempted runtime import fails.
        }
        with TemporaryDirectory() as path, patch.dict(sys.modules, modules), patch.object(
                sys, "argv", ["demo", "question", "--path", path]), redirect_stdout(StringIO()) as output:
            await main()
        self.assertIn("Effective strategy: direct", output.getvalue())
        store.search.assert_called_once_with(query_embedding=[1.0], k=3)

    async def test_non_direct_requires_explicit_permission(self):
        main = run_path(str(ROOT / "examples/query_transformation_demo.py"))["main"]
        with patch.dict(sys.modules, {"anthropic": None}), patch.object(
                sys, "argv", ["demo", "question", "--strategy", "hyde"]), redirect_stderr(StringIO()) as output:
            with self.assertRaises(SystemExit) as caught:
                await main()
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("--allow-cloud-transformation", output.getvalue())

    async def test_corrective_requires_explicit_permission(self):
        main = run_path(str(ROOT / "examples/corrective_retrieval_demo.py"))["main"]
        with patch.dict(sys.modules, {"anthropic": None}), patch.object(
                sys, "argv", ["demo", "question"]), redirect_stderr(StringIO()) as output:
            with self.assertRaises(SystemExit) as caught:
                await main()
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("--allow-cloud-evaluation", output.getvalue())

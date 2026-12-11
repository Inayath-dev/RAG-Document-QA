"""Test the RAG logic without making paid or live API requests."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from main import (BASE, NOT_FOUND, chunk_text, load_documents, build_index,
                  retrieve, gemini_answer, check_answer, embed)


def embedding_response(vectors):
    return SimpleNamespace(embeddings=[SimpleNamespace(values=v) for v in vectors])


class TestDocumentQA(unittest.TestCase):
    def setUp(self):
        self.chunks = load_documents(BASE / "documents")
        self.client = Mock()
        # Artificial vectors are only test data, not actual Gemini embeddings.
        vectors = [[int(i == j) for j in range(9)] for i in range(9)]
        self.client.models.embed_content.return_value = embedding_response(vectors)
        self.index = build_index(self.chunks, self.client)

    def passages_for(self, source):
        i = next(i for i, c in enumerate(self.chunks) if c["source"] == source)
        query = [int(j == i) for j in range(9)]
        self.client.models.embed_content.return_value = embedding_response([query])
        return retrieve("Test question", self.chunks, self.index, self.client)

    def test_chunk_overlap(self):
        self.assertEqual(chunk_text("one two three four five", 3, 1),
                         ["one two three", "three four five"])
        self.assertEqual(chunk_text("\n\n"), [])

    def test_load_and_embed(self):
        self.assertEqual(len(self.chunks), 9)
        self.assertEqual(self.index.shape, (9, 9))
        call = self.client.models.embed_content.call_args.kwargs
        self.assertEqual(call["config"]["task_type"], "RETRIEVAL_DOCUMENT")
        self.assertEqual(len(call["contents"]), 9)

    def test_empty_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "empty.txt").write_text(" ")
            with self.assertRaises(ValueError):
                load_documents(folder)

    def test_invalid_embedding(self):
        self.client.models.embed_content.return_value = embedding_response([[0, 0]])
        with self.assertRaises(ValueError):
            embed(self.client, ["Question"], "RETRIEVAL_QUERY")

    def test_retrieval(self):
        passages = self.passages_for("library.txt, chunk 1")
        self.assertEqual(len(passages), 1)
        self.assertEqual(passages[0][0]["source"], "library.txt, chunk 1")
        self.assertAlmostEqual(passages[0][1], 1.0)
        call = self.client.models.embed_content.call_args.kwargs
        self.assertEqual(call["config"]["task_type"], "RETRIEVAL_QUERY")

    def test_top_three(self):
        self.client.models.embed_content.return_value = embedding_response(
            [[1, 1, 1, 1, 0, 0, 0, 0, 0]])
        passages = retrieve("Question", self.chunks, self.index, self.client)
        self.assertEqual(len(passages), 3)
        self.assertAlmostEqual(passages[0][1], 0.5)

    def test_library_answer(self):
        passages = self.passages_for("library.txt, chunk 1")
        quote = "The library opening hours are 9 AM to 5 PM from Monday to Friday."
        self.client.models.generate_content.return_value = SimpleNamespace(
            text=json.dumps([{"id": 1, "quote": quote}]))
        answer = gemini_answer("When does the library open?", passages, self.client, "test-model")
        self.assertEqual(answer, quote + " [library.txt, chunk 1]")
        prompt = self.client.models.generate_content.call_args.kwargs["contents"]
        self.assertIn("When does the library open?", prompt)
        self.assertIn(quote, prompt)

    def test_unrelated_question(self):
        self.client.models.embed_content.return_value = embedding_response([[-1] * 9])
        passages = retrieve("Who invented the telephone?", self.chunks, self.index, self.client)
        self.assertEqual(passages, [])
        self.assertEqual(gemini_answer("Who invented the telephone?", passages,
                                      self.client, "test-model"), NOT_FOUND)
        self.client.models.generate_content.assert_not_called()

    def test_related_but_missing(self):
        passages = self.passages_for("library.txt, chunk 1")
        self.client.models.generate_content.return_value = SimpleNamespace(text="[]")
        self.assertEqual(gemini_answer("What is the library phone number?", passages,
                                      self.client, "test-model"), NOT_FOUND)

    def test_missing_day(self):
        passages = self.passages_for("library.txt, chunk 1")
        self.client.models.generate_content.return_value = SimpleNamespace(text="[]")
        self.assertEqual(gemini_answer("What are the library opening hours on Saturday?",
                                      passages, self.client, "test-model"), NOT_FOUND)

    def test_fabricated_citation(self):
        passages = self.passages_for("library.txt, chunk 1")
        for raw in ['[{"id": 99, "quote": "fake"}]',
                    '[{"id": 1, "quote": "fake"}]',
                    '[{"id": true, "quote": "The library"}]']:
            self.assertEqual(check_answer(raw, passages), NOT_FOUND)

    def test_invalid_response(self):
        passages = self.passages_for("library.txt, chunk 1")
        for raw in ["invalid JSON", "[]", "{}", '[{"id": 1, "quote": null}]']:
            self.assertEqual(check_answer(raw, passages), NOT_FOUND)


if __name__ == "__main__":
    unittest.main()

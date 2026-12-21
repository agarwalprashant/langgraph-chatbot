"""Unit tests for PostgreSQL configuration and Qdrant document operations."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.documents import Document

from persistence import QdrantDocumentStore, database_url, qdrant_url


class FakeEmbeddings:
    def embed_documents(self, texts):
        return [[0.1, 0.2] for _ in texts]

    def embed_query(self, _query):
        return [0.3, 0.4]


class FakeQdrantClient:
    def __init__(self, points=None):
        self.points = points or []
        self.deleted = []
        self.upserts = []
        self.queries = []
        self.scrolls = []

    def delete(self, **kwargs):
        self.deleted.append(kwargs)

    def upsert(self, **kwargs):
        self.upserts.append(kwargs)

    def query_points(self, **kwargs):
        self.queries.append(kwargs)
        return SimpleNamespace(points=self.points)

    def scroll(self, **kwargs):
        self.scrolls.append(kwargs)
        return self.points, None


class ProductionPersistenceTests(unittest.TestCase):
    def test_database_url_requires_postgresql_scheme(self):
        with patch.dict(os.environ, {"DATABASE_URL": "sqlite:///not-production"}, clear=False):
            with self.assertRaisesRegex(RuntimeError, "PostgreSQL"):
                database_url()

    def test_qdrant_url_requires_http_scheme(self):
        with patch.dict(os.environ, {"QDRANT_URL": "localhost:6333"}, clear=False):
            with self.assertRaisesRegex(RuntimeError, "HTTP"):
                qdrant_url()

    def test_document_replacement_deletes_only_the_thread_then_upserts_vectors(self):
        client = FakeQdrantClient()
        store = QdrantDocumentStore(client, "documents", FakeEmbeddings())
        documents = [Document(page_content="Page one")]
        chunks = [Document(page_content="chunk one", metadata={"page": 0})]

        metadata = store.replace_thread_document("thread-1", "guide.pdf", documents, chunks)

        self.assertEqual(metadata, {"filename": "guide.pdf", "documents": 1, "chunks": 1})
        self.assertEqual(client.deleted[0]["points_selector"].filter.must[0].match.value, "thread-1")
        point = client.upserts[0]["points"][0]
        self.assertEqual(point.payload["thread_id"], "thread-1")
        self.assertEqual(point.payload["page_number"], 1)

    def test_similarity_search_is_scoped_to_the_thread(self):
        points = [
            SimpleNamespace(
                payload={"filename": "guide.pdf", "content": "Stored answer", "page_number": 2}
            )
        ]
        client = FakeQdrantClient(points)
        store = QdrantDocumentStore(client, "documents", FakeEmbeddings())

        result = store.search("What is stored?", "thread-1")

        self.assertEqual(result["source_file"], "guide.pdf")
        self.assertEqual(result["chunks"], [{"text": "Stored answer", "page": 2}])
        self.assertEqual(client.queries[0]["query_filter"].must[0].match.value, "thread-1")


if __name__ == "__main__":
    unittest.main()

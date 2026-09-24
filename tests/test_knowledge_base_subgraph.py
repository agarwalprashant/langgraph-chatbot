"""Tests for deterministic retrieval-first PDF answers."""

import asyncio
import unittest

from langchain_core.messages import AIMessage

from subgraphs.knowledge_base import build_knowledge_base_subgraph


class FakeKnowledgeSearch:
    def __init__(self, result):
        self.result = result
        self.calls = []

    async def ainvoke(self, arguments):
        self.calls.append(arguments)
        return self.result


class FakeModel:
    def __init__(self):
        self.calls = []

    async def ainvoke(self, messages):
        self.calls.append(messages)
        return AIMessage(content="The policy has a seven-day refund window.")


class KnowledgeBaseSubgraphTests(unittest.TestCase):
    def test_retrieves_first_and_appends_deterministic_page_citations(self):
        search = FakeKnowledgeSearch(
            {
                "source_file": "policy.pdf",
                "chunks": [
                    {"page": 3, "text": "Refund requests are accepted within seven days."},
                    {"page": 5, "text": "Contact support with an order number."},
                ],
            }
        )
        model = FakeModel()
        graph = build_knowledge_base_subgraph(model, search)

        result = asyncio.run(
            graph.ainvoke({"query": "What is the refund window?", "thread_id": "pdf-thread"})
        )

        self.assertEqual(
            search.calls,
            [{"query": "What is the refund window?", "thread_id": "pdf-thread"}],
        )
        self.assertEqual(result["tools_used"], ["search_knowledge_base"])
        self.assertEqual(len(model.calls), 1)
        self.assertIn("Sources: policy.pdf, pages 3, 5", result["messages"][-1].content)

    def test_missing_pdf_skips_model_and_returns_safe_message(self):
        search = FakeKnowledgeSearch({"error": "No PDF is indexed for this chat."})
        model = FakeModel()
        graph = build_knowledge_base_subgraph(model, search)

        result = asyncio.run(
            graph.ainvoke({"query": "Summarize my PDF", "thread_id": "empty-thread"})
        )

        self.assertEqual(len(model.calls), 0)
        self.assertIn("Please upload a PDF first", result["messages"][-1].content)


if __name__ == "__main__":
    unittest.main()

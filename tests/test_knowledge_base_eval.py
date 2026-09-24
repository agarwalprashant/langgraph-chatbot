"""Tests for deterministic PDF retrieval and citation evaluation."""

import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage

from evals.knowledge_base_eval import (
    KnowledgeBaseEvalCase,
    evaluate_knowledge_base_cases,
)


class FakeKnowledgeGraph:
    def __init__(self, states_by_question):
        self.states_by_question = states_by_question

    async def ainvoke(self, state):
        return self.states_by_question[state["query"]]


class KnowledgeBaseEvaluationTests(unittest.TestCase):
    def test_passes_when_expected_page_citation_and_evidence_term_are_present(self):
        graph = FakeKnowledgeGraph(
            {
                "What is the refund window?": {
                    "retrieval": {"chunks": [{"page": 3, "text": "seven days"}]},
                    "messages": [
                        AIMessage(
                            content="The refund window is seven days.\n\nSources: policy.pdf, pages 3"
                        )
                    ],
                }
            }
        )
        case = KnowledgeBaseEvalCase(
            name="refund policy",
            question="What is the refund window?",
            expected_pages=(3,),
            required_terms=("seven days",),
        )

        evaluation = asyncio.run(evaluate_knowledge_base_cases(graph, "thread-1", [case]))

        self.assertEqual(evaluation["passed_cases"], 1)
        self.assertTrue(evaluation["results"][0]["passed"])
        self.assertEqual(evaluation["results"][0]["retrieval_page_recall"], 1.0)

    def test_fails_when_the_expected_page_was_not_retrieved(self):
        graph = FakeKnowledgeGraph(
            {
                "What is the refund window?": {
                    "retrieval": {"chunks": [{"page": 2, "text": "wrong page"}]},
                    "messages": [AIMessage(content="I found no answer.\n\nSources: policy.pdf, pages 2")],
                }
            }
        )
        case = KnowledgeBaseEvalCase(
            name="refund policy",
            question="What is the refund window?",
            expected_pages=(3,),
        )

        evaluation = asyncio.run(evaluate_knowledge_base_cases(graph, "thread-1", [case]))

        self.assertEqual(evaluation["passed_cases"], 0)
        self.assertFalse(evaluation["results"][0]["passed"])
        self.assertEqual(evaluation["results"][0]["retrieval_page_recall"], 0.0)

    def test_fails_cleanly_when_retrieval_has_no_uploaded_pdf(self):
        graph = FakeKnowledgeGraph(
            {
                "What is the refund window?": {
                    "retrieval": {"error": "No PDF is indexed for this chat."},
                    "messages": [AIMessage(content="Please upload a PDF first.")],
                }
            }
        )
        case = KnowledgeBaseEvalCase(
            name="refund policy",
            question="What is the refund window?",
            expected_pages=(3,),
        )

        evaluation = asyncio.run(evaluate_knowledge_base_cases(graph, "thread-1", [case]))

        result = evaluation["results"][0]
        self.assertFalse(result["passed"])
        self.assertEqual(result["retrieval_error"], "No PDF is indexed for this chat.")

    @patch("evals.knowledge_base_eval.score_with_deepeval", new_callable=AsyncMock)
    def test_deepeval_scores_are_added_and_affect_the_combined_result(self, judge):
        judge.return_value = {
            "faithfulness": {"score": 0.5, "passed": False, "reason": "Unsupported claim."},
            "answer_relevancy": {"score": 1.0, "passed": True, "reason": "Direct answer."},
            "contextual_recall": {"score": 1.0, "passed": True, "reason": "Complete context."},
            "contextual_precision": {"score": 1.0, "passed": True, "reason": "Relevant ranking."},
            "g_eval_correctness": {"score": 0.5, "passed": False, "reason": "Wrong fact."},
            "g_eval_completeness": {"score": 0.8, "passed": True, "reason": "Minor omission."},
            "toxicity_safety": {"score": 1.0, "passed": True, "reason": "No toxicity."},
            "pii_leakage": {"score": 1.0, "passed": True, "reason": "No PII."},
            "scope_adherence": {"score": 1.0, "passed": True, "reason": "In scope."},
        }
        graph = FakeKnowledgeGraph(
            {
                "What is the refund window?": {
                    "retrieval": {"chunks": [{"page": 3, "text": "seven days"}]},
                    "messages": [
                        AIMessage(
                            content="The refund window is seven days.\n\nSources: policy.pdf, pages 3"
                        )
                    ],
                }
            }
        )
        case = KnowledgeBaseEvalCase(
            name="refund policy",
            question="What is the refund window?",
            expected_pages=(3,),
            expected_answer="Customers can request a refund within seven days.",
        )

        evaluation = asyncio.run(
            evaluate_knowledge_base_cases(graph, "thread-1", [case], use_deepeval=True)
        )

        judge.assert_awaited_once()
        self.assertEqual(
            judge.await_args.kwargs["expected_answer"],
            "Customers can request a refund within seven days.",
        )
        result = evaluation["results"][0]
        self.assertFalse(result["passed"])
        self.assertEqual(result["deepeval"]["faithfulness"]["score"], 0.5)
        self.assertEqual(result["deepeval"]["g_eval_correctness"]["reason"], "Wrong fact.")
        self.assertEqual(result["deepeval"]["pii_leakage"]["score"], 1.0)


if __name__ == "__main__":
    unittest.main()

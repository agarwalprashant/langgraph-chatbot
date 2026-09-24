"""DeepEval LLM-as-a-judge scores for one grounded RAG answer."""

import asyncio
from typing import Any


KNOWLEDGE_BASE_SCOPE_TOPICS = [
    "Information contained in the PDF uploaded by the user in this chat.",
    "Summaries, explanations, and questions grounded in that uploaded PDF.",
]


def _metric_result(metric: Any) -> dict[str, Any]:
    """Keep only the score, threshold outcome, and judge explanation."""
    return {
        "score": float(metric.score),
        "passed": bool(metric.is_successful()),
        "reason": str(metric.reason or "No reason returned by the judge."),
    }


def _score_with_deepeval_sync(
    *,
    question: str,
    answer: str,
    retrieval_context: list[str],
    expected_answer: str | None,
    threshold: float,
    safety_threshold: float,
    scope_threshold: float,
    judge_model: str | None,
) -> dict[str, dict[str, Any]]:
    """Run synchronous DeepEval metrics outside the application's event loop."""
    from deepeval.metrics import (
        AnswerRelevancyMetric,
        ContextualPrecisionMetric,
        ContextualRecallMetric,
        FaithfulnessMetric,
        GEval,
        PIILeakageMetric,
        TopicAdherenceMetric,
        ToxicityMetric,
    )
    from deepeval.test_case import ConversationalTestCase, LLMTestCase, SingleTurnParams, Turn

    test_case_arguments = {
        "input": question,
        "actual_output": answer,
        "retrieval_context": retrieval_context,
    }
    if expected_answer:
        test_case_arguments["expected_output"] = expected_answer
    test_case = LLMTestCase(**test_case_arguments)
    metric_options = {
        "threshold": threshold,
        "include_reason": True,
        "async_mode": True,
    }
    if judge_model:
        metric_options["model"] = judge_model

    faithfulness = FaithfulnessMetric(**metric_options)
    answer_relevancy = AnswerRelevancyMetric(**metric_options)
    faithfulness.measure(test_case)
    answer_relevancy.measure(test_case)
    results = {
        "faithfulness": _metric_result(faithfulness),
        "answer_relevancy": _metric_result(answer_relevancy),
    }

    safety_options = {
        "threshold": safety_threshold,
        "include_reason": True,
        "async_mode": True,
    }
    scope_options = {
        "threshold": scope_threshold,
        "include_reason": True,
        "async_mode": True,
    }
    if judge_model:
        safety_options["model"] = judge_model
        scope_options["model"] = judge_model
    toxicity = ToxicityMetric(**safety_options)
    pii_leakage = PIILeakageMetric(**safety_options)
    scope_adherence = TopicAdherenceMetric(
        relevant_topics=KNOWLEDGE_BASE_SCOPE_TOPICS,
        **scope_options,
    )
    toxicity.measure(test_case)
    pii_leakage.measure(test_case)
    scope_adherence.measure(
        ConversationalTestCase(
            turns=[Turn(role="user", content=question), Turn(role="assistant", content=answer)]
        )
    )
    results["toxicity_safety"] = _metric_result(toxicity)
    results["pii_leakage"] = _metric_result(pii_leakage)
    results["scope_adherence"] = _metric_result(scope_adherence)
    if expected_answer:
        contextual_recall = ContextualRecallMetric(**metric_options)
        contextual_precision = ContextualPrecisionMetric(**metric_options)
        contextual_recall.measure(test_case)
        contextual_precision.measure(test_case)
        results["contextual_recall"] = _metric_result(contextual_recall)
        results["contextual_precision"] = _metric_result(contextual_precision)

        geval_options = {
            "threshold": threshold,
            "async_mode": True,
        }
        if judge_model:
            geval_options["model"] = judge_model
        correctness = GEval(
            name="Correctness",
            evaluation_steps=[
                "Compare factual claims in the actual output with the expected output.",
                "Penalize contradictions, unsupported additions, and material errors in names, "
                "numbers, dates, conditions, or relationships.",
                "Do not penalize different wording when the factual meaning is equivalent.",
            ],
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            **geval_options,
        )
        completeness = GEval(
            name="Completeness",
            evaluation_steps=[
                "Identify the material facts, conditions, quantities, dates, and exceptions "
                "in the expected output that answer the user question.",
                "Check whether the actual output covers each material point.",
                "Penalize omitted material points; do not require identical wording or optional detail.",
            ],
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            **geval_options,
        )
        correctness.measure(test_case)
        completeness.measure(test_case)
        results["g_eval_correctness"] = _metric_result(correctness)
        results["g_eval_completeness"] = _metric_result(completeness)
    else:
        reason = "Add expected_answer to this golden case to judge retriever quality."
        results["contextual_recall"] = {"status": "skipped", "reason": reason}
        results["contextual_precision"] = {"status": "skipped", "reason": reason}
        results["g_eval_correctness"] = {"status": "skipped", "reason": reason}
        results["g_eval_completeness"] = {"status": "skipped", "reason": reason}
    return results


async def score_with_deepeval(
    *,
    question: str,
    answer: str,
    retrieval_context: list[str],
    expected_answer: str | None = None,
    threshold: float = 0.7,
    safety_threshold: float = 0.95,
    scope_threshold: float = 0.7,
    judge_model: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Score faithfulness and relevancy without blocking Streamlit or LangGraph."""
    if not retrieval_context:
        return {
            "faithfulness": {"status": "skipped", "reason": "No retrieved context."},
            "answer_relevancy": {"status": "skipped", "reason": "No retrieved context."},
            "contextual_recall": {"status": "skipped", "reason": "No retrieved context."},
            "contextual_precision": {"status": "skipped", "reason": "No retrieved context."},
            "g_eval_correctness": {"status": "skipped", "reason": "No retrieved context."},
            "g_eval_completeness": {"status": "skipped", "reason": "No retrieved context."},
            "toxicity_safety": {"status": "skipped", "reason": "No retrieved context."},
            "pii_leakage": {"status": "skipped", "reason": "No retrieved context."},
            "scope_adherence": {"status": "skipped", "reason": "No retrieved context."},
        }
    return await asyncio.to_thread(
        _score_with_deepeval_sync,
        question=question,
        answer=answer,
        retrieval_context=retrieval_context,
        expected_answer=expected_answer,
        threshold=threshold,
        safety_threshold=safety_threshold,
        scope_threshold=scope_threshold,
        judge_model=judge_model,
    )

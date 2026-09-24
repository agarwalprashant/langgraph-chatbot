"""Rule-based pipeline evaluation for the Knowledge Base subgraph."""

from dataclasses import asdict, dataclass
from typing import Any

from evals.deepeval_judge import score_with_deepeval


@dataclass(frozen=True)
class KnowledgeBaseEvalCase:
    """One manually verified question about an uploaded PDF."""

    name: str
    question: str
    expected_pages: tuple[int, ...]
    expected_answer: str | None = None
    required_terms: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, raw_case: dict[str, Any]) -> "KnowledgeBaseEvalCase":
        name = str(raw_case.get("name", "")).strip()
        question = str(raw_case.get("question", "")).strip()
        expected_pages = raw_case.get("expected_pages", [])
        expected_answer = raw_case.get("expected_answer")
        required_terms = raw_case.get("required_terms", [])

        if not name or not question:
            raise ValueError("Each evaluation case needs a non-empty name and question.")
        if not isinstance(expected_pages, list) or not expected_pages:
            raise ValueError(f"'{name}' needs at least one expected_pages value.")
        if not all(isinstance(page, int) and page > 0 for page in expected_pages):
            raise ValueError(f"'{name}' expected_pages must contain positive page numbers.")
        if not isinstance(required_terms, list) or not all(
            isinstance(term, str) and term.strip() for term in required_terms
        ):
            raise ValueError(f"'{name}' required_terms must be a list of non-empty strings.")
        if expected_answer is not None and (
            not isinstance(expected_answer, str) or not expected_answer.strip()
        ):
            raise ValueError(f"'{name}' expected_answer must be a non-empty string when provided.")

        return cls(
            name=name,
            question=question,
            expected_pages=tuple(sorted(set(expected_pages))),
            expected_answer=expected_answer.strip() if expected_answer else None,
            required_terms=tuple(term.strip() for term in required_terms),
        )


@dataclass(frozen=True)
class KnowledgeBaseEvalResult:
    """Deterministic retrieval, citation, and answer-coverage checks for one case."""

    name: str
    question: str
    expected_pages: list[int]
    expected_answer: str | None
    retrieved_pages: list[int]
    retrieval_page_recall: float
    has_source_citation: bool
    missing_required_terms: list[str]
    retrieval_error: str | None
    deepeval: dict[str, Any] | None
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _pages_from_retrieval(retrieval: dict[str, Any]) -> set[int]:
    return {
        chunk.get("page")
        for chunk in retrieval.get("chunks", [])
        if isinstance(chunk, dict) and isinstance(chunk.get("page"), int)
    }


def _context_from_retrieval(retrieval: dict[str, Any]) -> list[str]:
    """Pass only retrieved chunk text to DeepEval's faithfulness judge."""
    return [
        str(chunk.get("text", "")).strip()
        for chunk in retrieval.get("chunks", [])
        if isinstance(chunk, dict) and str(chunk.get("text", "")).strip()
    ]


async def evaluate_knowledge_base_cases(
    graph: Any,
    thread_id: str,
    cases: list[KnowledgeBaseEvalCase],
    *,
    use_deepeval: bool = False,
    deepeval_threshold: float = 0.7,
    deepeval_safety_threshold: float = 0.95,
    deepeval_scope_threshold: float = 0.7,
    deepeval_judge_model: str | None = None,
) -> dict[str, Any]:
    """Run manually verified golden cases against one in-memory uploaded PDF."""
    results: list[KnowledgeBaseEvalResult] = []

    for case in cases:
        state = await graph.ainvoke({"query": case.question, "thread_id": str(thread_id)})
        retrieval = state.get("retrieval", {})
        retrieved_pages = _pages_from_retrieval(retrieval)
        expected_pages = set(case.expected_pages)
        matched_pages = expected_pages & retrieved_pages
        page_recall = len(matched_pages) / len(expected_pages)
        answer = str(state.get("messages", [])[-1].content) if state.get("messages") else ""
        normalized_answer = answer.casefold()
        missing_terms = [
            term for term in case.required_terms if term.casefold() not in normalized_answer
        ]
        retrieval_error = retrieval.get("error")
        has_source_citation = "sources:" in normalized_answer
        deterministic_passed = (
            retrieval_error is None
            and page_recall == 1.0
            and has_source_citation
            and not missing_terms
        )
        deepeval_result = None
        if use_deepeval and retrieval_error is None:
            try:
                deepeval_result = await score_with_deepeval(
                    question=case.question,
                    answer=answer,
                    retrieval_context=_context_from_retrieval(retrieval),
                    expected_answer=case.expected_answer,
                    threshold=deepeval_threshold,
                    safety_threshold=deepeval_safety_threshold,
                    scope_threshold=deepeval_scope_threshold,
                    judge_model=deepeval_judge_model,
                )
            except Exception as error:
                deepeval_result = {
                    "faithfulness": {
                        "status": "error",
                        "reason": f"DeepEval judge failed: {type(error).__name__}.",
                    },
                    "answer_relevancy": {
                        "status": "error",
                        "reason": f"DeepEval judge failed: {type(error).__name__}.",
                    },
                    "contextual_recall": {
                        "status": "error",
                        "reason": f"DeepEval judge failed: {type(error).__name__}.",
                    },
                    "contextual_precision": {
                        "status": "error",
                        "reason": f"DeepEval judge failed: {type(error).__name__}.",
                    },
                    "g_eval_correctness": {
                        "status": "error",
                        "reason": f"DeepEval judge failed: {type(error).__name__}.",
                    },
                    "g_eval_completeness": {
                        "status": "error",
                        "reason": f"DeepEval judge failed: {type(error).__name__}.",
                    },
                    "toxicity_safety": {
                        "status": "error",
                        "reason": f"DeepEval judge failed: {type(error).__name__}.",
                    },
                    "pii_leakage": {
                        "status": "error",
                        "reason": f"DeepEval judge failed: {type(error).__name__}.",
                    },
                    "scope_adherence": {
                        "status": "error",
                        "reason": f"DeepEval judge failed: {type(error).__name__}.",
                    },
                }
        applied_judges = [
            metric
            for metric in (deepeval_result or {}).values()
            if metric.get("status") != "skipped"
        ]
        deepeval_passed = deepeval_result is None or (
            bool(applied_judges) and all(metric.get("passed", False) for metric in applied_judges)
        )
        passed = deterministic_passed and deepeval_passed
        results.append(
            KnowledgeBaseEvalResult(
                name=case.name,
                question=case.question,
                expected_pages=sorted(expected_pages),
                expected_answer=case.expected_answer,
                retrieved_pages=sorted(retrieved_pages),
                retrieval_page_recall=page_recall,
                has_source_citation=has_source_citation,
                missing_required_terms=missing_terms,
                retrieval_error=retrieval_error,
                deepeval=deepeval_result,
                passed=passed,
            )
        )

    return {
        "total_cases": len(results),
        "passed_cases": sum(result.passed for result in results),
        "results": [result.to_dict() for result in results],
        "note": (
            "This report always includes deterministic retrieval and citation checks. "
            "When enabled, it also includes DeepEval's generator and retriever metrics."
        ),
    }

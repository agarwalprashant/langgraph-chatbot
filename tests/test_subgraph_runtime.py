"""Tests for subgraph failure isolation and metadata-only observability."""

import asyncio
import unittest

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from subgraphs.runtime import get_observability_events, run_isolated_subgraph


class SuccessfulGraph:
    async def ainvoke(self, input_state, config):
        return {
            "messages": [
                HumanMessage(content="test query"),
                ToolMessage(content="tool result", name="web_search", tool_call_id="call-1"),
                AIMessage(content="grounded answer"),
            ]
        }


class FailingGraph:
    async def ainvoke(self, input_state, config):
        raise RuntimeError("upstream failure")


class SlowGraph:
    async def ainvoke(self, input_state, config):
        await asyncio.sleep(0.05)
        return {"messages": [AIMessage(content="too late")]}


class SubgraphRuntimeTests(unittest.TestCase):
    def test_success_records_tool_names_without_tool_content(self):
        result = asyncio.run(
            run_isolated_subgraph(
                agent="news_agent",
                graph=SuccessfulGraph(),
                input_state={"messages": [HumanMessage(content="test query")]},
                thread_id="success-thread",
            )
        )

        self.assertEqual(result.content, "grounded answer")
        self.assertEqual(result.status, "completed")
        events = get_observability_events("success-thread")
        self.assertEqual(events[-1]["event"], "completed")
        self.assertEqual(events[-1]["tools"], ["web_search"])
        self.assertNotIn("tool result", str(events[-1]))

    def test_exception_returns_safe_fallback_and_records_failure(self):
        result = asyncio.run(
            run_isolated_subgraph(
                agent="career_agent",
                graph=FailingGraph(),
                input_state={"messages": [HumanMessage(content="test query")]},
                thread_id="failure-thread",
            )
        )

        self.assertEqual(result.status, "failed")
        self.assertIn("temporarily unavailable", result.content)
        events = get_observability_events("failure-thread")
        self.assertEqual(events[-1]["event"], "failed")
        self.assertEqual(events[-1]["error_type"], "RuntimeError")

    def test_timeout_returns_safe_fallback_and_records_timeout(self):
        result = asyncio.run(
            run_isolated_subgraph(
                agent="news_agent",
                graph=SlowGraph(),
                input_state={"messages": [HumanMessage(content="test query")]},
                thread_id="timeout-thread",
                timeout_seconds=0.001,
            )
        )

        self.assertEqual(result.status, "failed")
        events = get_observability_events("timeout-thread")
        self.assertEqual(events[-1]["event"], "timed_out")


if __name__ == "__main__":
    unittest.main()

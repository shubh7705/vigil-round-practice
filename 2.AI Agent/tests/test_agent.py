import unittest
from typing import Any
from langchain_core.messages import AIMessage

from agent import MAX_ITERATIONS, build_agent, run_agent
from tools import analyze_logs, calculator, check_ip, security_lookup


class FakeBoundLLM:
    """Minimal mock LLM supporting bind_tools and scripted responses."""

    def __init__(self, responses: list[AIMessage] | Exception):
        self._responses = responses
        self._idx = 0

    def bind_tools(self, tools: list[Any]) -> "FakeBoundLLM":
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        if isinstance(self._responses, Exception):
            raise self._responses
        resp = self._responses[self._idx]
        if self._idx < len(self._responses) - 1:
            self._idx += 1
        return resp


class TestCustomTools(unittest.TestCase):
    def test_calculator_valid(self) -> None:
        self.assertEqual(calculator.invoke({"expression": "245 * 18"}), "4410")
        self.assertEqual(calculator.invoke({"expression": "(10 + 5) / 3"}), "5")

    def test_calculator_divide_by_zero(self) -> None:
        res = calculator.invoke({"expression": "100 / 0"})
        self.assertIn("Division by zero", res)

    def test_calculator_blocks_arbitrary_code(self) -> None:
        res = calculator.invoke({"expression": "__import__('os').system('echo hi')"})
        self.assertIn("Error: Invalid calculator input", res)

    def test_check_ip_suspicious_and_clean_and_invalid(self) -> None:
        self.assertIn("Brute force activity", check_ip.invoke({"ip_address": "192.0.2.10"}))
        self.assertIn("not listed", check_ip.invoke({"ip_address": "192.0.2.50"}))
        self.assertIn("Validation error", check_ip.invoke({"ip_address": "999.123.45.10"}))

    def test_analyze_logs(self) -> None:
        res = analyze_logs.invoke({})
        self.assertIn("192.0.2.10: 4 failed login attempts (suspicious)", res)
        self.assertIn("192.0.2.30: 1 failed login attempt(s) (below threshold)", res)

    def test_security_lookup(self) -> None:
        found = security_lookup.invoke({"topic": "SQL Injection"})
        self.assertIn("parameterized queries", found)
        missing = security_lookup.invoke({"topic": "ransomware"})
        self.assertIn("No entry found", missing)


class TestAgentGraph(unittest.TestCase):
    def test_no_tool_greeting(self) -> None:
        llm = FakeBoundLLM([AIMessage(content="Hello! How can I help you today?")])
        graph = build_agent(llm=llm)
        res = run_agent("Hello, how are you?", agent_graph=graph)
        self.assertEqual(res.status, "success")
        self.assertEqual(res.tools_used, [])
        self.assertIn("Hello", res.answer)

    def test_multi_tool_execution(self) -> None:
        llm = FakeBoundLLM([
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "check_ip", "args": {"ip_address": "192.0.2.10"}, "id": "call_1", "type": "tool_call"},
                    {"name": "security_lookup", "args": {"topic": "brute force"}, "id": "call_2", "type": "tool_call"},
                ],
            ),
            AIMessage(content="192.0.2.10 is flagged for brute force activity. Use rate limiting and MFA."),
        ])
        graph = build_agent(llm=llm)
        res = run_agent("Check 192.0.2.10 and suggest prevention techniques.", agent_graph=graph)
        self.assertEqual(res.status, "success")
        self.assertEqual(res.tools_used, ["check_ip", "security_lookup"])
        self.assertIn("rate limiting", res.answer)

    def test_max_iterations_prevents_infinite_loop(self) -> None:
        responses = [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "check_ip", "args": {"ip_address": "192.0.2.10"}, "id": f"loop_{i}", "type": "tool_call"}
                ],
            )
            for i in range(MAX_ITERATIONS + 2)
        ]
        llm = FakeBoundLLM(responses)
        graph = build_agent(llm=llm)
        res = run_agent("Loop forever", agent_graph=graph)
        self.assertEqual(res.status, "error")
        self.assertIn("Maximum execution iterations (5)", res.answer)

    def test_llm_api_failure_handled_gracefully(self) -> None:
        llm = FakeBoundLLM(RuntimeError("Simulated OpenRouter outage"))
        graph = build_agent(llm=llm)
        res = run_agent("Is 192.0.2.10 suspicious?", agent_graph=graph)
        self.assertEqual(res.status, "error")
        self.assertIn("LLM API failure", res.answer)


if __name__ == "__main__":
    unittest.main()

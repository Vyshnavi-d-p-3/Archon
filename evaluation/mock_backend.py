"""
Deterministic oracle backend for keyless, reproducible evaluation.

``python main.py eval --mock`` must run with no API key, no network, and no
``langchain`` install, yet still exercise the *whole* async pipeline:
planner -> middleware -> executor -> reflector -> synthesis -> metrics ->
report. A real LLM cannot give that (it needs a key and is non-deterministic),
and a generic fake that returns one canned string cannot drive multi-step
plans.

``OracleBackend`` solves this by deriving, from a single :class:`BenchmarkTask`,
exactly the plan / tool-call / synthesis responses the components ask for. It
routes on the system prompt (each component has a distinct one) and replays the
task's ``expected_steps`` as the "plan". The agent then runs those steps through
the real orchestrator against the mock tools.

What ``--mock`` measures is therefore plumbing determinism and step-level
mechanics (tool-selection accuracy, schema adherence, trace shape), NOT model
answer quality. That distinction is stated in the report and the README so no
one reads a mock number as a capability claim.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from agent.llm_backends import CompletionResponse

if TYPE_CHECKING:
    from evaluation.benchmarks.tasks import BenchmarkTask, ExpectedStep


# Valid, schema-satisfying arguments for each tool the benchmark suite uses.
# The mock tools ignore the actual values, so these only need to validate.
def _args_for(step: ExpectedStep) -> dict[str, Any]:
    tool = step.tool
    desc = step.description.lower()
    if tool == "web_search":
        return {"query": _query_hint(step)}
    if tool == "web_fetch":
        return {"url": "https://example.com/article"}
    if tool == "calculator":
        # edge_002 deliberately divides by zero; honour that so the error path
        # is exercised. Everything else uses a trivially valid expression.
        if "zero" in desc or "divid" in desc or "division" in desc:
            return {"expression": "100 / 0"}
        return {"expression": "2 + 2"}
    if tool == "text_analysis":
        return {"text": "Archon is a planner-executor-reflector agent.", "operation": "summarize"}
    if tool == "file_write":
        return {"filename": "archon_eval_output.txt", "content": "Deterministic mock output."}
    if tool == "file_read":
        return {"filename": "archon_eval_output.txt"}
    if tool == "rag_ingest":
        return {"text": "Deterministic mock document.", "source": "mock"}
    if tool == "rag_search":
        return {"query": "mock", "top_k": 3}
    if tool == "rag_context":
        return {"query": "mock"}
    # Unknown tool: empty args (schema validation will decide).
    return {}


def _query_hint(step: ExpectedStep) -> str:
    """Prefer the task's own expected query pattern, else the description."""
    pattern = step.expected_arg_patterns.get("query")
    if pattern:
        # Patterns look like "tokyo.*population"; turn into plain words.
        return pattern.replace(".*", " ").replace("|", " ").strip()
    return step.description


class OracleBackend:
    """An :class:`~agent.protocols.LLMBackend` that replays a benchmark task.

    Deterministic, offline, and keyless. Responses are precomputed once from
    the task and routed by the calling component's system prompt.
    """

    def __init__(self, task: BenchmarkTask):
        self._task = task
        self.call_log: list[dict[str, str]] = []

        self._plan_json = self._build_plan_json(task)
        # description (lowercased) -> executor tool-call JSON
        self._step_calls: dict[str, str] = {}
        for step in task.expected_steps:
            call = {"tool": step.tool, "arguments": _args_for(step)}
            self._step_calls[step.description.lower()] = json.dumps(call)
        self._answer = self._build_answer(task)

    @property
    def model_id(self) -> str:
        return "oracle-fake"

    async def generate(
        self,
        system_prompt: str,
        user_message: str,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        response_format: dict[str, Any] | None = None,
    ) -> CompletionResponse:
        self.call_log.append({"system": system_prompt[:120], "user": user_message[:120]})
        content = self._route(system_prompt, user_message)
        return CompletionResponse(
            content=content,
            input_tokens=len(system_prompt + user_message) // 4,
            output_tokens=len(content) // 4,
            model=self.model_id,
        )

    # ── Routing ──────────────────────────────────────────────────────

    def _route(self, system_prompt: str, user_message: str) -> str:
        sp = system_prompt.lower()
        if "task planner" in sp:
            return self._plan_json
        if "re-planning" in sp or "replan" in sp:
            return self._plan_json
        if "executor of an autonomous agent" in sp:
            return self._executor_response(user_message)
        if "reflection module" in sp:
            # Heuristics handle success/retry; only ambiguous cases reach here.
            # Keep the run moving deterministically.
            return json.dumps(
                {"verdict": "continue", "reasoning": "oracle: proceed", "confidence": 0.9}
            )
        if "synthesizing research results" in sp:
            return self._answer
        # Unknown caller: a harmless, valid tool call.
        return '{"tool": "web_search", "arguments": {"query": "archon"}}'

    def _executor_response(self, user_message: str) -> str:
        """Match the step description (longest wins to avoid substring clashes)."""
        um = user_message.lower()
        best: tuple[int, str] | None = None
        for desc, call in self._step_calls.items():
            if desc in um and (best is None or len(desc) > best[0]):
                best = (len(desc), call)
        if best is not None:
            return best[1]
        # Fallback: first step, or a safe default.
        if self._step_calls:
            return next(iter(self._step_calls.values()))
        return '{"tool": "web_search", "arguments": {"query": "archon"}}'

    # ── Builders ─────────────────────────────────────────────────────

    @staticmethod
    def _build_plan_json(task: BenchmarkTask) -> str:
        steps = [
            {
                "description": s.description,
                "tool": s.tool,
                "args": _args_for(s),
                "depends_on": [],
            }
            for s in task.expected_steps
        ] or [
            {"description": "Search for information", "tool": "web_search",
             "args": {"query": task.description[:60]}, "depends_on": []}
        ]
        return json.dumps({"reasoning": "oracle replay of expected steps", "steps": steps})

    @staticmethod
    def _build_answer(task: BenchmarkTask) -> str:
        """A deterministic answer that embeds the task's expected keywords.

        This gives the final-answer metric a stable, non-trivial signal without
        pretending to be a real synthesis — it is explicitly an oracle answer.
        """
        kws = task.expected_final_answer_contains
        kw_text = (" Key points: " + ", ".join(kws) + ".") if kws else ""
        return (
            f"Completed the task '{task.description[:80]}' using the planned steps."
            f"{kw_text}"
        )

"""Tests for DAG-parallel step execution."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from pydantic import BaseModel

from agent.async_orchestrator import build_agent
from agent.llm_backends import CompletionResponse
from agent.state import Plan, PlanStep, StepStatus
from config.settings import AgentConfig, ExecutorConfig
from evaluation.benchmarks.tasks import BENCHMARK_TASKS
from evaluation.mock_backend import OracleBackend
from tools.registry import BaseTool, ToolRegistry

# ── _topo_layers (pure) ──────────────────────────────────────────────

def test_topo_layers_groups_by_dependency():
    agent = build_agent(use_mock_tools=True,
                        llm_backend=OracleBackend(BENCHMARK_TASKS[0]))
    a = PlanStep(step_id="a", description="A")
    b = PlanStep(step_id="b", description="B", depends_on=["a"])
    c = PlanStep(step_id="c", description="C", depends_on=["a"])
    d = PlanStep(step_id="d", description="D", depends_on=["b", "c"])
    plan = Plan(task_description="t", steps=[a, b, c, d])

    layers = agent._topo_layers(plan)
    assert [sorted(s.step_id for s in layer) for layer in layers] == [["a"], ["b", "c"], ["d"]]


def test_topo_layers_breaks_cycles_without_hanging():
    agent = build_agent(use_mock_tools=True,
                        llm_backend=OracleBackend(BENCHMARK_TASKS[0]))
    a = PlanStep(step_id="a", description="A", depends_on=["b"])
    b = PlanStep(step_id="b", description="B", depends_on=["a"])
    plan = Plan(task_description="t", steps=[a, b])
    layers = agent._topo_layers(plan)
    # The cycle is emitted as one final layer rather than deadlocking.
    assert sum(len(layer) for layer in layers) == 2


# ── Controllable backend/tool for concurrency + dependency tests ─────

class _ConcurrencyProbeBackend:
    """Backend that sleeps in executor calls and records max concurrency."""

    def __init__(self, steps: list[dict[str, Any]], sleep: float = 0.05):
        self._steps = steps
        self._sleep = sleep
        self._active = 0
        self.max_active = 0
        self._lock_free = True  # single-threaded asyncio; plain ints are fine

    @property
    def model_id(self) -> str:
        return "concurrency-probe"

    async def generate(
        self, system_prompt: str, user_message: str, **kw: Any
    ) -> CompletionResponse:
        sp = system_prompt.lower()
        um = user_message.lower()
        if "task planner" in sp:
            content = json.dumps({"reasoning": "r", "steps": self._steps})
        elif "executor of an autonomous agent" in sp:
            self._active += 1
            self.max_active = max(self.max_active, self._active)
            try:
                await asyncio.sleep(self._sleep)
            finally:
                self._active -= 1
            tool = next(
                (s["tool"] for s in self._steps if s["description"].lower() in um),
                "noop",
            )
            content = json.dumps({"tool": tool, "arguments": {}})
        elif "reflection module" in sp:
            content = json.dumps({"verdict": "continue", "reasoning": "ok", "confidence": 0.9})
        else:
            content = "done"
        return CompletionResponse(
            content=content, input_tokens=1, output_tokens=1, model=self.model_id
        )


class _NoopArgs(BaseModel):
    pass


class _NoopTool(BaseTool):
    name = "noop"
    description = "Does nothing, succeeds."
    args_schema = _NoopArgs

    def execute(self, **kwargs: Any) -> str:
        return "ok"


class _BoomArgs(BaseModel):
    pass


class _BoomTool(BaseTool):
    name = "boom"
    description = "Always fails."
    args_schema = _BoomArgs

    def execute(self, **kwargs: Any) -> str:
        raise RuntimeError("boom")


def _registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(_NoopTool())
    reg.register(_BoomTool())
    return reg


def _parallel_config() -> AgentConfig:
    return AgentConfig(executor=ExecutorConfig(parallel_tool_calls=True), trace_dir=None)


def _sequential_config() -> AgentConfig:
    return AgentConfig(executor=ExecutorConfig(parallel_tool_calls=False), trace_dir=None)


# ── Concurrency actually happens in parallel mode ────────────────────

def test_independent_steps_run_concurrently():
    steps = [
        {"description": "step one", "tool": "noop", "args": {}, "depends_on": []},
        {"description": "step two", "tool": "noop", "args": {}, "depends_on": []},
        {"description": "step three", "tool": "noop", "args": {}, "depends_on": []},
    ]
    backend = _ConcurrencyProbeBackend(steps, sleep=0.05)
    agent = build_agent(config=_parallel_config(), llm_backend=backend, registry=_registry())
    asyncio.run(agent.run("do three things"))
    assert backend.max_active >= 2  # at least two executor calls overlapped


def test_sequential_mode_has_no_overlap():
    steps = [
        {"description": "step one", "tool": "noop", "args": {}, "depends_on": []},
        {"description": "step two", "tool": "noop", "args": {}, "depends_on": []},
    ]
    backend = _ConcurrencyProbeBackend(steps, sleep=0.02)
    agent = build_agent(config=_sequential_config(), llm_backend=backend, registry=_registry())
    asyncio.run(agent.run("do two things"))
    assert backend.max_active == 1


# ── Dependencies are respected under parallelism ─────────────────────

def test_failed_dependency_skips_dependent_step():
    steps = [
        {"description": "first fails", "tool": "boom", "args": {}, "depends_on": []},
        {"description": "second needs first", "tool": "noop", "args": {}, "depends_on": [0]},
    ]
    backend = _ConcurrencyProbeBackend(steps, sleep=0.0)
    agent = build_agent(config=_parallel_config(), llm_backend=backend, registry=_registry())
    trace = asyncio.run(agent.run("chain"))
    by_desc = {s.description: s for s in trace.all_steps()}
    assert by_desc["first fails"].status == StepStatus.FAILED
    assert by_desc["second needs first"].status == StepStatus.SKIPPED


# ── Parallel and sequential agree on a real benchmark task ───────────

@pytest.mark.parametrize("task_id", ["msr_001", "msr_003", "isyn_001"])
def test_parallel_matches_sequential_completion(task_id):
    task = next(t for t in BENCHMARK_TASKS if t.task_id == task_id)

    seq = build_agent(
        config=_sequential_config(), use_mock_tools=True, llm_backend=OracleBackend(task)
    )
    par = build_agent(
        config=_parallel_config(), use_mock_tools=True, llm_backend=OracleBackend(task)
    )
    seq_trace = asyncio.run(seq.run(task.description))
    par_trace = asyncio.run(par.run(task.description))

    assert len(par_trace.completed_steps()) == len(seq_trace.completed_steps())
    assert par_trace.total_steps_executed == seq_trace.total_steps_executed

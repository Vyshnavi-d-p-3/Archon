"""Tests for durable checkpointing and resume."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from agent.async_orchestrator import build_agent
from agent.checkpoint import CheckpointStore
from agent.llm_backends import CompletionResponse
from agent.state import (
    AgentTrace,
    Plan,
    PlanStep,
    StepStatus,
    ToolResult,
    WorkingMemory,
)
from config.settings import AgentConfig
from tools.registry import BaseTool, ToolRegistry

_STEPS = [
    {"description": "step one", "tool": "noop", "args": {}, "depends_on": []},
    {"description": "step two", "tool": "noop", "args": {}, "depends_on": []},
]


class _Args(BaseModel):
    pass


class _CountingNoop(BaseTool):
    name = "noop"
    description = "Counts how many times it runs."
    args_schema = _Args

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, **kwargs: Any) -> str:
        self.calls += 1
        return "ok"


class _Backend:
    model_id = "checkpoint-test"

    def __init__(self, steps: list[dict[str, Any]]):
        self._steps = steps

    async def generate(
        self, system_prompt: str, user_message: str, **kw: Any
    ) -> CompletionResponse:
        sp = system_prompt.lower()
        um = user_message.lower()
        if "task planner" in sp:
            content = json.dumps({"reasoning": "r", "steps": self._steps})
        elif "executor of an autonomous agent" in sp:
            tool = next(
                (s["tool"] for s in self._steps if s["description"].lower() in um), "noop"
            )
            content = json.dumps({"tool": tool, "arguments": {}})
        elif "reflection module" in sp:
            content = json.dumps({"verdict": "continue", "reasoning": "ok", "confidence": 0.9})
        else:
            content = "done"
        return CompletionResponse(
            content=content, input_tokens=1, output_tokens=1, model=self.model_id
        )


def _registry() -> tuple[ToolRegistry, _CountingNoop]:
    reg = ToolRegistry()
    tool = _CountingNoop()
    reg.register(tool)
    return reg, tool


# ── Store round-trip ─────────────────────────────────────────────────

def test_checkpoint_store_roundtrip(tmp_path):
    store = CheckpointStore(tmp_path / "cp.json")
    assert not store.exists()

    trace = AgentTrace(task_description="t")
    memory = WorkingMemory()
    memory.add_fact("city", "Tokyo")
    store.save(trace, memory)
    assert store.exists()

    loaded = store.load()
    assert loaded is not None
    t2, m2 = loaded
    assert t2.task_description == "t"
    assert m2.facts["city"] == "Tokyo"

    store.clear()
    assert not store.exists()


# ── Resume skips completed work ──────────────────────────────────────

def test_resume_continues_from_checkpoint_without_rerunning(tmp_path):
    reg, tool = _registry()
    cfg = AgentConfig(checkpoint_dir=str(tmp_path), trace_dir=None)

    # Build a half-finished run: step one already COMPLETED, step two PENDING.
    s1 = PlanStep(
        description="step one",
        expected_tool="noop",
        status=StepStatus.COMPLETED,
        tool_result=ToolResult(success=True, output="ok"),
    )
    s2 = PlanStep(description="step two", expected_tool="noop")
    plan = Plan(task_description="do two", steps=[s1, s2])
    trace = AgentTrace(task_description="do two", plans=[plan])
    memory = WorkingMemory()
    memory.record_step_output(s1.step_id, "ok")

    CheckpointStore(Path(tmp_path) / "checkpoint.json").save(trace, memory)

    agent = build_agent(config=cfg, llm_backend=_Backend(_STEPS), registry=reg)
    resumed = asyncio.run(agent.run("do two", resume=True))

    # Only step two executed; step one was not re-run.
    assert tool.calls == 1
    status = {s.description: s.status for s in resumed.all_steps()}
    assert status["step one"] == StepStatus.COMPLETED
    assert status["step two"] == StepStatus.COMPLETED
    # Finishing the run clears the checkpoint.
    assert not (Path(tmp_path) / "checkpoint.json").exists()


def test_fresh_run_writes_then_clears_checkpoint(tmp_path):
    reg, tool = _registry()
    cfg = AgentConfig(checkpoint_dir=str(tmp_path), trace_dir=None)
    agent = build_agent(config=cfg, llm_backend=_Backend(_STEPS), registry=reg)

    trace = asyncio.run(agent.run("do two"))

    assert len(trace.completed_steps()) == 2
    assert tool.calls == 2
    # Cleared on successful completion.
    assert not (Path(tmp_path) / "checkpoint.json").exists()


def test_resume_without_checkpoint_runs_fresh(tmp_path):
    reg, tool = _registry()
    cfg = AgentConfig(checkpoint_dir=str(tmp_path), trace_dir=None)
    agent = build_agent(config=cfg, llm_backend=_Backend(_STEPS), registry=reg)

    # resume=True but no checkpoint on disk -> behaves like a fresh run.
    trace = asyncio.run(agent.run("do two", resume=True))
    assert len(trace.completed_steps()) == 2

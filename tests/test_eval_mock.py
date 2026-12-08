"""
Tests for the keyless, deterministic ``eval --mock`` path.

These lock in the orchestrator collapse: the evaluation harness runs on the
async orchestrator with a deterministic oracle backend, needs no API key and no
``langchain`` install, and the legacy synchronous modules are gone.
"""

from __future__ import annotations

import asyncio
import importlib

import pytest

from agent.async_orchestrator import build_agent
from evaluation.benchmarks.tasks import BENCHMARK_TASKS
from evaluation.harness import EvaluationHarness
from evaluation.mock_backend import OracleBackend


def _task(task_id: str):
    return next(t for t in BENCHMARK_TASKS if t.task_id == task_id)


# ── Legacy sync orchestrator is gone ─────────────────────────────────

@pytest.mark.parametrize("mod", [
    "agent.orchestrator",
    "agent.executor",
    "agent.planner",
    "agent.reflector",
])
def test_legacy_sync_modules_removed(mod):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(mod)


def test_harness_does_not_import_langchain():
    import sys

    # Importing the harness must not pull langchain into the process.
    importlib.import_module("evaluation.harness")
    assert "langchain" not in sys.modules
    assert "langchain_core" not in sys.modules


# ── OracleBackend routing ────────────────────────────────────────────

def test_oracle_routes_by_system_prompt():
    task = _task("msr_003")  # two calculator steps
    oracle = OracleBackend(task)

    plan = asyncio.run(oracle.generate("You are a task planner for an Archon.", task.description))
    assert '"steps"' in plan.content and "calculator" in plan.content

    exec_resp = asyncio.run(
        oracle.generate(
            "You are the executor of an autonomous agent.",
            task.expected_steps[0].description,
        )
    )
    assert '"tool": "calculator"' in exec_resp.content or '"tool":"calculator"' in exec_resp.content

    synth = asyncio.run(
        oracle.generate(
            "You are a helpful assistant synthesizing research results.",
            "Results from each step ...",
        )
    )
    assert "11.3" in synth.content  # task's expected keyword embedded


def test_oracle_backend_is_keyless_and_runs_full_loop():
    task = _task("msr_001")
    agent = build_agent(use_mock_tools=True, llm_backend=OracleBackend(task))
    trace = asyncio.run(agent.run(task.description))
    # The oracle replays all expected steps and they complete against mock tools.
    assert trace.total_steps_executed == len(task.expected_steps)
    assert len(trace.completed_steps()) == len(task.expected_steps)
    assert trace.final_answer


# ── Harness end-to-end (mock) ────────────────────────────────────────

def test_harness_mock_eval_populates_metrics():
    harness = EvaluationHarness()
    tasks = [_task("msr_001"), _task("msr_003")]
    results = harness.run_evaluation(
        models=[{"provider": "huggingface", "model": "mock-model"}],
        tasks=tasks,
        num_trials=1,
        use_mock_tools=True,
        run_seed=42,
    )
    assert "mock-model" in results
    summary = results["mock-model"]
    # The deterministic oracle drives correct mechanics (tool selection + schema).
    # It does NOT prove answer quality: the canned answers are not grounded in the
    # mock tool outputs, so the strengthened grounding metric correctly keeps
    # overall_success low. That is the honest result for a plumbing harness.
    assert summary.mean_tool_accuracy == 1.0
    assert summary.mean_schema_adherence == 1.0
    # New metric fields are populated and in range.
    assert 0.0 <= summary.mean_grounding <= 1.0
    assert 0.0 <= summary.answer_correct_rate <= 1.0

    report = harness.generate_report()
    assert "AGENT EVALUATION REPORT" in report


def test_harness_mock_eval_is_deterministic():
    tasks = [_task("msr_001")]

    def run_once():
        h = EvaluationHarness()
        res = h.run_evaluation(
            models=[{"provider": "huggingface", "model": "m"}],
            tasks=tasks,
            num_trials=1,
            use_mock_tools=True,
            run_seed=7,
        )
        s = res["m"]
        return (s.mean_tool_accuracy, s.mean_schema_adherence, s.overall_success_rate)

    assert run_once() == run_once()

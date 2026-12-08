"""
Durable checkpointing for agent runs.

Long multi-step runs are worth making resumable: a crash, a budget stop, or a
deliberate halt should not throw away the steps already completed (and the LLM
cost already spent on them). After every step settles, the orchestrator writes a
checkpoint — the full :class:`~agent.state.AgentTrace` plus the
:class:`~agent.state.WorkingMemory` — to a JSON file. Resuming reloads both and
continues the active plan from the first step that has not reached a terminal
state; completed steps are never re-run.

Scope: resume continues the *latest* plan in the trace (the one in progress when
the run halted) and then synthesises. A replan that happens during resume starts
a new plan as usual. Writes are atomic (temp file + rename) so a crash mid-write
cannot corrupt the checkpoint.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import structlog

from agent.state import AgentTrace, WorkingMemory

logger = structlog.get_logger(__name__)


class CheckpointStore:
    """Persists and restores (trace, memory) for a single run, as JSON."""

    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)

    def exists(self) -> bool:
        return self.path.exists()

    def save(self, trace: AgentTrace, memory: WorkingMemory) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = (
            '{"trace": '
            + trace.model_dump_json()
            + ', "memory": '
            + memory.model_dump_json()
            + "}"
        )
        # Atomic write: never leave a half-written checkpoint behind.
        fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        logger.debug("checkpoint.saved", path=str(self.path))

    def load(self) -> tuple[AgentTrace, WorkingMemory] | None:
        if not self.exists():
            return None
        import json

        raw = json.loads(self.path.read_text(encoding="utf-8"))
        trace = AgentTrace.model_validate(raw["trace"])
        memory = WorkingMemory.model_validate(raw["memory"])
        logger.info("checkpoint.loaded", path=str(self.path), steps=len(trace.all_steps()))
        return trace, memory

    def clear(self) -> None:
        self.path.unlink(missing_ok=True)

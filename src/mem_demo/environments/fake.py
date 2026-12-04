"""Dependency-free deterministic adapter used for protocol smoke tests."""

from __future__ import annotations

from ..protocol import Action, EnvironmentAdapter, EvaluationResult, ObservationFrame, StepResult, TaskSpec, ToolSpec


class FakeEnvironment(EnvironmentAdapter):
    benchmark_id = "fake"
    benchmark_version = "1"

    def __init__(self, done_after: int = 2) -> None:
        self.done_after = done_after
        self.steps = 0
        self.actions: list[Action] = []
        self.task: TaskSpec | None = None

    def reset(self, task_id: str, seed: int = 0) -> tuple[TaskSpec, ObservationFrame]:
        self.steps = 0
        self.actions = []
        self.task = TaskSpec(self.benchmark_id, self.benchmark_version, task_id, "perform the fake task")
        return self.task, self._observation()

    def _observation(self) -> ObservationFrame:
        return ObservationFrame(
            messages=[{"role": "environment", "content": f"step={self.steps}"}],
            action_space=[ToolSpec("fake.observe", "record one safe action", {})],
        )

    def step(self, action: Action) -> StepResult:
        if action.kind != "tool_call" or action.name != "fake.observe":
            return StepResult(self._observation(), error="unsupported action", truncated=True, stop_reason="invalid_action")
        self.actions.append(action)
        self.steps += 1
        done = self.steps >= self.done_after
        return StepResult(self._observation(), terminated=done, stop_reason="goal_reached" if done else None)

    def evaluate(self, error: str = "") -> EvaluationResult:
        return EvaluationResult(self.steps >= self.done_after, {"steps": self.steps}, "fake-v1")

    def close(self) -> None:
        return None

    def list_tasks(self):
        return [{"task_id": "fake-smoke", "instruction": "perform the fake task"}]

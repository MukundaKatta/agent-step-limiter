"""Hard cap on agent loop iterations with per-phase budget tracking.

Prevent runaway agent loops by enforcing a total step limit and optional
per-phase sub-limits. Each call to :meth:`AgentStepLimiter.step` either
advances the counter or raises :class:`StepLimitError`.

Example::

    from agent_step_limiter import AgentStepLimiter, StepLimitError

    limiter = AgentStepLimiter(max_steps=10)

    while True:
        try:
            limiter.step()
        except StepLimitError:
            break
        result = call_llm()
        if result.done:
            break

    # Per-phase budgets
    limiter = AgentStepLimiter(max_steps=20)
    limiter.add_phase("search", max_steps=5)
    limiter.add_phase("reason", max_steps=10)

    limiter.step("search")   # counts against total AND "search" budget
    limiter.step("reason")   # counts against total AND "reason" budget
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class StepLimitError(Exception):
    """Raised when a step limit (total or phase) is exceeded."""


@dataclass
class _PhaseState:
    max_steps: int
    count: int = 0

    def increment(self, phase_name: str) -> None:
        if self.count >= self.max_steps:
            raise StepLimitError(
                f"Phase {phase_name!r} step limit of {self.max_steps} reached"
            )
        self.count += 1

    def remaining(self) -> int:
        return max(0, self.max_steps - self.count)

    def is_exhausted(self) -> bool:
        return self.count >= self.max_steps

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_steps": self.max_steps,
            "count": self.count,
            "remaining": self.remaining(),
            "exhausted": self.is_exhausted(),
        }


class AgentStepLimiter:
    """Enforce a total step cap with optional per-phase sub-limits.

    Args:
        max_steps: Total maximum number of steps allowed.

    Raises:
        StepLimitError: When :meth:`step` is called after the limit is hit.
    """

    def __init__(self, max_steps: int) -> None:
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        self._max_steps = max_steps
        self._count: int = 0
        self._phases: dict[str, _PhaseState] = {}
        self._phase_history: list[str | None] = []

    # ------------------------------------------------------------------
    # Phase registration
    # ------------------------------------------------------------------

    def add_phase(
        self, name: str, max_steps: int
    ) -> AgentStepLimiter:
        """Register a named phase with its own step budget.

        Args:
            name:      Phase identifier.
            max_steps: Maximum steps allowed in this phase.

        Returns:
            ``self`` for chaining.
        """
        if max_steps < 1:
            raise ValueError(
                f"Phase max_steps must be >= 1, got {max_steps}"
            )
        self._phases[name] = _PhaseState(max_steps=max_steps)
        return self

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    def step(self, phase: str | None = None) -> int:
        """Advance the step counter by one.

        Args:
            phase: Optional phase name to charge against its sub-budget.

        Returns:
            The current step count after incrementing.

        Raises:
            StepLimitError: If the total limit or the phase limit is hit.
            KeyError:        If *phase* is not a registered phase name.
        """
        # Check total first
        if self._count >= self._max_steps:
            raise StepLimitError(
                f"Total step limit of {self._max_steps} reached"
            )

        # Check phase limit before incrementing either counter
        if phase is not None:
            if phase not in self._phases:
                raise KeyError(
                    f"Phase {phase!r} is not registered; "
                    f"call add_phase({phase!r}, max_steps=...) first"
                )
            self._phases[phase].increment(phase)

        self._count += 1
        self._phase_history.append(phase)
        return self._count

    # ------------------------------------------------------------------
    # Guards (non-raising checks)
    # ------------------------------------------------------------------

    def can_step(self, phase: str | None = None) -> bool:
        """Return ``True`` if a step is still available.

        This is the non-raising counterpart to :meth:`step`: it returns
        ``True`` only when an immediately following ``step(phase)`` call would
        succeed. In particular, it returns ``False`` for an *unregistered*
        phase, because :meth:`step` raises :class:`KeyError` in that case.
        This keeps the common guard pattern safe::

            if limiter.can_step(phase):
                limiter.step(phase)   # guaranteed not to raise

        Does not advance any counter.
        """
        if self._count >= self._max_steps:
            return False
        if phase is not None:
            ps = self._phases.get(phase)
            if ps is None or ps.is_exhausted():
                return False
        return True

    def assert_can_step(self, phase: str | None = None) -> None:
        """Raise :class:`StepLimitError` if no step is available.

        Mirrors :meth:`can_step`: raises when a following ``step(phase)``
        would not succeed. Does not advance any counter.
        """
        if not self.can_step(phase):
            if phase is not None:
                raise StepLimitError(
                    f"No steps remaining for phase {phase!r} "
                    f"(phase exhausted, unregistered, or total limit reached)"
                )
            raise StepLimitError(
                f"Total step limit of {self._max_steps} reached"
            )

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    @property
    def count(self) -> int:
        """Total steps taken so far."""
        return self._count

    @property
    def max_steps(self) -> int:
        """Total step limit."""
        return self._max_steps

    def remaining(self) -> int:
        """Steps remaining in the total budget."""
        return max(0, self._max_steps - self._count)

    def is_exhausted(self) -> bool:
        """``True`` if the total step limit has been reached."""
        return self._count >= self._max_steps

    def phase_count(self, phase: str) -> int:
        """Return the step count for *phase* (0 if not registered)."""
        ps = self._phases.get(phase)
        return 0 if ps is None else ps.count

    def phase_remaining(self, phase: str) -> int:
        """Return remaining steps for *phase* (0 if not registered)."""
        ps = self._phases.get(phase)
        return 0 if ps is None else ps.remaining()

    def phase_is_exhausted(self, phase: str) -> bool:
        """Return ``True`` if *phase* has hit its limit."""
        ps = self._phases.get(phase)
        return True if ps is None else ps.is_exhausted()

    def phases(self) -> list[str]:
        """Return sorted list of registered phase names."""
        return sorted(self._phases)

    def history(self) -> list[str | None]:
        """Return the ordered sequence of phases charged by each step.

        The list has one entry per successful :meth:`step` call, in order.
        Each entry is the ``phase`` argument that was passed (``None`` for an
        un-phased step). Useful for auditing or debugging an agent loop, e.g.::

            limiter.step("search")
            limiter.step()
            limiter.history()        # ["search", None]

        Returns a copy; mutating it does not affect the limiter. Cleared by
        :meth:`reset` (but not by :meth:`reset_phase`).
        """
        return list(self._phase_history)

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Reset total counter and all phase counters to zero."""
        self._count = 0
        self._phase_history.clear()
        for ps in self._phases.values():
            ps.count = 0

    def reset_phase(self, phase: str) -> None:
        """Reset only the step counter for *phase*."""
        if phase in self._phases:
            self._phases[phase].count = 0

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def summary(self) -> dict[str, Any]:
        """Return a dict summarising total and per-phase state."""
        result: dict[str, Any] = {
            "max_steps": self._max_steps,
            "count": self._count,
            "remaining": self.remaining(),
            "exhausted": self.is_exhausted(),
        }
        if self._phases:
            result["phases"] = {
                name: ps.to_dict()
                for name, ps in sorted(self._phases.items())
            }
        return result

    # ------------------------------------------------------------------
    # Dunder
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"AgentStepLimiter(count={self._count}, "
            f"max={self._max_steps}, "
            f"remaining={self.remaining()})"
        )

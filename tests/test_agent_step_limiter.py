"""Tests for agent_step_limiter.

These tests use only the Python standard library ``unittest`` framework so
they can be run without any third-party dependencies::

    python3 -m unittest discover -s tests
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

# Make the ``src`` layout package importable when running in-place without an
# editable install, so ``python3 -m unittest discover -s tests`` works as-is.
_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from agent_step_limiter import AgentStepLimiter, StepLimitError  # noqa: E402


class TestConstructor(unittest.TestCase):
    def test_initial_count_zero(self) -> None:
        lim = AgentStepLimiter(max_steps=5)
        self.assertEqual(lim.count, 0)

    def test_max_steps_stored(self) -> None:
        lim = AgentStepLimiter(max_steps=10)
        self.assertEqual(lim.max_steps, 10)

    def test_invalid_max_steps(self) -> None:
        with self.assertRaises(ValueError):
            AgentStepLimiter(max_steps=0)

    def test_invalid_max_steps_negative(self) -> None:
        with self.assertRaises(ValueError):
            AgentStepLimiter(max_steps=-1)


class TestStep(unittest.TestCase):
    def test_step_returns_count(self) -> None:
        lim = AgentStepLimiter(max_steps=5)
        self.assertEqual(lim.step(), 1)
        self.assertEqual(lim.step(), 2)

    def test_step_increments_count(self) -> None:
        lim = AgentStepLimiter(max_steps=5)
        lim.step()
        lim.step()
        self.assertEqual(lim.count, 2)

    def test_step_raises_at_limit(self) -> None:
        lim = AgentStepLimiter(max_steps=2)
        lim.step()
        lim.step()
        with self.assertRaises(StepLimitError):
            lim.step()

    def test_step_raises_message_contains_limit(self) -> None:
        lim = AgentStepLimiter(max_steps=1)
        lim.step()
        with self.assertRaises(StepLimitError) as ctx:
            lim.step()
        self.assertIn("1", str(ctx.exception))

    def test_step_one_allowed(self) -> None:
        lim = AgentStepLimiter(max_steps=1)
        self.assertEqual(lim.step(), 1)

    def test_count_not_incremented_when_total_limit_hit(self) -> None:
        lim = AgentStepLimiter(max_steps=1)
        lim.step()
        with self.assertRaises(StepLimitError):
            lim.step()
        self.assertEqual(lim.count, 1)


class TestRemainingAndExhausted(unittest.TestCase):
    def test_remaining_initial(self) -> None:
        lim = AgentStepLimiter(max_steps=5)
        self.assertEqual(lim.remaining(), 5)

    def test_remaining_decreases(self) -> None:
        lim = AgentStepLimiter(max_steps=5)
        lim.step()
        lim.step()
        self.assertEqual(lim.remaining(), 3)

    def test_remaining_never_negative(self) -> None:
        lim = AgentStepLimiter(max_steps=1)
        lim.step()
        self.assertEqual(lim.remaining(), 0)

    def test_is_exhausted_false_initially(self) -> None:
        self.assertFalse(AgentStepLimiter(max_steps=3).is_exhausted())

    def test_is_exhausted_true_at_limit(self) -> None:
        lim = AgentStepLimiter(max_steps=2)
        lim.step()
        lim.step()
        self.assertTrue(lim.is_exhausted())


class TestGuards(unittest.TestCase):
    def test_can_step_true(self) -> None:
        lim = AgentStepLimiter(max_steps=5)
        self.assertTrue(lim.can_step())

    def test_can_step_false_when_exhausted(self) -> None:
        lim = AgentStepLimiter(max_steps=1)
        lim.step()
        self.assertFalse(lim.can_step())

    def test_can_step_does_not_advance(self) -> None:
        lim = AgentStepLimiter(max_steps=5)
        lim.can_step()
        self.assertEqual(lim.count, 0)

    def test_assert_can_step_ok(self) -> None:
        lim = AgentStepLimiter(max_steps=5)
        lim.assert_can_step()  # no raise

    def test_assert_can_step_raises(self) -> None:
        lim = AgentStepLimiter(max_steps=1)
        lim.step()
        with self.assertRaises(StepLimitError):
            lim.assert_can_step()

    def test_can_step_unregistered_phase_is_false(self) -> None:
        # Regression: can_step must agree with step(), which raises KeyError
        # for an unregistered phase. Previously can_step returned True here,
        # so the documented `if can_step(p): step(p)` pattern crashed.
        lim = AgentStepLimiter(max_steps=10)
        self.assertFalse(lim.can_step("nope"))

    def test_guard_pattern_safe_for_unregistered_phase(self) -> None:
        # The guard must never green-light a step() that then raises.
        lim = AgentStepLimiter(max_steps=10)
        if lim.can_step("nope"):  # should be False -> body skipped
            lim.step("nope")  # would raise KeyError if reached
        self.assertEqual(lim.count, 0)

    def test_assert_can_step_unregistered_phase_raises(self) -> None:
        lim = AgentStepLimiter(max_steps=10)
        with self.assertRaises(StepLimitError):
            lim.assert_can_step("nope")


class TestPhases(unittest.TestCase):
    def test_add_phase_returns_self(self) -> None:
        lim = AgentStepLimiter(max_steps=10)
        self.assertIs(lim.add_phase("search", max_steps=3), lim)

    def test_phase_invalid_max_steps(self) -> None:
        lim = AgentStepLimiter(max_steps=10)
        with self.assertRaises(ValueError):
            lim.add_phase("bad", max_steps=0)

    def test_step_with_phase(self) -> None:
        lim = AgentStepLimiter(max_steps=10)
        lim.add_phase("search", max_steps=3)
        lim.step("search")
        self.assertEqual(lim.phase_count("search"), 1)
        self.assertEqual(lim.count, 1)

    def test_step_phase_charges_total(self) -> None:
        lim = AgentStepLimiter(max_steps=5)
        lim.add_phase("p", max_steps=3)
        lim.step("p")
        lim.step("p")
        self.assertEqual(lim.count, 2)

    def test_step_phase_limit_raises(self) -> None:
        lim = AgentStepLimiter(max_steps=10)
        lim.add_phase("search", max_steps=2)
        lim.step("search")
        lim.step("search")
        with self.assertRaises(StepLimitError):
            lim.step("search")

    def test_phase_limit_does_not_charge_total(self) -> None:
        # When a phase limit blocks the step, the total counter must not move.
        lim = AgentStepLimiter(max_steps=10)
        lim.add_phase("search", max_steps=1)
        lim.step("search")
        with self.assertRaises(StepLimitError):
            lim.step("search")
        self.assertEqual(lim.count, 1)

    def test_step_total_limit_blocks_phase(self) -> None:
        lim = AgentStepLimiter(max_steps=1)
        lim.add_phase("p", max_steps=5)
        lim.step("p")
        with self.assertRaises(StepLimitError):
            lim.step("p")

    def test_total_block_does_not_charge_phase(self) -> None:
        # When the total limit blocks, the phase counter must not move.
        lim = AgentStepLimiter(max_steps=1)
        lim.add_phase("p", max_steps=5)
        lim.step("p")
        with self.assertRaises(StepLimitError):
            lim.step("p")
        self.assertEqual(lim.phase_count("p"), 1)

    def test_step_unregistered_phase_raises(self) -> None:
        lim = AgentStepLimiter(max_steps=10)
        with self.assertRaises(KeyError):
            lim.step("nope")

    def test_phase_remaining(self) -> None:
        lim = AgentStepLimiter(max_steps=10)
        lim.add_phase("p", max_steps=3)
        lim.step("p")
        self.assertEqual(lim.phase_remaining("p"), 2)

    def test_phase_is_exhausted_false(self) -> None:
        lim = AgentStepLimiter(max_steps=10)
        lim.add_phase("p", max_steps=3)
        self.assertFalse(lim.phase_is_exhausted("p"))

    def test_phase_is_exhausted_true(self) -> None:
        lim = AgentStepLimiter(max_steps=10)
        lim.add_phase("p", max_steps=1)
        lim.step("p")
        self.assertTrue(lim.phase_is_exhausted("p"))

    def test_phases_sorted(self) -> None:
        lim = AgentStepLimiter(max_steps=10)
        lim.add_phase("z", max_steps=1)
        lim.add_phase("a", max_steps=1)
        self.assertEqual(lim.phases(), ["a", "z"])

    def test_phase_count_unregistered(self) -> None:
        lim = AgentStepLimiter(max_steps=10)
        self.assertEqual(lim.phase_count("nope"), 0)

    def test_phase_remaining_unregistered(self) -> None:
        lim = AgentStepLimiter(max_steps=10)
        self.assertEqual(lim.phase_remaining("nope"), 0)

    def test_phase_is_exhausted_unregistered(self) -> None:
        lim = AgentStepLimiter(max_steps=10)
        self.assertTrue(lim.phase_is_exhausted("nope"))

    def test_can_step_phase_exhausted(self) -> None:
        lim = AgentStepLimiter(max_steps=10)
        lim.add_phase("p", max_steps=1)
        lim.step("p")
        self.assertFalse(lim.can_step("p"))

    def test_can_step_phase_ok(self) -> None:
        lim = AgentStepLimiter(max_steps=10)
        lim.add_phase("p", max_steps=3)
        self.assertTrue(lim.can_step("p"))

    def test_re_add_phase_overwrites(self) -> None:
        lim = AgentStepLimiter(max_steps=10)
        lim.add_phase("p", max_steps=3)
        lim.step("p")
        lim.add_phase("p", max_steps=5)  # overwrite resets the phase
        self.assertEqual(lim.phase_count("p"), 0)
        self.assertEqual(lim.phase_remaining("p"), 5)


class TestReset(unittest.TestCase):
    def test_reset_clears_total(self) -> None:
        lim = AgentStepLimiter(max_steps=3)
        lim.step()
        lim.step()
        lim.reset()
        self.assertEqual(lim.count, 0)

    def test_reset_clears_phases(self) -> None:
        lim = AgentStepLimiter(max_steps=10)
        lim.add_phase("p", max_steps=3)
        lim.step("p")
        lim.reset()
        self.assertEqual(lim.phase_count("p"), 0)

    def test_reset_phase_only(self) -> None:
        lim = AgentStepLimiter(max_steps=10)
        lim.add_phase("a", max_steps=3)
        lim.add_phase("b", max_steps=3)
        lim.step("a")
        lim.step("b")
        lim.reset_phase("a")
        self.assertEqual(lim.phase_count("a"), 0)
        self.assertEqual(lim.phase_count("b"), 1)

    def test_reset_phase_unknown_noop(self) -> None:
        lim = AgentStepLimiter(max_steps=10)
        lim.reset_phase("nope")  # must not raise
        self.assertEqual(lim.count, 0)

    def test_reset_allows_more_steps(self) -> None:
        lim = AgentStepLimiter(max_steps=1)
        lim.step()
        lim.reset()
        self.assertEqual(lim.step(), 1)


class TestHistory(unittest.TestCase):
    def test_history_empty_initially(self) -> None:
        lim = AgentStepLimiter(max_steps=5)
        self.assertEqual(lim.history(), [])

    def test_history_records_phase_and_none(self) -> None:
        lim = AgentStepLimiter(max_steps=5)
        lim.add_phase("search", max_steps=3)
        lim.step("search")
        lim.step()
        self.assertEqual(lim.history(), ["search", None])

    def test_history_returns_copy(self) -> None:
        lim = AgentStepLimiter(max_steps=5)
        lim.step()
        snapshot = lim.history()
        snapshot.append("tampered")
        self.assertEqual(lim.history(), [None])

    def test_history_not_recorded_on_failed_step(self) -> None:
        lim = AgentStepLimiter(max_steps=1)
        lim.step()
        with self.assertRaises(StepLimitError):
            lim.step()
        self.assertEqual(lim.history(), [None])

    def test_reset_clears_history(self) -> None:
        lim = AgentStepLimiter(max_steps=5)
        lim.step()
        lim.reset()
        self.assertEqual(lim.history(), [])

    def test_reset_phase_keeps_history(self) -> None:
        lim = AgentStepLimiter(max_steps=5)
        lim.add_phase("p", max_steps=3)
        lim.step("p")
        lim.reset_phase("p")
        self.assertEqual(lim.history(), ["p"])


class TestSummary(unittest.TestCase):
    def test_summary_keys(self) -> None:
        lim = AgentStepLimiter(max_steps=5)
        lim.step()
        s = lim.summary()
        self.assertEqual(s["max_steps"], 5)
        self.assertEqual(s["count"], 1)
        self.assertEqual(s["remaining"], 4)
        self.assertFalse(s["exhausted"])

    def test_summary_with_phases(self) -> None:
        lim = AgentStepLimiter(max_steps=10)
        lim.add_phase("search", max_steps=3)
        lim.step("search")
        s = lim.summary()
        self.assertIn("phases", s)
        self.assertEqual(s["phases"]["search"]["count"], 1)
        self.assertEqual(s["phases"]["search"]["remaining"], 2)
        self.assertFalse(s["phases"]["search"]["exhausted"])

    def test_summary_no_phases_key_when_empty(self) -> None:
        lim = AgentStepLimiter(max_steps=5)
        self.assertNotIn("phases", lim.summary())


class TestRepr(unittest.TestCase):
    def test_repr(self) -> None:
        lim = AgentStepLimiter(max_steps=5)
        lim.step()
        r = repr(lim)
        self.assertIn("count=1", r)
        self.assertIn("max=5", r)
        self.assertIn("remaining=4", r)


class TestLoopSimulation(unittest.TestCase):
    def test_loop_exhausts_naturally(self) -> None:
        lim = AgentStepLimiter(max_steps=5)
        taken = 0
        while lim.can_step():
            lim.step()
            taken += 1
        self.assertEqual(taken, 5)
        self.assertTrue(lim.is_exhausted())

    def test_multi_phase_loop(self) -> None:
        lim = AgentStepLimiter(max_steps=10)
        lim.add_phase("search", max_steps=3)
        lim.add_phase("reason", max_steps=5)

        for _ in range(3):
            lim.step("search")
        for _ in range(5):
            lim.step("reason")

        self.assertEqual(lim.count, 8)
        self.assertTrue(lim.phase_is_exhausted("search"))
        self.assertTrue(lim.phase_is_exhausted("reason"))
        self.assertEqual(
            lim.history(),
            ["search", "search", "search", "reason", "reason",
             "reason", "reason", "reason"],
        )


if __name__ == "__main__":
    unittest.main()

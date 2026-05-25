"""Tests for agent_step_limiter."""

from __future__ import annotations

import pytest

from agent_step_limiter import AgentStepLimiter, StepLimitError

# ---------------------------------------------------------------------------
# Constructor
# ---------------------------------------------------------------------------


def test_initial_count_zero():
    lim = AgentStepLimiter(max_steps=5)
    assert lim.count == 0


def test_max_steps_stored():
    lim = AgentStepLimiter(max_steps=10)
    assert lim.max_steps == 10


def test_invalid_max_steps():
    with pytest.raises(ValueError):
        AgentStepLimiter(max_steps=0)


def test_invalid_max_steps_negative():
    with pytest.raises(ValueError):
        AgentStepLimiter(max_steps=-1)


# ---------------------------------------------------------------------------
# step() basic
# ---------------------------------------------------------------------------


def test_step_returns_count():
    lim = AgentStepLimiter(max_steps=5)
    assert lim.step() == 1
    assert lim.step() == 2


def test_step_increments_count():
    lim = AgentStepLimiter(max_steps=5)
    lim.step()
    lim.step()
    assert lim.count == 2


def test_step_raises_at_limit():
    lim = AgentStepLimiter(max_steps=2)
    lim.step()
    lim.step()
    with pytest.raises(StepLimitError):
        lim.step()


def test_step_raises_message_contains_limit():
    lim = AgentStepLimiter(max_steps=1)
    lim.step()
    with pytest.raises(StepLimitError) as exc_info:
        lim.step()
    assert "1" in str(exc_info.value)


def test_step_one_allowed():
    lim = AgentStepLimiter(max_steps=1)
    assert lim.step() == 1


# ---------------------------------------------------------------------------
# remaining / is_exhausted
# ---------------------------------------------------------------------------


def test_remaining_initial():
    lim = AgentStepLimiter(max_steps=5)
    assert lim.remaining() == 5


def test_remaining_decreases():
    lim = AgentStepLimiter(max_steps=5)
    lim.step()
    lim.step()
    assert lim.remaining() == 3


def test_remaining_never_negative():
    lim = AgentStepLimiter(max_steps=1)
    lim.step()
    assert lim.remaining() == 0


def test_is_exhausted_false_initially():
    assert AgentStepLimiter(max_steps=3).is_exhausted() is False


def test_is_exhausted_true_at_limit():
    lim = AgentStepLimiter(max_steps=2)
    lim.step()
    lim.step()
    assert lim.is_exhausted() is True


# ---------------------------------------------------------------------------
# can_step / assert_can_step
# ---------------------------------------------------------------------------


def test_can_step_true():
    lim = AgentStepLimiter(max_steps=5)
    assert lim.can_step() is True


def test_can_step_false_when_exhausted():
    lim = AgentStepLimiter(max_steps=1)
    lim.step()
    assert lim.can_step() is False


def test_assert_can_step_ok():
    lim = AgentStepLimiter(max_steps=5)
    lim.assert_can_step()  # no raise


def test_assert_can_step_raises():
    lim = AgentStepLimiter(max_steps=1)
    lim.step()
    with pytest.raises(StepLimitError):
        lim.assert_can_step()


# ---------------------------------------------------------------------------
# phases
# ---------------------------------------------------------------------------


def test_add_phase_returns_self():
    lim = AgentStepLimiter(max_steps=10)
    result = lim.add_phase("search", max_steps=3)
    assert result is lim


def test_phase_invalid_max_steps():
    lim = AgentStepLimiter(max_steps=10)
    with pytest.raises(ValueError):
        lim.add_phase("bad", max_steps=0)


def test_step_with_phase():
    lim = AgentStepLimiter(max_steps=10)
    lim.add_phase("search", max_steps=3)
    lim.step("search")
    assert lim.phase_count("search") == 1
    assert lim.count == 1


def test_step_phase_charges_total():
    lim = AgentStepLimiter(max_steps=5)
    lim.add_phase("p", max_steps=3)
    lim.step("p")
    lim.step("p")
    assert lim.count == 2


def test_step_phase_limit_raises():
    lim = AgentStepLimiter(max_steps=10)
    lim.add_phase("search", max_steps=2)
    lim.step("search")
    lim.step("search")
    with pytest.raises(StepLimitError):
        lim.step("search")


def test_step_total_limit_blocks_phase():
    lim = AgentStepLimiter(max_steps=1)
    lim.add_phase("p", max_steps=5)
    lim.step("p")
    with pytest.raises(StepLimitError):
        lim.step("p")


def test_step_unregistered_phase_raises():
    lim = AgentStepLimiter(max_steps=10)
    with pytest.raises(KeyError):
        lim.step("nope")


def test_phase_remaining():
    lim = AgentStepLimiter(max_steps=10)
    lim.add_phase("p", max_steps=3)
    lim.step("p")
    assert lim.phase_remaining("p") == 2


def test_phase_is_exhausted_false():
    lim = AgentStepLimiter(max_steps=10)
    lim.add_phase("p", max_steps=3)
    assert lim.phase_is_exhausted("p") is False


def test_phase_is_exhausted_true():
    lim = AgentStepLimiter(max_steps=10)
    lim.add_phase("p", max_steps=1)
    lim.step("p")
    assert lim.phase_is_exhausted("p") is True


def test_phases_sorted():
    lim = AgentStepLimiter(max_steps=10)
    lim.add_phase("z", max_steps=1)
    lim.add_phase("a", max_steps=1)
    assert lim.phases() == ["a", "z"]


def test_phase_count_unregistered():
    lim = AgentStepLimiter(max_steps=10)
    assert lim.phase_count("nope") == 0


def test_phase_remaining_unregistered():
    lim = AgentStepLimiter(max_steps=10)
    assert lim.phase_remaining("nope") == 0


def test_can_step_phase_exhausted():
    lim = AgentStepLimiter(max_steps=10)
    lim.add_phase("p", max_steps=1)
    lim.step("p")
    assert lim.can_step("p") is False


def test_can_step_phase_ok():
    lim = AgentStepLimiter(max_steps=10)
    lim.add_phase("p", max_steps=3)
    assert lim.can_step("p") is True


# ---------------------------------------------------------------------------
# reset
# ---------------------------------------------------------------------------


def test_reset_clears_total():
    lim = AgentStepLimiter(max_steps=3)
    lim.step()
    lim.step()
    lim.reset()
    assert lim.count == 0


def test_reset_clears_phases():
    lim = AgentStepLimiter(max_steps=10)
    lim.add_phase("p", max_steps=3)
    lim.step("p")
    lim.reset()
    assert lim.phase_count("p") == 0


def test_reset_phase_only():
    lim = AgentStepLimiter(max_steps=10)
    lim.add_phase("a", max_steps=3)
    lim.add_phase("b", max_steps=3)
    lim.step("a")
    lim.step("b")
    lim.reset_phase("a")
    assert lim.phase_count("a") == 0
    assert lim.phase_count("b") == 1


def test_reset_allows_more_steps():
    lim = AgentStepLimiter(max_steps=1)
    lim.step()
    lim.reset()
    assert lim.step() == 1


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------


def test_summary_keys():
    lim = AgentStepLimiter(max_steps=5)
    lim.step()
    s = lim.summary()
    assert s["max_steps"] == 5
    assert s["count"] == 1
    assert s["remaining"] == 4
    assert s["exhausted"] is False


def test_summary_with_phases():
    lim = AgentStepLimiter(max_steps=10)
    lim.add_phase("search", max_steps=3)
    lim.step("search")
    s = lim.summary()
    assert "phases" in s
    assert s["phases"]["search"]["count"] == 1


def test_summary_no_phases_key_when_empty():
    lim = AgentStepLimiter(max_steps=5)
    assert "phases" not in lim.summary()


# ---------------------------------------------------------------------------
# repr
# ---------------------------------------------------------------------------


def test_repr():
    lim = AgentStepLimiter(max_steps=5)
    lim.step()
    r = repr(lim)
    assert "count=1" in r
    assert "max=5" in r
    assert "remaining=4" in r


# ---------------------------------------------------------------------------
# Loop simulation
# ---------------------------------------------------------------------------


def test_loop_exhausts_naturally():
    lim = AgentStepLimiter(max_steps=5)
    taken = 0
    while lim.can_step():
        lim.step()
        taken += 1
    assert taken == 5
    assert lim.is_exhausted() is True


def test_multi_phase_loop():
    lim = AgentStepLimiter(max_steps=10)
    lim.add_phase("search", max_steps=3)
    lim.add_phase("reason", max_steps=5)

    for _ in range(3):
        lim.step("search")
    for _ in range(5):
        lim.step("reason")

    assert lim.count == 8
    assert lim.phase_is_exhausted("search") is True
    assert lim.phase_is_exhausted("reason") is True

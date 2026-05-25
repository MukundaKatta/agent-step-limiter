# agent-step-limiter

Hard cap on agent loop iterations with optional per-phase budget tracking.

```python
from agent_step_limiter import AgentStepLimiter, StepLimitError

# Basic total cap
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

# Each step charges the total AND the named phase
limiter.step("search")   # search: 1/5, total: 1/20
limiter.step("reason")   # reason: 1/10, total: 2/20

# Non-raising guard
if limiter.can_step("search"):
    limiter.step("search")

print(limiter.summary())
```

## Install

```bash
pip install agent-step-limiter
```

## Features

- Single total step cap with `StepLimitError` on breach
- Optional named phases with independent sub-limits
- Non-raising `can_step()` and `assert_can_step()` guards
- Per-phase `phase_count()`, `phase_remaining()`, `phase_is_exhausted()`
- `reset()` and `reset_phase(name)` to reuse the limiter
- `summary()` for structured state introspection
- Zero dependencies

## API

```python
lim = AgentStepLimiter(max_steps=N)

lim.add_phase(name, max_steps=M)     -> self

lim.step(phase=None)                 -> int   # raises StepLimitError
lim.can_step(phase=None)             -> bool
lim.assert_can_step(phase=None)      -> None  # raises StepLimitError

lim.count                            -> int
lim.max_steps                        -> int
lim.remaining()                      -> int
lim.is_exhausted()                   -> bool

lim.phase_count(phase)               -> int
lim.phase_remaining(phase)           -> int
lim.phase_is_exhausted(phase)        -> bool
lim.phases()                         -> list[str]

lim.reset()                          -> None
lim.reset_phase(phase)               -> None
lim.summary()                        -> dict
```

## License

MIT

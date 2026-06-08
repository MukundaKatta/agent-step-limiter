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
- Non-raising `can_step()` and `assert_can_step()` guards that agree with `step()`
- Per-phase `phase_count()`, `phase_remaining()`, `phase_is_exhausted()`
- `history()` to audit the exact sequence of phases charged
- `reset()` and `reset_phase(name)` to reuse the limiter
- `summary()` for structured state introspection
- Fully type-hinted and ships a PEP 561 `py.typed` marker
- Zero runtime dependencies

### Guard semantics

`can_step(phase)` is the non-raising counterpart to `step(phase)`: it returns
`True` only when the matching `step(phase)` call would actually succeed. So the
common pattern is always safe, even for a phase name that was never registered:

```python
if limiter.can_step(phase):
    limiter.step(phase)   # guaranteed not to raise StepLimitError or KeyError
```

An unregistered phase therefore makes `can_step` return `False` (because
`step` raises `KeyError` for unknown phases), keeping it consistent with
`phase_is_exhausted`, which also treats unknown phases as exhausted.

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
lim.history()                        -> list[str | None]  # phase per step, in order

lim.reset()                          -> None   # also clears history
lim.reset_phase(phase)               -> None
lim.summary()                        -> dict
```

### Inspecting what happened

```python
lim = AgentStepLimiter(max_steps=10)
lim.add_phase("search", max_steps=3)

lim.step("search")
lim.step("search")
lim.step()            # un-phased step

lim.history()         # ["search", "search", None]
lim.summary()
# {
#     "max_steps": 10, "count": 3, "remaining": 7, "exhausted": False,
#     "phases": {"search": {"max_steps": 3, "count": 2,
#                            "remaining": 1, "exhausted": False}},
# }
```

## Development

Run the test suite with the standard library only (no third-party deps):

```bash
python3 -m unittest discover -s tests
```

## License

MIT

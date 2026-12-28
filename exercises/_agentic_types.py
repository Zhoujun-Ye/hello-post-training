"""Interfaces for variable-length agent trajectories."""

from collections.abc import Callable
from typing import Protocol


Span = tuple[int, ...]
Policy = Callable[[Span], Span]


class Environment(Protocol):
    def reset(self) -> Span: ...

    def step(self, action: Span) -> tuple[Span, float, bool, bool]: ...

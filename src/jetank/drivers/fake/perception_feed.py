"""
Perception feed whose snapshot the test sets directly.

Layer: drivers (fake)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from jetank.domain.perception import PerceptionSnapshot


def _nothing_seen() -> PerceptionSnapshot:
    return PerceptionSnapshot(taken_s=0.0, max_age_s=0.5)


@dataclass
class FakePerceptionFeed:
    """:class:`~jetank.interfaces.PerceptionFeed` returning ``current``.

    Attributes:
        current: What :meth:`snapshot` returns; by default nothing analysed yet (stale).
        reads: How often :meth:`snapshot` was called.
    """

    current: PerceptionSnapshot = field(default_factory=_nothing_seen)
    reads: int = 0

    def snapshot(self) -> PerceptionSnapshot:
        self.reads += 1
        return self.current

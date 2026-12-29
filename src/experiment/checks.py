"""Единственный тип проверки эксперимента.
Семантика passed: вычисляется только для жёстких kinds при числовых
value/reference/tol, иначе None (info)."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Kind(str, Enum):
    IDENTITY = "identity"
    REFERENCE = "reference"
    CONVERGENCE = "convergence"
    HYPOTHESIS = "hypothesis"
    OBSERVATION = "observation"
    INFO = "info"


HARD_KINDS = frozenset({Kind.IDENTITY, Kind.REFERENCE, Kind.CONVERGENCE})


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


@dataclass
class Check:
    lid: str
    name: str
    kind: Kind
    value: object
    reference: object = None
    tol: object = None
    provenance: str = ""
    note: str = ""
    passed: object = field(default=None, init=False)

    def __post_init__(self):
        if isinstance(self.kind, str):
            self.kind = Kind(self.kind)
        if (self.kind in HARD_KINDS and _is_num(self.tol)
                and _is_num(self.value) and _is_num(self.reference)):
            self.passed = bool(abs(self.value - self.reference) <= self.tol)

    def to_dict(self) -> dict:
        return dict(lid=self.lid, name=self.name, kind=self.kind.value,
                    value=self.value, reference=self.reference, tol=self.tol,
                    provenance=self.provenance, note=self.note,
                    passed=self.passed)


def mk(lid, name, kind, value, reference=None, tol=None,
       provenance="", note="") -> Check:
    return Check(lid, name, kind, value, reference, tol, provenance, note)


def summarize(checks):
    """(n_pass, n_fail, n_info, failed_ids) — единственная сводка."""
    p = sum(1 for c in checks if c.passed is True)
    f = sum(1 for c in checks if c.passed is False)
    failed = [c.lid for c in checks if c.passed is False]
    return p, f, len(checks) - p - f, failed
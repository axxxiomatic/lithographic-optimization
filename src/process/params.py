"""
params.py — реестр параметров техпроцесса и классификация по критерию (18).

ИСПРАВЛЕНО: в explain печаталась единица ПАРАМЕТРА (например "C" для
температуры валков), тогда как b_i — эффект на ОТКЛИК (мкм для St-Sf,
безразмерный для tgA). Введён OBJ_UNIT.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

__all__ = ["Kind", "Status", "Param", "TOL", "OBJ_UNIT", "SCENARIOS",
           "LINE_OF", "REGISTRY", "split", "explain"]


class Kind(str, Enum):
    U = "u"; D = "d"; P = "p"; W = "w"; C = "c"


class Status(str, Enum):
    A = "A"; B = "B"; C = "C"; D = "D"; E = "E"


# Допуски по критериям, физ. единицы ОТКЛИКА.
TOL = {
    "St-Sf": 10.0,   # мкм
    "Sb-Sf": 10.0,   # мкм
    "tgA":    5.0,   # безразмерный (из требования угла >= 85 град)
    "CD":     6.5,   # нм, 3sigma для 65 нм
    "DOF":   50.0,   # нм
    "EPE":    1.5,   # нм
}

# Единицы ОТКЛИКА (не параметра!) — для корректной печати b_i.
OBJ_UNIT = {"St-Sf": "мкм", "Sb-Sf": "мкм", "tgA": "-",
            "CD": "нм", "DOF": "нм", "EPE": "нм"}

SCENARIOS = {"PCB": ("St-Sf", "Sb-Sf", "tgA"),
             "IC65": ("CD", "DOF", "EPE")}
LINE_OF = {"PCB": "PCB", "IC65": "IC"}


@dataclass
class Param:
    pid: str
    name: str
    node: str
    kind: Kind
    line: str = "both"
    lo: Optional[float] = None
    hi: Optional[float] = None
    unit: str = ""                     # единица ПАРАМЕТРА
    fixed_by: Optional[str] = None
    sensitivity: dict = field(default_factory=dict)   # b_i в единицах ОТКЛИКА
    vif: float = 1.0
    change_cost: float = 0.0
    evidence: str = ""

    def significance(self, objectives) -> dict:
        """S_ik = |b_ik| / y_tol — формула (18)."""
        return {k: abs(self.sensitivity[k]) / TOL[k]
                for k in objectives if k in self.sensitivity}

    def classify(self, objectives, tau=0.1, vif_max=10.0, budget=1.0) -> Status:
        if self.kind is Kind.P:
            return Status.D
        if self.kind is Kind.W:
            return Status.E
        if self.kind is Kind.C or self.fixed_by:
            return Status.C
        sig = self.significance(objectives)
        if not sig or max(sig.values()) < tau:
            return Status.B
        if self.vif >= vif_max or self.change_cost > budget:
            return Status.B
        return Status.A


REGISTRY = [
    Param("4.3", "скорость ламинирования", "A4", Kind.U, line="PCB",
          lo=0.5, hi=1.5, unit="м/мин",
          sensitivity={"St-Sf": 7.1, "Sb-Sf": 3.8, "tgA": 1.3},
          evidence="ПФЭ: b3 доминирует для всех трёх откликов"),
    Param("4.4", "T валков ламинатора", "A4", Kind.U, line="PCB",
          lo=100, hi=120, unit="C",
          sensitivity={"St-Sf": 0.4, "Sb-Sf": 1.1, "tgA": 0.7},
          evidence="незначим по y1, значим по y2 и y3 -> A по объединению"),
    Param("7.2", "время проявления", "A7", Kind.U, line="PCB",
          lo=55, hi=65, unit="с",
          sensitivity={"St-Sf": 0.5, "Sb-Sf": 0.5, "tgA": 0.4},
          evidence="max S=0.08 < tau=0.1 -> B; граница хрупкая"),
    Param("6.1", "доза экспонирования", "A6", Kind.U, line="both",
          unit="мДж/см2",
          sensitivity={"St-Sf": 2.3, "Sb-Sf": 3.2, "tgA": 0.5, "CD": 8.0}),
    Param("4.2", "толщина резиста", "A4", Kind.U, line="IC",
          lo=1.00, hi=1.10, unit="мкм",
          sensitivity={"CD": 10.0, "DOF": 20.0}),
    Param("6.7", "sigma_in", "A6", Kind.U, line="IC", lo=0.16, hi=0.64,
          sensitivity={"DOF": 60.0}),
    Param("6.8", "sigma_out", "A6", Kind.U, line="IC", lo=0.40, hi=0.85,
          sensitivity={"DOF": 55.0}),
    Param("6.3", "фокус (номинал)", "A6", Kind.U, line="IC",
          lo=-150, hi=150, unit="нм", sensitivity={"DOF": 80.0, "CD": 5.0}),
    Param("7.1", "PEB T", "A7", Kind.U, line="IC", lo=100, hi=120, unit="C",
          sensitivity={"CD": 7.0}),
    Param("6.10", "длина волны", "A6", Kind.C, line="both", unit="нм",
          fixed_by="оборудование"),
    Param("7.4", "тип проявителя", "A7", Kind.D, line="both",
          fixed_by="маршрут"),
    Param("D.A", "Дилл A", "A6", Kind.P, line="both", unit="1/мкм"),
    Param("E.dose", "дрейф дозы", "A6", Kind.W, line="both", unit="%"),
]


def split(scenario="PCB", tau=0.1, report=False, verbose=True):
    if scenario not in SCENARIOS:
        raise KeyError(f"неизвестный сценарий {scenario}")
    objs, line = SCENARIOS[scenario], LINE_OF[scenario]
    out = {s: [] for s in Status}
    skipped = []
    for p in REGISTRY:
        if p.line not in (line, "both"):
            skipped.append((p.pid, p.line))
            continue
        st = p.classify(objs, tau)
        out[st].append(p.pid)
        if report:
            sig = {k: round(v, 3) for k, v in p.significance(objs).items()}
            print(f"    {p.pid:6s} {st.value}  S={sig}")
    n_cls = sum(len(v) for v in out.values())
    assert n_cls + len(skipped) == len(REGISTRY), (
        f"потеря параметров: {n_cls}+{len(skipped)} != {len(REGISTRY)}")
    if verbose and skipped:
        print(f"    пропущено (line != {line}): {skipped}")
    return {s: v for s, v in out.items() if v}


def explain(pid, scenario="PCB"):
    """Покомпонентная значимость. b_i печатается в единицах ОТКЛИКА."""
    p = next(x for x in REGISTRY if x.pid == pid)
    objs = SCENARIOS[scenario]
    sig = p.significance(objs)
    st = p.classify(objs)
    print(f"  {pid} ({p.name}), сценарий {scenario}: класс {st.value}")
    print(f"    единица параметра: {p.unit or '-'}")
    for k, v in sig.items():
        b = p.sensitivity[k]
        print(f"    {k:6s}: b={b:+.3f} {OBJ_UNIT[k]}, "
              f"tol={TOL[k]} {OBJ_UNIT[k]}, S={v:.3f} "
              f"{'>=' if v >= 0.1 else '<'} tau=0.1")
    if sig and max(sig.values()) < 0.1:
        print("    -> ни по одному критерию не значим -> B")
    return st


if __name__ == "__main__":
    for sc in SCENARIOS:
        print(f"--- {sc} ---")
        print(" ", split(sc, report=True))
    explain("4.4", "PCB")
    explain("7.2", "PCB")
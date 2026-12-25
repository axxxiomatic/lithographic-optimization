"""validation_l2.py — блок L2 по верифицированному первоисточнику.

Заменяет проверки L2.2 / L2.3 / L2.4 прежней редакции. Остальные источники
(Константинов, Аваков, Иванов, Рыжикова) сохраняются без изменений.

Что исправлено против прежней редакции
--------------------------------------
L2.2  эталон sigma был 14 — это sigma_pm вертикальных проводников (стр. 29),
      а не аппроксимация смеси. Аппроксимация N(160, 225) => sigma = 15 (стр. 28).
L2.3  «репер 540» достигался ветвью A = двойной счёт растеризации. Заменён
      на прогон всей таблицы (6 ячеек) с фиксацией расхождения.
L2.4  эталон подтверждён первоисточником: W ~ N(w_d, 324), 190 / 130 (стр. 31).
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import source_model as S

REPLACED_PREFIXES = ("L2.2", "L2.3", "L2.4")


def _chk(lid, name, kind, value, ref, tol, note=""):
    passed = None if kind in ("info", "observation") else (abs(value - ref) <= tol)
    return SimpleNamespace(lid=lid, name=name, kind=kind, value=value,
                           reference=ref, tol=tol, passed=passed, note=note)


def _info(lid, name, value, note):
    return _chk(lid, name, "info", value, None, None, note)


def run_l2_korobkov():
    out = []
    mu, sd, vb = S.bimodal_moments()
    ref_sd = math.sqrt(S.UNIMODAL_APPROX["var"])
    ref_mu = S.UNIMODAL_APPROX["mu"]

    out.append(_chk(
        "L2.2a", "Смесь: sigma против аппроксимации N(160,225)", "reference",
        abs(sd - ref_sd), 0.0, 0.5,
        f"смесь sigma={sd:.2f}; источник {ref_sd:.2f}; межмодовая дисперсия {vb:.1f}"))
    out.append(_chk(
        "L2.2b", "Смесь: среднее против 160 мкм", "reference",
        abs(mu - ref_mu), 0.0, 2.0, f"смесь mu={mu:.2f}"))

    ms = S.mode_spacing()
    out.append(_info(
        "L2.2c", "Разнос мод ≡ размер пиксела принтера",
        f"{ms['spacing']:.1f} мкм",
        f"PIX={ms['pix']:.2f}; Δ={ms['abs_dev']:.2f} ({ms['rel_dev']*100:.1f} %). "
        "Растеризация названа источником пиков с шагом в пиксел (стр. 27–28): "
        "бимодальность — два соседних растровых уровня, веса 2:1 — доли проводников."))

    for cls, ref in S.TABLE_COMP.items():
        v = S.min_width(cls=cls, compensated=True)
        out.append(_chk(
            f"L2.4.{cls}", f"После компенсации, класс {cls}", "reference",
            v, ref, 8.0, "W~N(w_d,324), стр. 31; delta=0, sigma=18"))

    rows, rms = S.table_report()
    detail = "; ".join(f"{r['orientation'][:4]}/{r['cls']}: "
                       f"{r['model']:.1f} vs {r['table']:.0f}" for r in rows)
    out.append(_info(
        "L2.3", "Таблица источника (6 ячеек) буквальной моделью",
        f"RMS={rms:.1f} мкм",
        "Модель источника не воспроизводит собственную некомпенсированную "
        f"таблицу. {detail}. Расхождение локализовано в источнике, "
        "не в реализации; вероятная причина — значения сняты с экспериментальных "
        "маркеров рис. 12, а не с модельных кривых."))

    scan = S.identify()
    best = scan[0]
    out.append(_info(
        "L2.9", "Идентифицируемость (o_exp, sigma) по 6 ячейкам",
        f"min RMS={best['rms']:.1f}",
        "Ни один набор не закрывает все ячейки. Скан: "
        + "; ".join(f"o={r['o_exp']:.0f}/σ={r['sigma']:.0f}→{r['rms']:.1f}" for r in scan)
        + ". o_exp=75 чинит вертикаль (539.5 против 540), но ломает "
          "диагональ/горизонталь (RMS 89.6)."))

    out.append(_info(
        "L2.10", "Доля не-отвержений нормальности ≈30 % при α=0.01",
        "не проверено",
        "Источник (стр. 27): подвыборки по 1000, критерии KS и Д'Агостино, "
        "но не указано, какой дал 30 %. KS чувствителен к ступенькам CDF, "
        "Д'Агостино — только к моментам; KS с оценёнными параметрами требует "
        "поправки Лиллиефорса. ВОСПРОИЗВЕДЕНИЕ НЕ ЗАЯВЛЯЕТСЯ."))

    out.append(_info(
        "L2.11", "Границы квантования различаются по смыслу",
        f"PIX/2={S.PIX_UM/2:.2f} мкм",
        "PIX/2 — граница для СРЕДНЕГО смещения округления; ±2 пиксела (±40 мкм) "
        "у автора (стр. 28) — эмпирическая граница ИНДИВИДУАЛЬНЫХ отклонений. "
        "Смешивать нельзя."))
    return out


_PRODUCED = ("L2.2", "L2.2a", "L2.2b", "L2.2c", "L2.3",
             "L2.4.1", "L2.4.3", "L2.9", "L2.10", "L2.11")


def merge(legacy_checks):
    """Идемпотентно: повторный вызов не создаёт дублей."""
    keep = [c for c in legacy_checks
            if str(getattr(c, "lid", "")) not in _PRODUCED]
    return keep + run_l2_korobkov()
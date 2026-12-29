"""Эксперимент L2: воспроизведение опубликованных агрегатов (чужие данные).

Состав: Константинов (план 2^(4-1), коэффициенты табл. 4), Коробков–Барабанов
(смесь, компенсированные ширины, таблица из шести ячеек, объём выборки),
Аваков (треугольник), Иванов и Рыжикова (наблюдения без данных для проверки).

Жёсткие проверки (identity/reference/convergence) дают PASS/FAIL;
наблюдения и информационные строки остаются без вердикта: их отрицательный
или невыясненный исход — легитимный результат, а не падение уровня.
"""
from __future__ import annotations

import math

from src.core.analytic import triangle_eroded
from src.experiment.checks import Check
from src.methods.doe import CENTER, KONSTANTINOV_X, Y1, Y2, Y3
from src.methods.stats_tests import curvature_f_test, published_inside_ci
from src.process import source_model as S
from src.process.stand import n_rows

__all__ = ["run_L2"]


def _mk(lid, name, kind, value, reference=None, tol=None,
        provenance="", note=""):
    return Check(lid, name, kind, value, reference, tol, None,
                 provenance, note)


# Округление опубликованных коэффициентов до 0.1: значение внутри
# расширенного интервала [ci_lo - rounding, ci_hi + rounding] расхождением
# не считается.
PUBLISHED_ROUNDING = 0.05


def run_L2() -> list:
    out = []

    # --- Константинов: опубликованные коэффициенты против пересчёта -------
    pub = {"y1": (Y1, {"b1": -2.3, "b2": -0.5, "b3": 7.1, "b4": 0.4}),
           "y2": (Y2, {"b1": -3.2, "b2": -0.5, "b3": 3.8, "b4": -1.1}),
           "y3": (Y3, {"b1": -0.5, "b2": 0.4, "b3": -1.3, "b4": -0.7})}
    n_out = n_tot = 0
    for k, (y, p) in pub.items():
        r = curvature_f_test(KONSTANTINOV_X, y, [CENTER[k]])
        for v in published_inside_ci(r, p, rounding=PUBLISHED_ROUNDING).values():
            n_tot += 1
            n_out += int(v["discrepancy_significant"])
    out.append(_mk(
        "L2.1", "Константинов: все b_i внутри 95 % ДИ нашего пересчёта",
        "reference", n_out, 0, 0,
        "Константинов табл.3 (данные) vs табл.4 (коэффициенты)",
        f"проверено {n_tot} коэффициентов с учётом округления "
        f"+-{PUBLISHED_ROUNDING}: значимых расхождений {n_out}"))

    # --- Коробков–Барабанов: смесь и её унимодальная аппроксимация --------
    # Эталон sigma — аппроксимация смеси N(160, 225) (sigma = 15),
    # а не sigma вертикальных проводников.
    mu, sd, vb = S.bimodal_moments()
    ref_sd = math.sqrt(S.UNIMODAL_APPROX["var"])
    ref_mu = S.UNIMODAL_APPROX["mu"]
    out.append(_mk(
        "L2.2a", "Смесь: sigma против аппроксимации N(160,225)", "reference",
        abs(sd - ref_sd), 0.0, 0.5,
        f"смесь sigma={sd:.2f}; источник {ref_sd:.2f}; "
        f"межмодовая дисперсия {vb:.1f}"))
    out.append(_mk(
        "L2.2b", "Смесь: среднее против 160 мкм", "reference",
        abs(mu - ref_mu), 0.0, 2.0, f"смесь mu={mu:.2f}"))

    ms = S.mode_spacing()
    out.append(_mk(
        "L2.2c", "Разнос мод = размер пиксела принтера", "info",
        float(ms["spacing"]), None, None,
        f"PIX={ms['pix']:.2f}; отклонение {ms['abs_dev']:.2f} "
        f"({ms['rel_dev'] * 100:.1f} %)",
        "Растеризация названа источником пиков с шагом в пиксел: "
        "бимодальность — два соседних растровых уровня, веса 2:1 — "
        "доли проводников."))

    # --- Коробков–Барабанов: таблица буквальной моделью источника --------
    rows, rms = S.table_report()
    detail = "; ".join(f"{r['orientation'][:4]}/{r['cls']}: "
                       f"{r['model']:.1f} vs {r['table']:.0f}" for r in rows)
    out.append(_mk(
        "L2.3", "Таблица источника (6 ячеек) буквальной моделью", "info",
        float(rms), None, None,
        "Модель источника не воспроизводит собственную "
        "некомпенсированную таблицу.",
        f"{detail}. Расхождение локализовано в источнике, не в "
        "реализации; вероятная причина — значения сняты с "
        "экспериментальных маркеров, а не с модельных кривых."))

    for cls, ref in S.TABLE_COMP.items():
        v = S.min_width(cls=cls, compensated=True)
        out.append(_mk(
            f"L2.4.{cls}", f"После компенсации, класс {cls}", "reference",
            v, ref, 8.0, "W~N(w_d,324); delta=0, sigma=18"))

    for wd, ref in ((100.0, 334_000), (1500.0, 19_000)):
        nl, nr = n_rows(wd)
        out.append(_mk(
            f"L2.5.{int(wd)}", f"Объём выборки при w_d={wd:.0f}",
            "reference", nl * nr, ref, 0.03 * ref,
            "Формула ожидаемого размера выборки: ~334 тыс. / ~19 тыс."))

    out.append(_mk(
        "L2.6", "Аваков: треугольник 2.5 мкм без коррекции", "reference",
        triangle_eroded(), 1884.0, 40.0,
        "Аваков: эрозия 300 нм/сторону, измерено 1884 нм",
        "арифметическая согласованность, не валидация модели"))

    out.append(_mk(
        "L2.7", "Иванов: регуляризация и прогнозная ошибка", "observation",
        "не проверено", "0.8 нм", None,
        "Иванов: измеренные контуры и оценка по Гранику",
        "требует измеренных контуров; синтетика — это L3, не L2"))

    out.append(_mk(
        "L2.8", "Рыжикова: критический размер пары полосок", "observation",
        "не проверено", "161 нм (изобр.) / 167 нм (маска)", None,
        "Рыжикова табл.1: lambda=248, NA=0.6, sigma=0.5",
        "тон полосок и конвенция порога не однозначны"))

    scan = S.identify()
    best = scan[0]
    out.append(_mk(
        "L2.9", "Идентифицируемость (o_exp, sigma) по 6 ячейкам", "info",
        float(best["rms"]), None, None,
        "Ни один набор не закрывает все ячейки.",
        "Скан: " + "; ".join(f"o={r['o_exp']:.0f}/s={r['sigma']:.0f}"
                              f"->{r['rms']:.1f}" for r in scan)
        + ". o_exp=75 чинит вертикаль (539.5 против 540), но ломает "
          "диагональ/горизонталь (RMS 89.6)."))

    out.append(_mk(
        "L2.10", "Доля не-отвержений нормальности около 30 % при alpha=0.01",
        "info", "не проверено", None, None,
        "Источник: подвыборки по 1000, критерии KS и Д'Агостино, "
        "но не указано, какой дал 30 %.",
        "KS чувствителен к ступенькам CDF, Д'Агостино — только к "
        "моментам; KS с оценёнными параметрами требует поправки "
        "Лиллиефорса. Воспроизведение не заявляется."))

    out.append(_mk(
        "L2.11", "Границы квантования различаются по смыслу", "info",
        float(S.PIX_UM / 2.0), None, None,
        "PIX/2 — граница для среднего смещения округления.",
        "Половина пиксела — граница для СРЕДНЕГО смещения; два пиксела "
        "(около 40 мкм) у автора — эмпирическая граница ИНДИВИДУАЛЬНЫХ "
        "отклонений. Смешивать нельзя."))
    return out
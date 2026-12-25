"""source_model.py — аналитическая модель Коробкова–Барабанова (2025).

Эталон уровня L2 (внешняя валидация на чужих опубликованных данных).
Не зависит от нашей оптики, резиста и растеризации: чистая аналитика.

Источник
--------
Коробков М. А., Барабанов В. С. Вероятностный подход к оценке качества
проведения операции фотолитографии при производстве печатных плат //
Известия вузов России. Радиоэлектроника. 2025. Т. 28, № 1. С. 17–34.
DOI 10.32603/1993-8985-2025-28-1-17-34.

Ключевое соотношение (стр. 30):
    w_exp(w_d) = w_d + delta_exp(w_d) = w_d + delta_pm(w_d) + o_exp

ВАЖНО: delta_pm измерена на ФОТОШАБЛОНЕ и уже содержит растеризацию.
Добавлять raster_bias поверх delta_pm — двойной счёт (отозванная ветвь A).
"""
from __future__ import annotations

import math

# --- стр. 29: кусочные модели delta_pm (МНК), порог 400 мкм ------------------
THETA = {
    "vertical":   (-5497.0,  13.0,  -1.0),
    "diagonal":   (-9957.0,  -7.0, -33.0),
    "horizontal": (-9341.0, -14.0, -38.0),
}
R2_FIT   = {"vertical": 0.90, "diagonal": 0.97, "horizontal": 0.95}
SIGMA_PM = {"vertical": 14.0, "diagonal": 18.0, "horizontal": 23.0}

O_EXP     = 65.0                 # стр. 29–30, подпись рис. 10 и текст
SIGMA_EXP = 18.0                 # стр. 30, среднее по всем направлениям
TOL       = {3: 0.20, 1: 0.30}   # стр. 30, допуск класса 3 / класса 1
PIX_UM    = 25400.0 / 1200.0     # 21.1667; в статье округлено до 21

# --- стр. 30, таблица: мин. воспроизводимая w_d при P = 0.97 -----------------
TABLE_P097 = {
    ("vertical", 3): 540.0, ("diagonal", 3): 220.0, ("horizontal", 3): 190.0,
    ("vertical", 1): 350.0, ("diagonal", 1): 180.0, ("horizontal", 1): 160.0,
}
# --- стр. 31: после компенсации, W ~ N(w_d, 324) -----------------------------
TABLE_COMP = {3: 190.0, 1: 130.0}
VAR_COMP   = 324.0

# --- стр. 28: бимодальное распределение и его унимодальная аппроксимация -----
BIMODAL = dict(mu1=154.0, mu2=177.0, var=100.0, w1=2.0 / 3.0, w2=1.0 / 3.0, wd=175.0)
UNIMODAL_APPROX = dict(mu=160.0, var=225.0)

# --- стр. 27, ф-ла (3): ожидаемый размер выборки -----------------------------
SAMPLE_SIZE_REF = {100.0: 334_000.0, 1500.0: 19_000.0}

ORIENTATIONS = ("vertical", "diagonal", "horizontal")


def delta_pm(w, o: str = "vertical"):
    """Кусочная модель искажения на фотошаблоне (стр. 29). Скаляр или массив."""
    t1, t2, t3 = THETA[o]
    if hasattr(w, "__len__"):
        import numpy as np
        wa = np.asarray(w, dtype=float)
        if np.any(wa <= 0.0):
            raise ValueError("w_d должно быть положительным")
        return np.where(wa <= 400.0, t1 / wa + t2, t3)
    if w <= 0.0:
        raise ValueError("w_d должно быть положительным")
    return t1 / w + t2 if w <= 400.0 else t3


def delta_exp(w: float, o: str = "vertical", o_exp: float = O_EXP) -> float:
    """delta_exp = delta_pm + o_exp. Растеризация УЖЕ внутри delta_pm."""
    return delta_pm(w, o) + o_exp


def w_exp(w: float, o: str = "vertical", o_exp: float = O_EXP) -> float:
    return w + delta_exp(w, o, o_exp)


def _Phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def P_exp(w: float, o: str = "vertical", cls: int = 3,
          sigma: float = SIGMA_EXP, o_exp: float = O_EXP,
          compensated: bool = False) -> float:
    """Вероятность попадания ширины в поле допуска +-TOL[cls] (стр. 30)."""
    d = 0.0 if compensated else delta_exp(w, o, o_exp)
    k = TOL[cls]
    return _Phi((k * w - d) / sigma) - _Phi((-k * w - d) / sigma)


def min_width(o: str = "vertical", cls: int = 3, target: float = 0.97,
              sigma: float = SIGMA_EXP, o_exp: float = O_EXP,
              compensated: bool = False,
              lo: float = 80.0, hi: float = 900.0, step: float = 0.25):
    """Первый переход P через target снизу вверх («первый переход»).

    Прежняя ветвь A использовала «последний переход» по немонотонной
    (пилообразной) кривой — это давало 540.5 за счёт двойного счёта.
    """
    prev = P_exp(lo, o, cls, sigma, o_exp, compensated) >= target
    w = lo + step
    while w <= hi:
        cur = P_exp(w, o, cls, sigma, o_exp, compensated) >= target
        if cur and not prev:
            return round(w, 2)
        prev, w = cur, w + step
    return None


def bimodal_moments():
    """Моменты смеси 2/3*N(154,100) + 1/3*N(177,100)."""
    b = BIMODAL
    mu = b["w1"] * b["mu1"] + b["w2"] * b["mu2"]
    vb = b["w1"] * (b["mu1"] - mu) ** 2 + b["w2"] * (b["mu2"] - mu) ** 2
    return mu, math.sqrt(b["var"] + vb), vb


def mode_spacing():
    """Разнос мод против размера пиксела: механизм бимодальности."""
    d = BIMODAL["mu2"] - BIMODAL["mu1"]
    return dict(spacing=d, pix=PIX_UM, abs_dev=abs(d - PIX_UM),
                rel_dev=abs(d - PIX_UM) / PIX_UM)


def table_report(o_exp: float = O_EXP, sigma: float = SIGMA_EXP):
    """Прогон всей таблицы источника (6 ячеек) буквальной моделью."""
    rows, err = [], []
    for (o, cls), ref in TABLE_P097.items():
        v = min_width(o=o, cls=cls, sigma=sigma, o_exp=o_exp)
        rows.append(dict(orientation=o, cls=cls, model=v, table=ref, delta=v - ref))
        err.append(v - ref)
    rms = math.sqrt(sum(e * e for e in err) / len(err))
    return rows, rms


def identify(o_exps=(65.0, 75.0), sigmas=(14.0, 18.0, 20.0)):
    """Скан (o_exp, sigma): существует ли набор, закрывающий все 6 ячеек."""
    out = []
    for ox in o_exps:
        for sg in sigmas:
            _, rms = table_report(ox, sg)
            out.append(dict(o_exp=ox, sigma=sg, rms=rms))
    return sorted(out, key=lambda r: r["rms"])


def _selftest():
    mu, sd, vb = bimodal_moments()
    assert abs(mu - 161.667) < 0.01, mu
    assert abs(sd - 14.75) < 0.01, sd
    assert abs(vb - 117.56) < 0.05, vb
    rows, rms = table_report()
    assert abs(rms - 39.2) < 0.2, rms
    for cls, ref in TABLE_COMP.items():
        v = min_width(cls=cls, compensated=True)
        assert abs(v - ref) < 8.0, (cls, v, ref)
    ms = mode_spacing()
    assert abs(ms["spacing"] - 23.0) < 1e-9
    print(f"смесь: mu={mu:.2f}, sigma={sd:.2f}, межмодовая дисперсия={vb:.1f}")
    print(f"таблица источника: RMS={rms:.1f} мкм (6 ячеек)")
    for r in rows:
        print(f"  {r['orientation']:11s} кл.{r['cls']}: "
              f"модель {r['model']:6.1f} | таблица {r['table']:5.0f} | Δ {r['delta']:+6.1f}")
    print(f"разнос мод {ms['spacing']:.1f} мкм против PIX {ms['pix']:.2f} "
          f"({ms['rel_dev']*100:.1f} %)")
    print("Все самопроверки пройдены.")


if __name__ == "__main__":
    _selftest()
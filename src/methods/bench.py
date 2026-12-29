"""
bench.py — конфигурации и синтетическая генерация.

СТАТУС:
  * реальные загрузчики LithoSim/LithoBench НЕ реализованы (формат не верифицирован);
  * probe() извлекает фактическую схему из файлов — использовать при появлении данных;
  * synthetic() генерирует набор НАШЕЙ моделью по параметрам основного текста
    LithoSim. Ground truth — наша модель, НЕ эталон статьи.

Конфигурация взята из основного текста (NA=1.35, lambda=193 нм).
Значения из ответа рецензентам (NA=0.55, lambda=13.5 нм) НЕ используются.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np
import torch

from optics import ProjectionOptics, grating_mask, rect_mask
from resist import dill_expose, dev_rate_mack, develop_slice
from constants import DILL_A, DILL_B, DILL_C

__all__ = ["BenchConfig", "lithosim_paper", "consistency_report",
           "probe", "synthetic"]

LITHOSIM_CLAIMS = {
    "main_text": dict(na=1.35, lam_nm=193.0, pixel_nm=1.0, hw=4096,
                      dose_levels=13, dose_span=0.12,
                      defocus_levels=5, defocus_span_nm=80.0,
                      n_sources=600, zernike_terms=37),
    "rebuttal":  dict(na=0.55, lam_nm=13.5),   # НЕ используется
}


@dataclass
class BenchConfig:
    name: str
    na: float
    lam_nm: float
    pixel_nm: float          # шаг сетки ПРЕДСТАВЛЕНИЯ маски
    hw: int
    source: str              # "files" | "paper" | "synthetic"
    provenance: str = ""
    half_pitch_nm: float = 40.0
    sigma_max: float = 0.85
    # вычислительная сетка (прореженная относительно pixel_nm)
    calc_N: int = 256
    calc_d_rho: float = 0.04

    @property
    def calc_dx_nm(self) -> float:
        return self.calc_d_rho * self.lam_nm / self.na

    def validate(self):
        if not (0.05 < self.na < 1.6 and 1.0 < self.lam_nm < 500.0):
            raise ValueError(f"нефизичная конфигурация: {asdict(self)}")
        if self.source == "paper":
            warnings.warn(
                "конфигурация из текста статьи; ground truth будет считаться "
                "НАШЕЙ моделью. Это не воспроизведение бенчмарка.",
                UserWarning, stacklevel=2)
        if not self.provenance:
            raise ValueError("provenance обязательно: укажите источник значений")
        return self


def lithosim_paper(calc_N: int = 256, calc_d_rho: float = 0.04) -> BenchConfig:
    """Конфигурация по основному тексту LithoSim (Sec. 3.1-3.2)."""
    m = LITHOSIM_CLAIMS["main_text"]
    return BenchConfig(
        name="LithoSim-like (paper config)",
        na=m["na"], lam_nm=m["lam_nm"], pixel_nm=m["pixel_nm"], hw=m["hw"],
        source="paper",
        provenance="LithoSim main text Sec.3.1-3.2: NA=1.35, lambda=193nm, "
                   "1nm/pixel, 4096x4096. Rebuttal values (0.55/13.5) NOT used. "
                   "half_pitch=40nm chosen for physical consistency (see report).",
        half_pitch_nm=40.0, sigma_max=0.85,
        calc_N=calc_N, calc_d_rho=calc_d_rho).validate()


def consistency_report(cfg: BenchConfig) -> dict:
    """Проверки физической и вычислительной согласованности."""
    lam, na, s = cfg.lam_nm, cfg.na, cfg.sigma_max
    hp = cfg.half_pitch_nm
    k1 = hp * na / lam
    rep = dict(
        lam_over_NA_nm=lam / na,
        nyquist_coherent_nm=lam / (2 * na),
        nyquist_partial_nm=lam / (2 * na * (1 + s)),
        declared_pixel_nm=cfg.pixel_nm,
        pixel_oversampling=(lam / (2 * na * (1 + s))) / cfg.pixel_nm,
        optical_diameter_nm=10 * lam / (na * (1 + s)),
        declared_field_nm=cfg.hw * cfg.pixel_nm,
        field_in_opt_diameters=cfg.hw * cfg.pixel_nm / (10 * lam / (na * (1 + s))),
        half_pitch_nm=hp, k1=k1,
        two_beam_limit_nm=lam / (4 * na),
        half_pitch_feasible=bool(hp >= lam / (4 * na)),
        calc_dx_nm=cfg.calc_dx_nm,
        calc_field_nm=cfg.calc_N * cfg.calc_dx_nm,
        calc_dx_adequate=bool(cfg.calc_dx_nm <= lam / (2 * na * (1 + s))),
    )
    if not rep["half_pitch_feasible"]:
        rep["warning"] = (
            f"полупериод {hp} нм ниже предела двухпучковой интерференции "
            f"{rep['two_beam_limit_nm']:.1f} нм (k1={k1:.3f} < 0.25). "
            "Одиночной экспозицией недостижимо; нужна декомпозиция.")
    return rep


def probe(root, max_files: int = 40) -> dict:
    """Извлекает фактическую схему из файлов. Ничего не предполагает о формате."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(root)
    rep = {"root": str(root), "files": [], "meta": []}
    for i, p in enumerate(sorted(root.rglob("*"))):
        if i >= max_files:
            break
        if not p.is_file():
            continue
        it = {"path": str(p.relative_to(root)), "suffix": p.suffix,
              "bytes": p.stat().st_size}
        try:
            if p.suffix == ".npy":
                a = np.load(p, mmap_mode="r")
                it.update(shape=list(a.shape), dtype=str(a.dtype))
            elif p.suffix == ".npz":
                with np.load(p) as z:
                    it["keys"] = {k: list(z[k].shape) for k in z.files}
            elif p.suffix in (".json", ".yaml", ".yml", ".toml", ".txt"):
                it["text_head"] = p.read_text(errors="replace")[:800]
                rep["meta"].append(it["path"])
            elif p.suffix in (".parquet", ".pq"):
                try:
                    import pyarrow.parquet as pq
                    it["columns"] = [(f.name, str(f.type)) for f in pq.read_schema(p)]
                    it["rows"] = pq.ParquetFile(p).metadata.num_rows
                except ImportError:
                    it["note"] = "pip install pyarrow"
        except Exception as e:
            it["error"] = f"{type(e).__name__}: {e}"
        rep["files"].append(it)
    return rep


def synthetic(cfg: BenchConfig = None, n: int = 8, seed: int = 0,
              d_nm: float = 100.0, dose_mJ: float = 20.0,
              split: str = "topology") -> dict:
    """Синтетический набор, размеченный НАШЕЙ моделью.

    split="topology": train на решётках, test на прямоугольных клипах.
    Это НЕ OOD-протокол LithoSim (требует OPC, которого у нас нет).

    Возвращает маски, условия, контуры и явный disclaimer.
    """
    cfg = (cfg or lithosim_paper()).validate()
    rep = consistency_report(cfg)
    if not rep["half_pitch_feasible"]:
        raise ValueError(rep["warning"])
    if not rep["calc_dx_adequate"]:
        raise ValueError(
            f"вычислительный шаг {cfg.calc_dx_nm:.2f} нм грубее Найквиста "
            f"{rep['nyquist_partial_nm']:.1f} нм; уменьшите calc_d_rho")

    rng = np.random.default_rng(seed)
    N, dx = cfg.calc_N, cfg.calc_dx_nm
    pitch_px = max(4, round(2 * cfg.half_pitch_nm / dx))
    line_px = max(2, pitch_px // 2)
    guard = int(round(1.0 / cfg.calc_d_rho)) + 2

    kinds = ["quasar", "annular", "dipole"]
    masks, conds, contours = [], [], []
    for i in range(n):
        kind = kinds[i % len(kinds)]
        is_grating = (i % 2 == 0)
        if is_grating:
            m = grating_mask(N, pitch_px, line_px, guard_px=guard,
                             t=0.06, phase_deg=180.0)
        else:
            m = rect_mask(N, N // 2 - line_px, guard,
                          2 * line_px, N - 2 * guard,
                          value=-np.sqrt(0.06) + 0j)
        opt = ProjectionOptics(N=N, d_rho=cfg.calc_d_rho, NA=cfg.na,
                               lam_nm=cfg.lam_nm, kind=kind,
                               s_in=0.60, s_out=cfg.sigma_max, alpha_deg=30.0)
        dose_dev = float(rng.uniform(-0.12, 0.12))
        defo = float(rng.uniform(-80, 80))
        opt.set_defocus(defo)
        I = opt.aerial(m, "abbe")

        prof = I[:, N // 2].detach().cpu().numpy()[guard:N - guard]
        I0 = (dose_mJ * (1 + dose_dev)) * prof
        M = dill_expose(I0, d_nm, DILL_A, DILL_B, DILL_C, 1.0, nz=16, nt=300)
        R = dev_rate_mack(M).T
        rem = develop_slice(R, d_nm, 0.5, dx, d_nm / 16)

        masks.append(m.abs().numpy().astype(np.float32))
        conds.append(dict(source=kind, dose_dev=dose_dev, defocus_nm=defo,
                          topology="grating" if is_grating else "clip"))
        contours.append(rem[:, rem.shape[1] // 2].astype(np.uint8))

    tr = [i for i, c in enumerate(conds) if c["topology"] == "grating"]
    te = [i for i, c in enumerate(conds) if c["topology"] != "grating"]
    return dict(
        config=asdict(cfg), consistency=rep,
        mask=np.stack(masks), conditions=conds,
        contour=np.stack(contours),
        split=dict(train=tr, test=te, kind=split),
        provenance="ground truth computed by OUR optics.py + resist.py",
        disclaimer=(
            "НЕ данные LithoSim и НЕ воспроизведение бенчмарка. "
            "Конфигурация — из основного текста статьи; разметка — нашей моделью. "
            f"Сетка прорежена: {cfg.calc_dx_nm:.2f} нм вместо заявленного 1 нм; "
            f"поле {rep['calc_field_nm']:.0f} нм вместо 4096 нм. "
            "OOD-сплит по топологии, не по OPC (OPC-движка нет). "
            "Пригодно для проверки согласованности и обучаемости, "
            "НЕ для утверждений о точности относительно эталона."))
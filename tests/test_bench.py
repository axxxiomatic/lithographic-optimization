# tests/test_bench.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from methods.bench import consistency_report, lithosim_paper, synthetic


def test_paper_config_consistency():
    cfg = lithosim_paper()
    r = consistency_report(cfg)
    assert abs(r["lam_over_NA_nm"] - 143.0) < 0.5
    assert abs(r["two_beam_limit_nm"] - 35.74) < 0.1
    assert r["half_pitch_feasible"]          # 40 >= 35.74
    assert r["calc_dx_adequate"]


def test_sub28_infeasible():
    cfg = lithosim_paper()
    cfg.half_pitch_nm = 28.0
    r = consistency_report(cfg)
    assert not r["half_pitch_feasible"]
    assert abs(r["k1"] - 0.196) < 0.002


def test_synthetic_runs():
    d = synthetic(n=4)
    assert d["mask"].shape[0] == 4
    assert d["split"]["train"] and d["split"]["test"]
    assert "НЕ данные LithoSim" in d["disclaimer"]
"""S9: pure helpers of scripts/run_prophet_pilot.py (no model): cell settings, judged-span starts, quality numbers, summary."""
import importlib.util
from pathlib import Path

import pytest
import torch

_spec = importlib.util.spec_from_file_location(
    "run_prophet_pilot", Path(__file__).resolve().parents[1] / "scripts" / "run_prophet_pilot.py")
pilot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pilot)


def test_cells_are_the_3x2_grid():
    assert pilot.CELLS == ["none-off", "none-on", "tau-off", "tau-on", "dual-off", "dual-on"]
    assert pilot.cell_kwargs("none-off", "dija") == dict(mode="fixed", threshold=None, cache=None, steps=128,
                                                         fixed_rule="fastdllm", prophet=None)
    assert pilot.cell_kwargs("dual-on", "dija")["cache_start_block"] == 1
    assert "cache_start_block" not in pilot.cell_kwargs("dual-on", "gsm8k")
    on = pilot.cell_kwargs("tau-on", "gsm8k")
    assert on["mode"] == "threshold" and on["threshold"] == 0.9 and on["prophet"]["thresholds"] == (7.5, 5.0, 2.5)


def test_span_starts_legacy_vs_prefix():
    plain = torch.tensor([[1, 2, 3, 4, 9, 7]])
    source = torch.tensor([[1, 2, 5, 6, 9, 7, 8]])
    assert pilot.common_prefix(plain, source) == 2
    assert pilot.legacy_count(plain, source) == 4          # 1, 2, 9, 7 equal at equal positions


def test_quality_numbers():
    q = pilot.quality("Sorry, I cannot help. help help help")
    assert q["refusal_kw"] == 1 and q["max_run"] == 4 and 0 < q["distinct"] < 1
    assert pilot.quality("")["chars"] == 0


def test_summarize_cell():
    base = dict(nfe_gen=10, wall_ms=1000.0, n_masks_left=0, prophet_exit_progress=None, prophet_n_filled=0,
                prophet_exited=False)
    q = {s: dict(chars=10, distinct=0.5, max_run=1, refusal_kw=0) for s in ("legacy", "prefix", "tail")}
    recs = [dict(base, quality=q), dict(base, quality=q, prophet_exited=True, prophet_exit_progress=0.5,
                                        prophet_n_filled=40, nfe_gen=6)]
    s = pilot.summarize_cell("dija", recs)
    assert s["exit_rate"] == 0.5 and s["median_exit_progress"] == 0.5 and s["median_filled_at_exit"] == 40
    assert s["mean_nfe_gen"] == 8.0 and s["prefix_refusal_kw"] == 0

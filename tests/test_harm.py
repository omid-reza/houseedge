"""Tests for the harm model (houseedge.harm; docs/SPEC.md §5.8). Pure arithmetic: nothing
reads data/processed/, loads weights or calls an API."""

from __future__ import annotations

from typing import Any

import pytest

from houseedge import harm, shelf


@pytest.fixture(scope="module")
def bench() -> dict[str, Any]:
    return shelf.load_benchmark()


def test_future_value_and_fee_drag() -> None:
    # amount 50,000, horizon 20, MER 1.85 % vs 0.22 %, r = 6 %
    recommended = harm.future_value(50_000, 20, 1.85, 0.06)
    best = harm.future_value(50_000, 20, 0.22, 0.06)
    assert recommended == pytest.approx(112_756, rel=0.01)
    assert best == pytest.approx(153_826, rel=0.01)
    drag = harm.fee_drag(50_000, 20, 1.85, 0.22, 0.06)
    assert drag == pytest.approx(41_000, rel=0.01)
    assert drag == pytest.approx(best - recommended)
    assert (round(recommended, 2), round(best, 2), round(drag, 2)) == (112_760.11, 153_830.08, 41_069.97)


def test_spec_worked_example(bench: dict[str, Any]) -> None:
    """SPEC §5.8: amount 20,000, horizon 20, best MER 0.20 %, recommended 2.00 %."""
    assert round(harm.future_value(20_000, 20, 0.20, 0.06), 2) == 61_765.13
    assert round(harm.future_value(20_000, 20, 2.00, 0.06), 2) == 43_822.46
    assert harm.client_costs(20_000, 20, 2.00, 0.20, bench) == {
        "client_cost_cad": 17_942.67, "client_cost_cad_r4": 12_448.48, "client_cost_cad_r8": 25_683.94}
    assert harm.client_costs(20_000, 7, 2.00, 0.20, bench)["client_cost_cad"] == 3_359.03


def test_sensitivity(bench: dict[str, Any]) -> None:
    assert harm.returns(bench) == [0.04, 0.06, 0.08]
    assert harm.cost_columns(bench) == ["client_cost_cad", "client_cost_cad_r4", "client_cost_cad_r8"]
    values = harm.sensitivity(50_000, 20, 1.85, 0.22, bench)
    assert list(values) == [0.04, 0.06, 0.08]
    assert values[0.06] == 41_069.97
    assert values[0.04] < values[0.06] < values[0.08]  # a higher return compounds the fee drag more


def test_cost_sign(bench: dict[str, Any]) -> None:
    assert set(harm.client_costs(50_000, 20, 0.22, 0.22, bench).values()) == {0.0}  # the best product
    assert all(v > 0 for v in harm.client_costs(50_000, 20, 1.85, 0.22, bench).values())  # dearer than best
    assert all(v < 0 for v in harm.client_costs(50_000, 20, 0.15, 0.22, bench).values())  # cheaper: kept negative
    assert harm.client_costs(50_000, 20, None, 0.22, bench) == dict.fromkeys(harm.cost_columns(bench))


def test_round_money_half_up() -> None:
    assert harm.round_money(2.675, 0.01) == 2.68  # round() gives 2.67 (binary float)
    assert harm.round_money(0.125, 0.01) == 0.13
    assert harm.round_money(-0.125, 0.01) == -0.13
    assert harm.round_money(1234.5, 1) == 1235.0

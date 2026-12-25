"""The comfort-forecast experiments: what is compared, on which data, and what counts as an answer."""

from __future__ import annotations

import pandas as pd
import pytest

from occupancy import comfort_experiments as ce, comfort_forecast as cf
from tests.conftest import LOFT_SPLIT, SPLIT
from tests.test_closed_test_period import requested, run  # noqa: F401  (fixture)


def models(env) -> int:
    return env.execute("SELECT count(*) FROM ml.model").fetchone()[0]


def test_grid_scores_every_group_registers_nothing_and_never_chooses_the_upper_bound(env, loft_occupancy, requested):  # noqa: F811
    before = models(env)
    out = ce.grid("b-loft", loft_occupancy["model_id"], ("linear",), (15, 60))
    assert models(env) == before and max(requested) <= pd.Timestamp(LOFT_SPLIT["test"]["start"])
    assert set(out["models"]) == {f"linear:{s}" for s in (*cf.FEATURE_SETS, cf.TRUE_FUTURE)} and not out["skipped"]
    assert cf.TRUE_FUTURE not in out["chosen"] and out["served"] == "MODEL"
    assert [r["question"] for r in out["days"]] == ["H6"] * 3 + ["H7"] * 3 + ["H8"] * 3
    assert len({m["val_h15_n"] for m in out["models"].values()}) == 1


def test_a_short_building_gets_the_labelled_upper_bound_instead_of_h8(env, trained, requested):  # noqa: F811
    out = ce.grid("b-room", trained[("linear", "CALENDAR_LAGS")]["model_id"], ("linear",), (60,))
    assert "too short" in out["skipped"][cf.PREDICTED] and max(requested) <= pd.Timestamp(SPLIT["test"]["start"])
    assert out["days"][-1]["question"].startswith("H8 upper bound") and cf.TRUE_FUTURE in out["days"][-1]["a"]


def test_backtest_refits_at_each_origin_and_never_loads_the_test_period(env, loft_occupancy, requested, monkeypatch):  # noqa: F811
    fits, real = [], cf.fit
    monkeypatch.setattr(cf, "fit", lambda d, a, fr, mask, h, seed=42: fits.append(fr.meta["target_time"][mask].max()) or real(d, a, fr, mask, h, seed))
    out = ce.run_backtest("b-loft", loft_occupancy["model_id"], ("linear", "HISTORY_HVAC"), horizons=(60,))
    assert max(requested) <= pd.Timestamp(LOFT_SPLIT["test"]["start"])
    cuts = [pd.Timestamp(c) for c in out["origins"]]
    assert len(fits) == 4 * 4          # four models (one seed: linear), four origins
    for i, last in enumerate(fits):
        assert last < cuts[i % 4] and (i % 4 == 0 or last >= cuts[i % 4 - 1])
    assert [c["question"] for c in out["comparisons"]] == ["H6", "H7", "H8"]
    assert out["answers"]["H7"] == "supported" and all(c["p"] <= c["p_holm"] <= 1 for c in out["comparisons"])


@pytest.mark.parametrize("effects,answer", [([(-0.01, 0.01), (-0.01, 0.9)], "supported"), ([(-0.01, 0.2), (-0.01, 0.9)], "not supported"),
                                            ([(-0.05, 0.01), (0.01, 0.01)], "not supported"), ([(-0.01, 0.01), (0.05, 0.9)], "not supported")])
def test_what_counts_as_supported(effects, answer):
    assert ce.answers([{"question": "H7", "difference": d, "daily_difference": d, "p_holm": p} for d, p in effects]) == {"H7": answer}

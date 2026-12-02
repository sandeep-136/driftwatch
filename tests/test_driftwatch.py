import numpy as np
import pytest
from scipy import stats as sp
from fastapi.testclient import TestClient

from app import stats, drift, data
from app.main import app

client = TestClient(app)


@pytest.mark.parametrize("x,df", [(0.5, 1), (3.84, 1), (7.8, 3), (15.0, 4), (30.0, 10), (0.1, 2)])
def test_chi2_sf_matches_scipy(x, df):
    assert stats.chi2_sf(x, df) == pytest.approx(sp.chi2.sf(x, df), rel=1e-6, abs=1e-9)


def test_ks_matches_scipy_statistic_and_close_p():
    rng = np.random.default_rng(3)
    a, b = rng.normal(0, 1, 400), rng.normal(0.3, 1, 500)
    d, p = stats.ks_two_sample(a, b)
    ref = sp.ks_2samp(a, b, method="asymp")
    assert d == pytest.approx(ref.statistic, abs=1e-12)
    assert abs(p - ref.pvalue) < 0.01 or p / ref.pvalue == pytest.approx(1, rel=0.3)


def test_ks_identical_samples_have_p_one():
    a = np.linspace(0, 1, 200)
    d, p = stats.ks_two_sample(a, a)
    assert d == 0 and p == 1.0


def test_psi_zero_for_same_and_known_value():
    assert stats.psi_from_props([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0)
    expect = (0.7 - 0.5) * np.log(0.7 / 0.5) + (0.3 - 0.5) * np.log(0.3 / 0.5)
    assert stats.psi_from_props([0.5, 0.5], [0.7, 0.3]) == pytest.approx(expect)


def test_psi_labels():
    assert [stats.psi_label(v) for v in (0.05, 0.15, 0.4)] == ["stable", "moderate", "significant"]


def test_chi2_categorical_same_mix_not_flagged_and_changed_mix_flagged():
    cats = ["a", "b", "c"]
    same = ["a"] * 50 + ["b"] * 30 + ["c"] * 20
    _, p, df = stats.chi2_categorical(same, same, cats)
    assert p == pytest.approx(1.0) and df == 2
    _, p2, _ = stats.chi2_categorical(same, ["a"] * 20 + ["b"] * 30 + ["c"] * 50, cats)
    assert p2 < 1e-4
    table = [[50, 30, 20], [20, 30, 50]]
    assert p2 == pytest.approx(sp.chi2_contingency(table, correction=False)[1], rel=1e-6)


def test_data_is_reproducible_and_seeds_differ():
    a1, _, _ = data.generate("stable", 5)
    a2, _, _ = data.generate("stable", 5)
    a3, _, _ = data.generate("stable", 6)
    assert np.array_equal(a1["income"], a2["income"]) and not np.array_equal(a1["income"], a3["income"])


def test_injected_income_shift_is_found_and_labeled():
    r = drift.run_scenario("income_shift", 1)
    inc = next(f for f in r["features"] if f["name"] == "income")
    assert inc["injected"] and inc["flagged"]
    assert r["summary"]["injected"] == 1


def test_control_scenario_has_no_injected_features():
    r = drift.run_scenario("stable", 2)
    assert r["summary"]["injected"] == 0 and not any(f["injected"] for f in r["features"])


def test_false_alarm_rate_on_control_is_low():
    fp = sum(drift.run_scenario("stable", s)["summary"]["false_alarms"] for s in range(1, 31))
    assert fp <= 8      # 150 feature checks; alpha 0.01 expects about 1.5


def test_strength_zero_means_nothing_injected():
    r = drift.run_scenario("multi", 1, strength=0)
    assert r["summary"]["injected"] == 0


def test_pasted_columns_detect_a_shift_and_reject_short_input():
    rng = np.random.default_rng(1)
    ok = drift.analyze_pasted(rng.normal(0, 1, 200), rng.normal(1.5, 1, 200))
    assert ok["flagged"]
    with pytest.raises(ValueError):
        drift.analyze_pasted([1, 2, 3], [1, 2, 3])


def test_api_endpoints():
    assert client.get("/api/health").json()["ok"] is True
    r = client.get("/api/run", params={"scenario": "multi", "seed": 2}).json()
    assert len(r["features"]) == 5 and "summary" in r
    assert client.get("/api/run", params={"scenario": "nope"}).status_code == 400
    assert client.get("/api/run", params={"strength": 9}).status_code == 400
    assert client.get("/api/benchmark").json()["by_scenario"]["multi"]["recall"] is not None
    nums = " ".join(str(i % 7) for i in range(60))
    assert client.post("/api/paste", json={"reference": nums, "current": nums}).status_code == 200
    assert client.post("/api/paste", json={"reference": "1 2", "current": "3"}).status_code == 400

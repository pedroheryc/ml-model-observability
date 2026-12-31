import numpy as np
import pandas as pd
import pytest

from model_observability.data import FEATURES
from model_observability.replay import (
    MAX_LABEL_DELAY,
    MIN_LABEL_DELAY,
    WINDOW,
    WINDOW_START,
    replay,
)
from model_observability.scenarios import DEGRADED, NORMAL, SCENARIOS, Scenario


@pytest.fixture(scope="module")
def normal(model):
    return replay(model, NORMAL, seed=11)


@pytest.fixture(scope="module")
def degraded(model):
    return replay(model, DEGRADED, seed=11)


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_scenario_is_reproducible_from_its_seed(model, name):
    first = replay(model, SCENARIOS[name], n_requests=500, seed=11)
    second = replay(model, SCENARIOS[name], n_requests=500, seed=11)
    pd.testing.assert_frame_equal(first.requests, second.requests)
    pd.testing.assert_frame_equal(first.labels, second.labels)


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_another_seed_gives_other_traffic(model, name):
    first = replay(model, SCENARIOS[name], n_requests=500, seed=11)
    second = replay(model, SCENARIOS[name], n_requests=500, seed=12)
    for column in ("timestamp", "monthly_charges", "churn_probability", "latency_ms"):
        assert not first.requests[column].equals(second.requests[column])


def test_requests_arrive_in_order_within_the_window(normal):
    timestamps = normal.requests["timestamp"]
    assert timestamps.is_monotonic_increasing
    assert timestamps.min() >= WINDOW_START
    assert timestamps.max() < WINDOW_START + WINDOW


def test_logged_score_is_the_models_score_for_the_logged_input(model, degraded):
    requests = degraded.requests
    np.testing.assert_array_equal(model.score(requests[FEATURES]), requests["churn_probability"])


def test_scenarios_are_identical_before_the_onset(normal, degraded):
    before = normal.requests["timestamp"] < degraded.onset
    assert 0 < before.sum() < len(before)
    pd.testing.assert_frame_equal(normal.requests[before], degraded.requests[before])


def test_degraded_scenario_applies_each_fault_after_the_onset(normal, degraded):
    after = normal.requests["timestamp"] >= degraded.onset
    healthy, faulty = normal.requests[after], degraded.requests[after]

    np.testing.assert_allclose(
        faulty["monthly_charges"], healthy["monthly_charges"] * 1.35, atol=0.0051
    )
    np.testing.assert_allclose(faulty["latency_ms"], healthy["latency_ms"] * 3, atol=0.0021)
    assert healthy["support_tickets_90d"].notna().all()
    assert faulty["support_tickets_90d"].isna().mean() == pytest.approx(0.30, abs=0.03)

    untouched = [f for f in FEATURES if f not in ("monthly_charges", "support_tickets_90d")]
    pd.testing.assert_frame_equal(healthy[untouched], faulty[untouched])


def test_faults_do_not_change_the_outcomes(normal, degraded):
    pd.testing.assert_frame_equal(normal.labels, degraded.labels)


def test_every_request_gets_one_label_after_the_delay(normal):
    joined = normal.requests.merge(normal.labels, on="request_id", validate="one_to_one")
    assert len(joined) == len(normal.requests)
    delay = joined["available_at"] - joined["timestamp"]
    assert delay.min() >= MIN_LABEL_DELAY
    assert delay.max() < MAX_LABEL_DELAY
    assert normal.labels["available_at"].is_monotonic_increasing


@pytest.mark.parametrize("arguments", [{"n_requests": 0}, {"seed": -1}])
def test_rejects_invalid_arguments(model, arguments):
    with pytest.raises(ValueError):
        replay(model, NORMAL, **arguments)


@pytest.mark.parametrize(
    "fault",
    [
        {"onset_fraction": 1.1},
        {"support_tickets_null_rate": -0.1},
        {"latency_factor": 0},
        {"monthly_charges_factor": -1},
    ],
)
def test_rejects_invalid_scenarios(fault):
    with pytest.raises(ValueError):
        Scenario(name="broken", description="", **fault)

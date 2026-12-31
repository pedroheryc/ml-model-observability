import json

import pandas as pd
import pytest

from model_observability.data import FEATURES
from model_observability.replay import replay
from model_observability.runlog import LABELS_FILE, REQUESTS_FILE, read_run, write_run
from model_observability.scenarios import DEGRADED


@pytest.fixture(scope="module")
def result(model):
    return replay(model, DEGRADED, n_requests=400, seed=5)


def test_each_request_line_has_inputs_outputs_and_latency(result, tmp_path):
    write_run(result, tmp_path)
    lines = (tmp_path / REQUESTS_FILE).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 400
    for line in lines:
        record = json.loads(line)
        assert list(record["features"]) == FEATURES
        assert 0 <= record["churn_probability"] <= 1
        assert record["churn"] is (record["churn_probability"] >= 0.5)
        assert record["latency_ms"] > 0
        assert record["model_version"] == result.model_version


def test_missing_values_are_json_null(result, tmp_path):
    write_run(result, tmp_path)
    text = (tmp_path / REQUESTS_FILE).read_text(encoding="utf-8")
    missing = int(result.requests["support_tickets_90d"].isna().sum())
    assert missing > 0
    assert text.count('"support_tickets_90d": null') == missing
    assert "NaN" not in text


def test_labels_are_kept_out_of_the_request_log(result, tmp_path):
    write_run(result, tmp_path)
    assert "churned" not in (tmp_path / REQUESTS_FILE).read_text(encoding="utf-8")
    first = json.loads((tmp_path / LABELS_FILE).read_text(encoding="utf-8").splitlines()[0])
    assert list(first) == ["request_id", "available_at", "churned"]


def test_reading_a_run_restores_what_was_replayed(result, tmp_path):
    write_run(result, tmp_path)
    run = read_run(tmp_path)
    pd.testing.assert_frame_equal(
        run.requests[result.requests.columns], result.requests, check_dtype=False
    )
    pd.testing.assert_frame_equal(run.labels, result.labels, check_dtype=False)
    assert run.metadata["scenario"]["name"] == "degraded"
    assert run.metadata["seed"] == 5
    assert pd.Timestamp(run.metadata["onset"]) == result.onset


def test_labels_as_of_hides_labels_that_have_not_arrived(result, tmp_path):
    write_run(result, tmp_path)
    run = read_run(tmp_path)
    moment = result.labels["available_at"].iloc[99]
    known = run.labels_as_of(moment)
    assert len(known) == 100
    assert (known["available_at"] <= moment).all()
    assert run.labels_as_of(result.requests["timestamp"].iloc[0]).empty


def test_writing_again_replaces_the_previous_run(model, result, tmp_path):
    write_run(result, tmp_path)
    write_run(replay(model, DEGRADED, n_requests=10, seed=5), tmp_path)
    assert len(read_run(tmp_path).requests) == 10

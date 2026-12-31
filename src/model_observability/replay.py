"""Replay seeded traffic against the churn model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from model_observability.data import FEATURES, TARGET, generate_customers
from model_observability.model import ChurnModel
from model_observability.scenarios import Scenario

WINDOW_START = pd.Timestamp("2026-01-05T00:00:00Z")
WINDOW = pd.Timedelta(days=14)
THRESHOLD = 0.5
MEDIAN_LATENCY_MS = 20.0
LATENCY_SIGMA = 0.4
MIN_LABEL_DELAY = pd.Timedelta(days=2)
MAX_LABEL_DELAY = pd.Timedelta(days=7)

# Each random quantity has its own stream, so that a fault in one of them leaves the
# others unchanged and two scenarios with the same seed stay comparable per request.
_CUSTOMERS, _ARRIVALS, _LATENCY, _LABEL_DELAY, _NULLS = range(1, 6)


@dataclass(frozen=True)
class Replay:
    """``requests`` is what a server logs; ``labels`` is what becomes known later."""

    scenario: Scenario
    seed: int
    model_version: str
    onset: pd.Timestamp
    requests: pd.DataFrame
    labels: pd.DataFrame


def _offsets(rng: np.random.Generator, low: pd.Timedelta, high: pd.Timedelta, n: int):
    """Return ``n`` uniform offsets in [low, high), in whole milliseconds."""
    millisecond = pd.Timedelta(milliseconds=1)
    return pd.to_timedelta(rng.integers(low // millisecond, high // millisecond, n), unit="ms")


def replay(model: ChurnModel, scenario: Scenario, n_requests: int = 5000, seed: int = 42) -> Replay:
    """Send ``n_requests`` seeded requests to ``model`` under ``scenario``."""
    if n_requests <= 0:
        raise ValueError("n_requests must be positive")
    if seed < 0:
        raise ValueError("seed must not be negative")

    def stream(key: int) -> np.random.Generator:
        return np.random.default_rng([seed, key])

    customers = generate_customers(n_requests, stream(_CUSTOMERS))
    offsets = _offsets(stream(_ARRIVALS), pd.Timedelta(0), WINDOW, n_requests).sort_values()
    timestamps = pd.Series(WINDOW_START + offsets)
    onset = WINDOW_START + WINDOW * scenario.onset_fraction
    faulty = (timestamps >= onset).to_numpy()

    # The faults corrupt what the model receives. The customers, and so their outcomes,
    # are the same in every scenario.
    received = customers[FEATURES].copy()
    received.loc[faulty, "monthly_charges"] = (
        received.loc[faulty, "monthly_charges"] * scenario.monthly_charges_factor
    ).round(2)
    missing = faulty & (stream(_NULLS).random(n_requests) < scenario.support_tickets_null_rate)
    received["support_tickets_90d"] = (
        received["support_tickets_90d"].astype("float64").mask(missing)
    )

    latency = stream(_LATENCY).lognormal(np.log(MEDIAN_LATENCY_MS), LATENCY_SIGMA, n_requests)
    latency = np.where(faulty, latency * scenario.latency_factor, latency).round(3)
    probability = model.score(received)
    request_ids = [f"r{i:06d}" for i in range(1, n_requests + 1)]

    requests = pd.DataFrame({"request_id": request_ids, "timestamp": timestamps})
    requests = pd.concat([requests, received], axis=1)
    requests["churn_probability"] = probability
    requests["churn"] = probability >= THRESHOLD
    requests["latency_ms"] = latency

    delays = _offsets(stream(_LABEL_DELAY), MIN_LABEL_DELAY, MAX_LABEL_DELAY, n_requests)
    labels = pd.DataFrame(
        {
            "request_id": request_ids,
            "available_at": timestamps + pd.Series(delays),
            TARGET: customers[TARGET],
        }
    ).sort_values(["available_at", "request_id"], ignore_index=True)

    return Replay(
        scenario=scenario,
        seed=seed,
        model_version=model.version,
        onset=onset,
        requests=requests,
        labels=labels,
    )

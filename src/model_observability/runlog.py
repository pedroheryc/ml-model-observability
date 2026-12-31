"""Write a replay to disk as JSON lines, and read it back.

A run directory holds ``requests.jsonl`` (one scored request per line, in arrival order),
``labels.jsonl`` (one outcome per line, in the order the outcomes became known) and
``run.json`` (how the run was produced).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from model_observability.data import FEATURES, TARGET
from model_observability.replay import THRESHOLD, Replay

REQUESTS_FILE = "requests.jsonl"
LABELS_FILE = "labels.jsonl"
RUN_FILE = "run.json"


@dataclass(frozen=True)
class RunLog:
    """A run read from disk, with one column per feature in ``requests``."""

    metadata: dict[str, Any]
    requests: pd.DataFrame
    labels: pd.DataFrame

    def labels_as_of(self, moment: pd.Timestamp) -> pd.DataFrame:
        """Return only the labels already known at ``moment``."""
        return self.labels[self.labels["available_at"] <= moment].reset_index(drop=True)


def _iso(timestamp: pd.Timestamp) -> str:
    return timestamp.strftime("%Y-%m-%dT%H:%M:%S.") + f"{timestamp.microsecond // 1000:03d}Z"


def _request_record(row: dict[str, Any], model_version: str) -> dict[str, Any]:
    features = {name: row[name] for name in FEATURES}
    tickets = features["support_tickets_90d"]
    features["support_tickets_90d"] = None if pd.isna(tickets) else int(tickets)
    return {
        "request_id": row["request_id"],
        "timestamp": _iso(row["timestamp"]),
        "model_version": model_version,
        "features": features,
        "churn_probability": row["churn_probability"],
        "churn": row["churn"],
        "latency_ms": row["latency_ms"],
    }


def _write_lines(path: Path, records: list[dict[str, Any]]) -> None:
    lines = "".join(json.dumps(record, allow_nan=False) + "\n" for record in records)
    path.write_text(lines, encoding="utf-8", newline="\n")


def write_run(result: Replay, directory: Path) -> None:
    """Write ``result`` to ``directory``, replacing a previous run there."""
    directory.mkdir(parents=True, exist_ok=True)
    _write_lines(
        directory / REQUESTS_FILE,
        [_request_record(row, result.model_version) for row in result.requests.to_dict("records")],
    )
    _write_lines(
        directory / LABELS_FILE,
        [
            {
                "request_id": row["request_id"],
                "available_at": _iso(row["available_at"]),
                TARGET: row[TARGET],
            }
            for row in result.labels.to_dict("records")
        ],
    )
    metadata = {
        "scenario": asdict(result.scenario),
        "seed": result.seed,
        "n_requests": len(result.requests),
        "model_version": result.model_version,
        "threshold": THRESHOLD,
        "onset": _iso(result.onset),
    }
    (directory / RUN_FILE).write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def _read_lines(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines]


def read_run(directory: Path) -> RunLog:
    """Read a run written by :func:`write_run`."""
    requests = pd.DataFrame(
        [
            {**{k: v for k, v in record.items() if k != "features"}, **record["features"]}
            for record in _read_lines(directory / REQUESTS_FILE)
        ]
    )
    requests["timestamp"] = pd.to_datetime(requests["timestamp"], utc=True)
    requests["support_tickets_90d"] = requests["support_tickets_90d"].astype("float64")
    labels = pd.DataFrame(_read_lines(directory / LABELS_FILE))
    labels["available_at"] = pd.to_datetime(labels["available_at"], utc=True)
    metadata = json.loads((directory / RUN_FILE).read_text(encoding="utf-8"))
    return RunLog(metadata=metadata, requests=requests, labels=labels)

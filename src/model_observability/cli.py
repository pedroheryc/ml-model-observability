"""Replay a traffic scenario and write its logs."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from model_observability.model import train_model
from model_observability.replay import Replay, replay
from model_observability.runlog import write_run
from model_observability.scenarios import SCENARIOS


def summarize(result: Replay) -> pd.DataFrame:
    """Compare the requests before and after the scenario's onset."""
    requests = result.requests
    after = requests["timestamp"] >= result.onset
    periods = {"before onset": requests[~after], "after onset": requests[after]}
    return pd.DataFrame(
        {
            name: {
                "requests": f"{len(period)}",
                "mean monthly_charges": f"{period['monthly_charges'].mean():.2f}",
                "null support_tickets_90d": f"{period['support_tickets_90d'].isna().mean():.1%}",
                "p95 latency_ms": f"{period['latency_ms'].quantile(0.95):.1f}",
                "mean churn_probability": f"{period['churn_probability'].mean():.3f}",
            }
            for name, period in periods.items()
        }
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="obs-replay", description=__doc__)
    parser.add_argument("scenario", choices=sorted(SCENARIOS))
    parser.add_argument("--seed", type=int, default=42, help="traffic seed (default: 42)")
    parser.add_argument("--requests", type=int, default=5000, help="default: 5000")
    parser.add_argument("--out", type=Path, help="run directory (default: runs/<scenario>)")
    args = parser.parse_args(argv)
    if args.requests <= 0:
        parser.error("--requests must be positive")
    if args.seed < 0:
        parser.error("--seed must not be negative")

    result = replay(train_model(), SCENARIOS[args.scenario], args.requests, args.seed)
    directory = args.out or Path("runs") / args.scenario
    write_run(result, directory)
    print(f"wrote {directory.as_posix()} scenario={args.scenario} seed={args.seed}")
    print(summarize(result).to_string())


if __name__ == "__main__":
    main()

# ml-model-observability

Replay reproducible traffic against a churn model and detect data quality issues, drift
and latency regressions from the logs. Runs on a laptop CPU with synthetic data.

Part of a five-project MLOps portfolio; see the
[roadmap](https://github.com/pedroheryc/ml-churn-serving/blob/main/ROADMAP.md).

## Status

Milestone 1 in progress:

- [x] Replay harness with normal and degraded scenarios (#1)
- [ ] Data quality and drift checks with alerts (#2)
- [ ] Latency and labelled performance monitoring (#3)
- [ ] Runbook linking each alert to its evidence (#4)

## Quickstart

Requires Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/pedroheryc/ml-model-observability.git
cd ml-model-observability
uv sync --locked
uv run --no-sync obs-replay normal
uv run --no-sync obs-replay degraded
```

The degraded replay prints:

```
wrote runs/degraded scenario=degraded seed=42
                         before onset after onset
requests                         2548        2452
mean monthly_charges            62.85       85.67
null support_tickets_90d         0.0%       30.3%
p95 latency_ms                   39.6       114.1
mean churn_probability          0.287       0.358
```

## Scenarios

A replay covers 14 days of traffic. In the degraded scenario the faults start halfway
through, so the first week is a healthy reference.

| scenario | `monthly_charges` | `support_tickets_90d` | latency |
|---|---|---|---|
| `normal` | unchanged | complete | median 20 ms |
| `degraded`, from day 8 | 35% too high | 30% missing | 3 times as long |

With the same seed, both scenarios replay the same customers, arrival times and outcomes.
They are identical up to the onset, and after it differ only in the faults and the scores
those faults cause.

## Run logs

Each run directory holds three files:

- `requests.jsonl`: one scored request per line, in arrival order.
- `labels.jsonl`: whether each customer churned, in the order the answers became known,
  2 to 7 days after the request.
- `run.json`: seed, scenario settings, model version, threshold and onset.

One line of `requests.jsonl`, wrapped here for reading:

```json
{"request_id": "r000001", "timestamp": "2026-01-05T00:05:14.966Z",
 "model_version": "baseline-n5000-seed42",
 "features": {"tenure_months": 38, "monthly_charges": 49.59, "support_tickets_90d": 2,
  "contract_type": "one-year", "payment_method": "electronic-check",
  "internet_service": "dsl", "paperless_billing": false},
 "churn_probability": 0.172097, "churn": false, "latency_ms": 13.275}
```

`read_run(directory)` loads a run into data frames, and `labels_as_of(moment)` returns only
the labels known by then.

## Commands

| task | command |
|---|---|
| install | `uv sync --locked` |
| tests | `uv run --no-sync pytest` |
| lint | `uv run --no-sync ruff check . && uv run --no-sync ruff format --check .` |
| replay other traffic | `uv run --no-sync obs-replay degraded --seed 7 --requests 20000 --out runs/seed7` |
| relock dependencies | `uv lock` |

## Limitations

- Latency is simulated from the seed, not measured.
- The model is trained in this repo on the same synthetic data as
  [ml-churn-serving](https://github.com/pedroheryc/ml-churn-serving), and is called in
  process. The replay does not call that project's API.
- Logs are byte-identical between runs on the same machine with the locked dependencies.
  Other platforms may differ in the last digit of a score.
- No checks or alerts yet; see the status list above.

## License

MIT.

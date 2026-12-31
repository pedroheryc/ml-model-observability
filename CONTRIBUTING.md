# Contributing

Seeded traffic → churn model → run logs → checks and alerts.

## Commands (run from repo root)

```bash
uv sync --locked                                # install the locked environment
uv run --no-sync pytest                         # must pass before any commit
uv run --no-sync ruff check . && uv run --no-sync ruff format --check .
uv run --no-sync obs-replay degraded            # writes runs/degraded/
```

After changing dependencies in `pyproject.toml`, run `uv lock` and commit `uv.lock` in the
same commit.

## Structure

- `src/model_observability/data.py`: seeded customers; feature lists are the source of truth
- `src/model_observability/model.py`: the churn model that traffic is scored against
- `src/model_observability/scenarios.py`: the faults of each scenario
- `src/model_observability/replay.py`: arrivals, faults, scores, latency and delayed labels
- `src/model_observability/runlog.py`: run directory format, writer and reader
- `src/model_observability/cli.py`: `obs-replay`
- `tests/`: tests write into tmp dirs and never depend on `runs/`
- `docs/decisions.md`: append a decision when making a non-obvious choice

## Conventions

- English for code, docs, issues, PRs. Python 3.11+, ruff, line length 100.
- One logical change per commit; imperative subject (`Add null rate check`).
  No `Co-Authored-By` trailers.
- Work on `feat/<issue-number>-<slug>` branches; open a PR that links the issue.
  Never push to `main`, never merge.
- A new random quantity in the replay gets its own stream key. Reusing or renumbering keys
  changes every existing replay.
- If the README example output changes, update it in the same commit and explain why.

## Publication limits

- Only synthetic or public data with a compatible license. No employer code, data,
  names or infrastructure.
- Never commit `runs/`, `.venv/`, secrets or tokens.
- Commit author/email come from the repo-local git config set by the owner; do not
  change them. Do not invent activity: every commit must be a useful, tested change.

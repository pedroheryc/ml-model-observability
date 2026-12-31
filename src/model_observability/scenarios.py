"""Traffic scenarios: what goes wrong during a replay, and when."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Scenario:
    """Faults applied to requests from ``onset_fraction`` of the replay window onwards.

    The defaults apply no fault.
    """

    name: str
    description: str
    onset_fraction: float = 0.5
    monthly_charges_factor: float = 1.0
    support_tickets_null_rate: float = 0.0
    latency_factor: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.onset_fraction <= 1.0:
            raise ValueError("onset_fraction must be between 0 and 1")
        if not 0.0 <= self.support_tickets_null_rate <= 1.0:
            raise ValueError("support_tickets_null_rate must be between 0 and 1")
        if self.monthly_charges_factor <= 0 or self.latency_factor <= 0:
            raise ValueError("factors must be positive")


NORMAL = Scenario(name="normal", description="Healthy traffic for the whole window.")

DEGRADED = Scenario(
    name="degraded",
    description=(
        "From halfway through the window, monthly_charges arrives 35% too high, 30% of "
        "support_tickets_90d values are missing and requests take three times as long."
    ),
    monthly_charges_factor=1.35,
    support_tickets_null_rate=0.30,
    latency_factor=3.0,
)

SCENARIOS = {scenario.name: scenario for scenario in (NORMAL, DEGRADED)}

"""The checks behind ``docs/scenarios.md``; importing the package registers them."""

from rag_system.scenario_checks import (
    failure_checks,
    guard_checks,
    input_checks,
    security_checks,
    update_checks,
)
from rag_system.scenario_checks.base import CHECKS, KNOWN_LIMITATIONS, Outcome, ScenarioContext

__all__ = [
    "CHECKS",
    "KNOWN_LIMITATIONS",
    "Outcome",
    "ScenarioContext",
    "failure_checks",
    "guard_checks",
    "input_checks",
    "security_checks",
    "update_checks",
]

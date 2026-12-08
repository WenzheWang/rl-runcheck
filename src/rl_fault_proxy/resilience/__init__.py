"""Deterministic synthetic resilience reference model."""

from .scenarios import SCENARIOS, make_scenario
from .simulator import run_scenario

__all__ = ["SCENARIOS", "make_scenario", "run_scenario"]

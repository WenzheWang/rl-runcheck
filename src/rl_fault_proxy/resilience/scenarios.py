"""Small, fixed synthetic workloads and fault placements."""

from __future__ import annotations

SCENARIOS = (
    "normal",
    "sampler_exit",
    "sampler_hang",
    "domain_partition",
    "prefix_store_unavailable",
    "weight_interrupt",
    "stale_completion",
    "prefix_corruption",
    "trainer_exit",
)


def make_scenario(name: str, seed: int = 17) -> dict:
    """Create a JSON-compatible, isolated scenario description."""
    if not isinstance(name, str) or name not in SCENARIOS:
        raise ValueError(f"unknown scenario: {name!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed must be an integer in [0, 2**32 - 1]")
    workers = [{"id": "w0", "domain": "rack-a"},
               {"id": "w1", "domain": "rack-a"}]
    groups = [
        {"id": "g0", "policy_version": 1, "candidates": [
            {"id": "g0-c0", "tokens": 3}, {"id": "g0-c1", "tokens": 3}]},
        {"id": "g1", "policy_version": 1, "candidates": [
            {"id": "g1-c0", "tokens": 2}, {"id": "g1-c1", "tokens": 2}]},
    ]
    fault = None if name == "normal" else {
        "type": name,
        "target": {"domain_partition": "rack-a", "weight_interrupt": "r1",
                   "trainer_exit": "trainer", "prefix_store_unavailable": "prefix-store",
                   "prefix_corruption": "g0-c0"}.get(name, "w0"),
        "domain": {"domain_partition": "rack-a", "prefix_store_unavailable": "storage",
                   "weight_interrupt": "weight-plane", "trainer_exit": "trainer"}.get(name, "rack-a"),
        "at_tick": {"weight_interrupt": 2, "trainer_exit": 10,
                    "prefix_corruption": 8}.get(name, 6),
    }
    return {"name": name, "seed": seed, "max_events": 500, "max_ticks": 100,
            "workers": workers, "required_receivers": ["r0", "r1"],
            "groups": groups, "fault": fault}

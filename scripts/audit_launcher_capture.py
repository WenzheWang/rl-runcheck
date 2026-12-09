#!/usr/bin/env python3
"""Audit each captured update after its launcher parent reaches terminal state."""

import argparse
import json
from pathlib import Path
import re

from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.launcher_update import audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture_root", type=Path)
    parser.add_argument("--sacct", required=True, type=Path)
    parser.add_argument("--job-id", required=True)
    args = parser.parse_args()
    updates = []
    root = args.capture_root
    if root.is_dir() and not root.is_symlink():
        for directory in sorted(root.iterdir()):
            if re.fullmatch(r"update-[0-9]{8,}", directory.name) is None:
                continue
            step = int(directory.name.removeprefix("update-"))
            previous = root / f"update-{step - 1:08d}" if step else None
            try:
                result = audit(directory, args.sacct, args.job_id, previous_update_dir=previous)
            except (ContractError, OSError) as exc:
                result = {"status": "invalid", "first_boundary": "evidence", "reason": str(exc)}
            updates.append({"update": directory.name, **result})
    print(json.dumps({"job_id": args.job_id, "updates": updates}, indent=2, allow_nan=False))
    return int(not updates or any(update["status"] != "verified" for update in updates))


if __name__ == "__main__":
    raise SystemExit(main())

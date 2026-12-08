"""Bounded simulation campaigns, evidence bundles and exact-source replay."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import sys
from pathlib import Path

from ..contracts import load_json
from .scenarios import SCENARIOS, make_scenario
from .simulator import run_scenario


BUNDLE_FILES = ("scenario.json", "events.jsonl", "report.json", "report.md", "timeline.svg")
EXIT_CODES = {"pass": 0, "anomaly": 1, "uncovered": 3}


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def source_identity() -> dict:
    root = Path(__file__).resolve().parent
    files = {f"resilience/{p.name}": _digest(p.read_bytes()) for p in sorted(root.glob("*.py"))}
    files["contracts.py"] = _digest((root.parent / "contracts.py").read_bytes())
    return {"sha256": _digest(_json(files).encode()), "files": files}


def markdown_report(result: dict) -> str:
    report = result["report"]
    lines = ["# RL resilience simulation report", "",
             "**Synthetic run. Virtual ticks do not measure hardware time or RL gains.**", "",
             f"Scenario: `{result['scenario']['name']}` | Seed: `{result['scenario']['seed']}` | Verdict: **{report['verdict']}**", ""]
    if report.get("unsafe"):
        lines.extend([f"Negative control: `{report['unsafe']}` deliberately disables a recovery guard.", ""])
    lines.extend(["| Check | Passed | Observations |", "|---|---|---|"])
    for check in report["checks"]:
        detail = str(check.get("detail", "")).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {check['name']} | {check['passed']} | {detail} |")
    lines.extend(["", "| Simulation counter | Value |", "|---|---|"])
    for key, value in report["metrics"].items():
        lines.append(f"| {key} | {value} |")
    if report.get("uncovered"):
        lines.extend(["", "Uncovered conditions:", "", *[f"- {v}" for v in report["uncovered"]]])
    lines.extend(["", "Scope:", "", *[f"- {v}" for v in report["limitations"]], "",
                  "[Timeline](timeline.svg) · [Full event log](events.jsonl)", ""])
    return "\n".join(lines)


def timeline_svg(result: dict) -> str:
    """Show selected semantic events on a virtual-tick axis; raw trace stays complete."""
    selected_names = {"fault_injected", "worker_recovered", "attempt_rejected", "candidate_committed",
                      "group_completed", "weight_ack", "weight_published", "trainer_update",
                      "trainer_restored", "prefix_corrupted", "prefix_corruption_detected", "prefix_rejected", "prefix_restored",
                      "network_partitioned", "network_restored", "message_delayed", "watchdog_timeout"}
    events = [e for e in result["events"] if e["event"] in selected_names]
    shown = events[:100]
    width, row, top = 1120, 23, 105
    height = top + row * len(shown) + 45
    last_tick = max([e["tick"] for e in result["events"]] + [1])
    esc = lambda value: html.escape(str(value), quote=True)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="Arial, sans-serif" font-size="13" fill="#222">',
             f'<text x="20" y="28" font-size="19">RL resilience simulation: {esc(result["scenario"]["name"])}</text>',
             '<text x="20" y="52">SYNTHETIC — virtual ticks; not hardware duration or measured RL performance</text>',
             f'<text x="20" y="75">verdict={esc(result["report"]["verdict"])}; showing {len(shown)}/{len(events)} selected events; full trace retained</text>']
    for tick in range(6):
        x = 470 + tick * 120
        parts.extend([f'<line x1="{x}" y1="92" x2="{x}" y2="{height - 30}" stroke="#ddd"/>',
                      f'<text x="{x}" y="{height - 10}" text-anchor="middle">{last_tick * tick / 5:g}</text>'])
    for index, event in enumerate(shown):
        y = top + row * index
        actor = next((event[k] for k in ("worker", "worker_id", "candidate", "candidate_id", "group", "group_id", "target") if k in event), "")
        text = f'{event["tick"]:>4}  {event["event"]}  {actor}'
        x = 470 + 600 * event["tick"] / last_tick
        color = "#bc1717" if "fault" in event["event"] or "reject" in event["event"] else "#305e85"
        parts.extend([f'<text x="20" y="{y}" xml:space="preserve">{esc(text[:65])}</text>',
                      f'<circle cx="{x:.2f}" cy="{y - 4}" r="4" fill="{color}"/>'])
    parts.append("</g></svg>\n")
    return "\n".join(parts)


def _payloads(result: dict) -> dict[str, str]:
    return {
        "scenario.json": _json(result["scenario"]),
        "events.jsonl": "".join(json.dumps(e, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for e in result["events"]),
        "report.json": _json(result["report"]),
        "report.md": markdown_report(result),
        "timeline.svg": timeline_svg(result),
    }


def write_bundle(result: dict, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    payloads = _payloads(result)
    for name, content in payloads.items():
        (out / name).write_text(content, encoding="utf-8")
    receipt = {"schema_version": 1, "origin": "synthetic", "unsafe": result["report"].get("unsafe"),
               "source": source_identity(), "files": {name: _digest(content.encode()) for name, content in payloads.items()}}
    (out / "manifest.json").write_text(_json(receipt), encoding="utf-8")
    return receipt


def replay_bundle(bundle: Path, out: Path) -> dict:
    receipt = load_json(bundle / "manifest.json")
    if (set(receipt) != {"schema_version", "origin", "unsafe", "source", "files"}
            or type(receipt["schema_version"]) is not int or receipt["schema_version"] != 1
            or receipt["origin"] != "synthetic" or receipt["source"] != source_identity()
            or not isinstance(receipt["files"], dict) or set(receipt["files"]) != set(BUNDLE_FILES)):
        raise ValueError("replay source/schema mismatch; requires the recorded exact simulator source")
    for name in BUNDLE_FILES:
        path = bundle / name
        if path.is_symlink() or not path.is_file() or _digest(path.read_bytes()) != receipt["files"][name]:
            raise ValueError(f"replay artifact mismatch: {name}")
    scenario = load_json(bundle / "scenario.json")
    result = run_scenario(scenario, unsafe=receipt["unsafe"])
    for name, content in _payloads(result).items():
        if content.encode() != (bundle / name).read_bytes():
            raise ValueError(f"replay execution mismatch: {name}")
    write_bundle(result, out)
    return {"origin": "synthetic", "replay": "exact_match", "verdict": result["report"]["verdict"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    run = commands.add_parser("run")
    choice = run.add_mutually_exclusive_group()
    choice.add_argument("--scenario", choices=SCENARIOS)
    choice.add_argument("--config", type=Path)
    run.add_argument("--seed", type=int)
    run.add_argument("--unsafe-test", choices=("disable_fencing", "publish_before_ack"))
    run.add_argument("--out", required=True, type=Path)
    campaign = commands.add_parser("campaign")
    campaign.add_argument("--seeds", type=int, default=8)
    campaign.add_argument("--seed-start", type=int, default=17)
    campaign.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    campaign.add_argument("--out", required=True, type=Path)
    replay = commands.add_parser("replay")
    replay.add_argument("bundle", type=Path)
    replay.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            print("\n".join(SCENARIOS))
            return 0
        if args.command == "replay":
            result = replay_bundle(args.bundle, args.out)
            print(_json(result), end="")
            return EXIT_CODES[result["verdict"]]
        if args.command == "run":
            if args.config is not None and args.seed is not None:
                raise ValueError("--config already freezes the seed; edit the scenario instead")
            scenario = (load_json(args.config) if args.config is not None
                        else make_scenario(args.scenario or "normal", 17 if args.seed is None else args.seed))
            result = run_scenario(scenario, unsafe=args.unsafe_test)
            write_bundle(result, args.out)
            print(f"{result['report']['verdict']} (synthetic): {args.out}")
            return EXIT_CODES[result["report"]["verdict"]]
        if not 1 <= args.seeds <= 64 or len(set(args.scenarios)) != len(args.scenarios):
            raise ValueError("campaign requires 1..64 seeds and unique scenarios")
        # Validate all inputs before reserving the campaign directory.
        for name in args.scenarios:
            make_scenario(name, args.seed_start)
            make_scenario(name, args.seed_start + args.seeds - 1)
        args.out.mkdir(parents=True, exist_ok=False)
        rows = []
        for name in args.scenarios:
            for seed in range(args.seed_start, args.seed_start + args.seeds):
                result = run_scenario(make_scenario(name, seed))
                relative = f"{name}/seed-{seed}"
                write_bundle(result, args.out / relative)
                rows.append({"scenario": name, "seed": seed, "verdict": result["report"]["verdict"], "bundle": relative})
        verdict = ("anomaly" if any(r["verdict"] == "anomaly" for r in rows)
                   else "uncovered" if any(r["verdict"] == "uncovered" for r in rows) else "pass")
        summary = {"schema_version": 1, "origin": "synthetic", "verdict": verdict, "runs": rows,
                   "source": source_identity(), "note": "Finite simulated cases only; no hardware/reward coverage claim"}
        (args.out / "campaign.json").write_text(_json(summary), encoding="utf-8")
        lines = ["# RL resilience simulation campaign", "", "Synthetic run. No model execution or hardware fault injection.", "",
                 f"Runs: {len(rows)} | Verdict: {verdict}", "",
                 "| Scenario | Seed | Verdict | Report |", "|---|---|---|---|"]
        lines.extend(f"| {r['scenario']} | {r['seed']} | {r['verdict']} | [Open report]({r['bundle']}/report.md) |" for r in rows)
        (args.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"{verdict} (synthetic): {len(rows)} runs, {args.out}")
        return EXIT_CODES[verdict]
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

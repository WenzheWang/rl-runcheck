"""Evidence-bounded allocation accounting for archived ``sacct -P`` output.

No cluster queries or partition-based device-count guesses are made. Time values
are seconds; device time is device-seconds and device-hours.
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import re


_ELAPSED = re.compile(r"(?:(\d+)-)?(\d+):(\d{2}):(\d{2})\Z")
_RESOURCE = re.compile(r"gres/(?:gpu|npu)(?::[A-Za-z0-9_.-]+)?\Z")
_TERMINAL = {
    "COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY",
    "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED",
}
_FAILURE = _TERMINAL - {"COMPLETED"}


def _elapsed_seconds(row: dict[str, str]) -> int | None:
    raw = row.get("ElapsedRaw", "").strip() or row.get("Elapsed", "").strip()
    if not raw or raw in {"Unknown", "N/A", "None"}:
        return None
    if raw.isdecimal():
        return int(raw)
    match = _ELAPSED.fullmatch(raw)
    if not match:
        return None
    days, hours, minutes, seconds = match.groups()
    if int(minutes) >= 60 or int(seconds) >= 60 or (days is not None and int(hours) >= 24):
        return None
    return ((int(days or 0) * 24 + int(hours)) * 60 + int(minutes)) * 60 + int(seconds)


def _device_count(raw: str, resource: str) -> int | None:
    if not raw or raw.strip() in {"Unknown", "N/A", "None"}:
        return None
    entries: dict[str, str] = {}
    for entry in raw.split(","):
        if "=" not in entry:
            return None
        key, value = (part.strip() for part in entry.split("=", 1))
        if not key or not value or key in entries:
            return None
        entries[key] = value
    family = resource.split(":", 1)[0]
    target = {key: value for key, value in entries.items()
              if key == family or key.startswith(family + ":")}
    if any(not _RESOURCE.fullmatch(key) or not value.isdecimal()
           for key, value in target.items()):
        return None
    typed = {key: int(value) for key, value in target.items() if key.startswith(family + ":")}
    generic = int(target[family]) if family in target else None
    if generic is not None and typed and sum(typed.values()) != generic:
        return None
    if ":" in resource:
        if resource in typed:
            return typed[resource]
        # A generic count cannot prove the type, including when it is zero.
        if generic is not None:
            return None
        # An explicit list of other types proves zero for the requested type.
        return 0 if typed else (0 if any(key in entries for key in ("cpu", "node", "billing")) else None)
    if generic is not None:
        return generic
    if typed:
        return sum(typed.values())
    # A recognized allocation without the requested family establishes zero.
    # An arbitrary key/value pair alone does not establish an allocation.
    return 0 if any(key in entries for key in ("cpu", "node", "billing")) or any(
        key.startswith("gres/") for key in entries
    ) else None


def _timestamp(raw: str) -> datetime | None:
    if not raw or raw in {"Unknown", "N/A", "None"}:
        return None
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        return None


def _timeline(rows: list[dict[str, object]]) -> dict[str, int | None]:
    intervals: list[tuple[datetime, datetime]] = []
    for row in rows:
        start = row["_start"]
        end = row["_end"]
        elapsed = row["elapsed_seconds"]
        if not isinstance(start, datetime) or not isinstance(end, datetime):
            return {"wall_span_seconds": None, "execution_union_seconds": None,
                    "between_execution_gap_seconds": None}
        if (start.utcoffset() is None) != (end.utcoffset() is None):
            return {"wall_span_seconds": None, "execution_union_seconds": None,
                    "between_execution_gap_seconds": None}
        if end < start:
            return {"wall_span_seconds": None, "execution_union_seconds": None,
                    "between_execution_gap_seconds": None}
        if elapsed is None or (end - start).total_seconds() != elapsed:
            return {"wall_span_seconds": None, "execution_union_seconds": None,
                    "between_execution_gap_seconds": None}
        intervals.append((start, end))
    if not intervals or any((a.tzinfo is None) != (b.tzinfo is None) for a, b in intervals):
        return {"wall_span_seconds": None, "execution_union_seconds": None,
                "between_execution_gap_seconds": None}
    try:
        intervals.sort()
        first, last = intervals[0][0], max(end for _, end in intervals)
        union = 0
        current_start, current_end = intervals[0]
        for start, end in intervals[1:]:
            if start <= current_end:
                current_end = max(current_end, end)
            else:
                union += int((current_end - current_start).total_seconds())
                current_start, current_end = start, end
        union += int((current_end - current_start).total_seconds())
        wall = int((last - first).total_seconds())
    except (TypeError, ValueError):
        return {"wall_span_seconds": None, "execution_union_seconds": None,
                "between_execution_gap_seconds": None}
    return {"wall_span_seconds": wall, "execution_union_seconds": union,
            "between_execution_gap_seconds": wall - union}


def allocation_cost(raw: bytes, job_ids: list[str], *, resource: str = "gres/gpu") -> dict:
    """Account exact parent jobs in one archived sacct export.

    Requested IDs must be decimal whole-job IDs. Missing or repeated parent rows
    raise ``ValueError``. Step rows are ignored. Null device totals mean the
    export cannot establish a complete allocation total; known subtotals remain
    available but must never be presented as a full cost.
    """
    if not isinstance(raw, bytes):
        raise TypeError("raw must be bytes")
    if not isinstance(job_ids, list) or not job_ids or any(
        not isinstance(job_id, str) or not job_id.isdecimal() for job_id in job_ids
    ) or len(set(job_ids)) != len(job_ids):
        raise ValueError("job_ids must be unique decimal whole-job IDs")
    if not isinstance(resource, str) or not _RESOURCE.fullmatch(resource):
        raise ValueError("resource must be a generic or typed gres/gpu or gres/npu key")
    content = raw.decode("utf-8-sig")
    lines = [line for line in content.splitlines() if line.strip()]
    if not lines:
        raise ValueError("empty sacct export")
    headers = lines[0].split("|")
    if headers[-1] == "":
        headers.pop()
    if len(headers) != len(set(headers)) or "JobID" not in headers or "State" not in headers:
        raise ValueError("sacct header needs unique JobID and State columns")
    parents: dict[str, dict[str, str]] = {}
    requested = set(job_ids)
    for line in lines[1:]:
        fields = line.split("|")
        if len(fields) == len(headers) + 1 and fields[-1] == "":
            fields.pop()
        if len(fields) != len(headers):
            raise ValueError("sacct row does not match header")
        row = dict(zip(headers, fields))
        job_id = row["JobID"].strip()
        if job_id not in requested:
            continue
        if job_id in parents:
            raise ValueError(f"duplicate parent record for job {job_id}")
        parents[job_id] = row
    missing = requested - parents.keys()
    if missing:
        raise ValueError(f"missing parent record for jobs: {', '.join(sorted(missing))}")

    jobs = []
    for job_id in job_ids:
        row = parents[job_id]
        elapsed = _elapsed_seconds(row)
        state = row["State"].strip().split(" ", 1)[0].rstrip("+").upper()
        terminal = state in _TERMINAL
        device_count = _device_count(row.get("AllocTRES", "").strip(), resource)
        issues = []
        if not terminal:
            issues.append("nonterminal_or_unknown_state")
        if elapsed is None:
            issues.append("elapsed_unknown")
        if device_count is None:
            issues.append("allocation_unknown")
        start = _timestamp(row.get("Start", "").strip())
        end = _timestamp(row.get("End", "").strip())
        jobs.append({
            "job_id": job_id, "state": state, "terminal": terminal,
            "failed": state in _FAILURE, "elapsed_seconds": elapsed, "elapsed_s": elapsed,
            "device_count": device_count,
            "device_seconds": elapsed * device_count if elapsed is not None and device_count is not None else None,
            "device_hours": elapsed * device_count / 3600 if elapsed is not None and device_count is not None else None,
            "card_hours": elapsed * device_count / 3600 if elapsed is not None and device_count is not None else None,
            "complete": not issues, "issues": issues,
            "start": row.get("Start", "").strip() or None,
            "end": row.get("End", "").strip() or None,
            "_start": start, "_end": end,
        })
    timeline = _timeline(jobs)
    public_jobs = [{key: value for key, value in job.items() if not key.startswith("_")} for job in jobs]
    all_elapsed = all(job["elapsed_seconds"] is not None for job in jobs)
    all_devices = all(job["complete"] for job in jobs)
    known_elapsed = sum(job["elapsed_seconds"] or 0 for job in jobs)
    known_device_seconds = sum(job["device_seconds"] or 0 for job in jobs)
    failed = [job for job in jobs if job["failed"]]
    summary = {
        "job_count": len(jobs), "complete": all_devices,
        "total_job_elapsed_seconds": known_elapsed if all_elapsed else None,
        "known_job_elapsed_seconds": known_elapsed,
        "failed_job_elapsed_seconds": sum(job["elapsed_seconds"] or 0 for job in failed)
        if all(job["elapsed_seconds"] is not None for job in failed) else None,
        "known_failed_job_elapsed_seconds": sum(job["elapsed_seconds"] or 0 for job in failed),
        "total_device_seconds": known_device_seconds if all_devices else None,
        "total_device_hours": known_device_seconds / 3600 if all_devices else None,
        "known_device_seconds": known_device_seconds,
        "known_device_hours": known_device_seconds / 3600,
        **timeline,
    }
    return {"source_sha256": hashlib.sha256(raw).hexdigest(), "resource": resource,
            "jobs": public_jobs, "complete_card_hours": summary["total_device_hours"],
            "summary": summary}

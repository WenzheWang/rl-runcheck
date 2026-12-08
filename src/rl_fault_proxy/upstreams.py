"""Read-only discovery of branch movement relative to explicit upstream pins.

This is a notification surface, not migration.capture/diff and not an updater.
Use migration.capture/diff on two local checkouts before accepting an upgrade.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import quote, urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler
from urllib.error import HTTPError, URLError

from .migration import MigrationError

SHA = re.compile(r"[0-9a-f]{40}\Z")
BRANCH = re.compile(r"refs/heads/[A-Za-z0-9][A-Za-z0-9_./-]*\Z")
REPO = re.compile(r"/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:\.git)?\Z")
HOSTS = {"github.com", "gitcode.com"}
MAX_WORKERS = 4
MAX_REST_BYTES = 65536


def _url(value: object) -> str:
    if not isinstance(value, str):
        raise MigrationError("repository URL must be a string")
    try:
        parts = urlsplit(value)
        port = parts.port
    except ValueError as exc:
        raise MigrationError("invalid repository URL") from exc
    if (parts.scheme != "https" or parts.hostname not in HOSTS or port is not None
            or parts.username or parts.password or parts.query or parts.fragment
            or not REPO.fullmatch(parts.path) or ".." in parts.path):
        raise MigrationError("repository must be a plain HTTPS GitHub/GitCode owner/repo URL")
    return value


def _branch(value: object) -> str:
    if (not isinstance(value, str) or not BRANCH.fullmatch(value) or ".." in value
            or "//" in value or value.endswith("/")):
        raise MigrationError("branch must be a full safe refs/heads/... name")
    return value


def validate_lock(lock: object) -> dict:
    if not isinstance(lock, dict) or set(lock) != {"schema_version", "upstreams"} or lock["schema_version"] != 1:
        raise MigrationError("lock must have schema_version=1 and upstreams only")
    rows = lock["upstreams"]
    if not isinstance(rows, list) or not rows:
        raise MigrationError("upstreams must be a nonempty array")
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"id", "url", "branch", "pin", "pin_kind", "smoke"}:
            raise MigrationError("each upstream needs id, url, branch, pin, pin_kind, smoke")
        name = row["id"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name in seen:
            raise MigrationError("upstream id must be safe and unique")
        seen.add(name)
        _url(row["url"])
        _branch(row["branch"])
        pin = row["pin"]
        if pin is not None and (not isinstance(pin, str) or not SHA.fullmatch(pin)):
            raise MigrationError("pin must be a 40-character lowercase commit SHA or null")
        if row["pin_kind"] not in ("tracking", "locally_validated"):
            raise MigrationError("pin_kind must distinguish tracking from locally_validated")
        if pin is None and row["pin_kind"] != "tracking":
            raise MigrationError("an unpinned source cannot be locally_validated")
        smoke = row["smoke"]
        if not isinstance(smoke, list) or not smoke or any(not isinstance(s, str) or not s.strip() for s in smoke):
            raise MigrationError("smoke must be a nonempty list of descriptions")
    return lock


def _remote_head(url: str, branch: str) -> tuple[str | None, str | None]:
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("GIT_CONFIG_") and key not in ("GIT_ASKPASS", "SSH_ASKPASS")}
    env.update({"GIT_TERMINAL_PROMPT": "0", "GIT_CONFIG_GLOBAL": os.devnull,
                "GIT_CONFIG_SYSTEM": os.devnull, "GIT_ASKPASS": os.devnull,
                "SSH_ASKPASS": os.devnull, "GCM_INTERACTIVE": "never"})
    try:
        result = subprocess.run(["git", "-c", "credential.helper=", "ls-remote", "--exit-code", url, branch],
                                capture_output=True, text=True, timeout=15, check=False, env=env)
    except (OSError, subprocess.TimeoutExpired):
        return None, "git_unavailable_or_timed_out"
    if result.returncode != 0:
        return None, "remote_unreachable_or_branch_absent"
    lines = result.stdout.splitlines()
    if len(lines) != 1:
        return None, "ambiguous_remote_ref"
    parts = lines[0].split("\t")
    if len(parts) != 2 or parts[1] != branch or not SHA.fullmatch(parts[0]):
        return None, "invalid_remote_ref"
    return parts[0], None


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        return None


def _github_rest_head(url: str, branch: str) -> tuple[str | None, str | None]:
    """Query only the public GitHub branch endpoint derived from a validated lock row."""
    _url(url)
    _branch(branch)
    parts = urlsplit(url)
    if parts.hostname != "github.com":
        return None, "rest_not_supported_for_host"
    owner, repo = parts.path.removesuffix(".git").strip("/").split("/")
    branch_name = branch.removeprefix("refs/heads/")
    endpoint = f"https://api.github.com/repos/{owner}/{repo}/branches/{quote(branch_name, safe='')}"
    request = Request(endpoint, headers={"Accept": "application/vnd.github+json",
                                         "User-Agent": "rl-fault-proxy-upstream-observer"})
    try:
        with build_opener(_NoRedirect).open(request, timeout=8) as response:
            raw = response.read(MAX_REST_BYTES + 1)
    except (OSError, HTTPError, URLError, TimeoutError):
        return None, "github_rest_unreachable"
    if len(raw) > MAX_REST_BYTES:
        return None, "github_rest_response_too_large"
    try:
        payload = json.loads(raw)
    except (UnicodeError, json.JSONDecodeError):
        return None, "github_rest_invalid_json"
    if not isinstance(payload, dict) or payload.get("name") != branch_name:
        return None, "github_rest_unexpected_branch"
    commit = payload.get("commit")
    sha = commit.get("sha") if isinstance(commit, dict) else None
    if not isinstance(sha, str) or not SHA.fullmatch(sha):
        return None, "github_rest_invalid_sha"
    return sha, None


def _observe_remote(row: dict) -> tuple[str | None, str, str | None]:
    head, git_error = _remote_head(row["url"], row["branch"])
    if head is not None:
        return head, "git_ls_remote", None
    if urlsplit(row["url"]).hostname == "github.com":
        head, rest_error = _github_rest_head(row["url"], row["branch"])
        if head is not None:
            return head, "github_public_rest", None
        return None, "git_then_github_public_rest", f"{git_error};{rest_error}"
    return None, "git_ls_remote", git_error


def discover(lock: dict, observed: dict | None = None) -> dict:
    validate_lock(lock)
    if observed is not None:
        if not isinstance(observed, dict) or set(observed) != {"observed"} or not isinstance(observed["observed"], dict):
            raise MigrationError("observed file must contain only an observed object")
        unknown = set(observed["observed"]) - {row["id"] for row in lock["upstreams"]}
        if unknown:
            raise MigrationError("observed file has unknown upstream id")
    remote = None
    if observed is None:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            remote = list(pool.map(_observe_remote, lock["upstreams"]))
    results = []
    for index, row in enumerate(lock["upstreams"]):
        if observed is None:
            head, source, error = remote[index]
        else:
            head = observed["observed"].get(row["id"])
            if head is not None and (not isinstance(head, str) or not SHA.fullmatch(head)):
                raise MigrationError("observed commit must be a 40-character lowercase SHA or null")
            error = None if head is not None else "observed_missing"
            source = "provided_unverified"
        if head is None:
            status = "unreachable" if observed is None else "unknown_observation"
        elif row["pin"] is None:
            status = "unpinned"
        elif head == row["pin"]:
            status = "same"
        else:
            status = "changed"
        results.append({"id": row["id"], "url": row["url"], "branch": row["branch"],
                        "pin": row["pin"], "pin_kind": row["pin_kind"],
                        "observed_commit": head, "observation_source": source,
                        "status": status, "error": error,
                        "baseline_approval_required": row["pin"] is None,
                        "affected_smoke": row["smoke"] if status == "changed" else [],
                        "next_step": ("use migration.capture/diff on pinned and candidate local checkouts; "
                                      "then run affected smoke before manually changing a pin") if status == "changed" else None})
    return {"schema_version": 1, "updates_applied": False, "results": results}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lock", type=Path)
    parser.add_argument("--observed", type=Path, help="offline supplied observations; not independently verified")
    args = parser.parse_args(argv)
    try:
        lock = json.loads(args.lock.read_text())
        observed = json.loads(args.observed.read_text()) if args.observed else None
        result = discover(lock, observed)
    except (OSError, UnicodeError, json.JSONDecodeError, MigrationError) as exc:
        print(f"upstreams: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

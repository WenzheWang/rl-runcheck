"""Build one offline evidence report for an archived launcher attempt.

The report describes evidence sufficiency, not training health or independent
holdout quality.  It never executes archived material or queries a scheduler.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
import hashlib
import os
from pathlib import Path
import stat

from .contracts import ContractError
from .launcher_inspection import inspect_capture
from .launcher_update import _allocation


_SOURCE_NAMES = ("config", "checkpoint_ref", "replay")
_SMALL_REFERENCE_LIMIT = 1024 * 1024
_DIR_FD_OPEN = os.open in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY")


def _absolute(path: Path) -> Path:
    """Normalize ``path`` lexically, without following a symlink."""
    return Path(os.path.abspath(os.fspath(path)))


def _unsafe_lexical_path(path: Path, root: Path) -> str | None:
    """Reject a symlink or ambiguous missing/``..`` walk inside the attempt."""
    raw = Path(path)
    current = Path(raw.anchor) if raw.is_absolute() else Path.cwd()
    parts = raw.parts[1:] if raw.is_absolute() else raw.parts
    missing_inside = False
    for part in parts:
        if part in ("", "."):
            continue
        if part == "..":
            if missing_inside:
                return "ambiguous_path_traversal"
            current = current.parent
            continue
        current = current / part
        inside = current == root or root in current.parents
        if not inside:
            continue
        try:
            mode = os.lstat(current).st_mode
        except FileNotFoundError:
            missing_inside = True
            continue
        except OSError:
            return "unreadable_path"
        if stat.S_ISLNK(mode):
            return "symlink_not_accepted"
    return None


@contextmanager
def _open_source(root: Path, relative: Path):
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
    with ExitStack() as stack:
        if _DIR_FD_OPEN:
            flags |= os.O_NOFOLLOW
            directory_flags = flags | os.O_DIRECTORY
            directory = os.open(root, directory_flags)
            stack.callback(os.close, directory)
            for part in relative.parts[:-1]:
                directory = os.open(part, directory_flags, dir_fd=directory)
                stack.callback(os.close, directory)
            fd = os.open(relative.name, flags, dir_fd=directory)
        else:
            fd = os.open(root / relative, flags)
        stack.callback(os.close, fd)
        with os.fdopen(fd, "rb", closefd=False) as stream:
            yield stream


def _file_identity(info: os.stat_result) -> tuple:
    return info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _source(path: Path | None, root: Path, name: str) -> dict:
    if path is None:
        return {"status": "missing", "path": None}
    raw = Path(path)
    candidate = _absolute(raw)
    try:
        relative = candidate.relative_to(root)
    except ValueError:
        return {"status": "invalid", "path": None, "reason": "outside_attempt_root"}
    display = relative.as_posix()
    if ".." in raw.parts:
        unsafe = _unsafe_lexical_path(raw, root)
        if unsafe is not None:
            return {"status": "invalid", "path": display, "reason": unsafe}
    current = root
    try:
        info = os.lstat(current)
        for part in relative.parts:
            current = current / part
            info = os.lstat(current)
            if stat.S_ISLNK(info.st_mode):
                return {"status": "invalid", "path": display, "reason": "symlink_not_accepted"}
    except FileNotFoundError:
        return {"status": "missing", "path": display}
    except OSError:
        return {"status": "invalid", "path": display, "reason": "unreadable_path"}
    if not stat.S_ISREG(info.st_mode):
        return {"status": "invalid", "path": display, "reason": "expected_regular_file"}

    identity = _file_identity(info)
    invalid = {"status": "invalid", "path": display}
    try:
        with _open_source(root, relative) as stream:
            if _file_identity(os.fstat(stream.fileno())) != identity:
                return {**invalid, "reason": "source_changed"}
            if name == "checkpoint_ref":
                if info.st_size > _SMALL_REFERENCE_LIMIT:
                    return {**invalid, "reason": "checkpoint_ref_must_be_small_text_manifest"}
                data = stream.read(_SMALL_REFERENCE_LIMIT + 1)
                if len(data) > _SMALL_REFERENCE_LIMIT or b"\0" in data:
                    return {**invalid, "reason": "checkpoint_ref_must_be_small_text_manifest"}
                size, digest = len(data), hashlib.sha256(data)
            else:
                digest = hashlib.sha256()
                size = 0
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    size += len(chunk)
                    digest.update(chunk)
            if (size != info.st_size or _file_identity(os.fstat(stream.fileno())) != identity
                    or _file_identity(os.lstat(candidate)) != identity):
                return {**invalid, "reason": "source_changed"}
    except OSError:
        return {"status": "invalid", "path": display, "reason": "unreadable_file"}
    if size == 0:
        return {"status": "missing", "path": display, "size_bytes": 0}
    return {"status": "present", "path": display, "size_bytes": size,
            "sha256": digest.hexdigest()}


def _capture(attempt_dir: Path, job_id: str) -> dict:
    capture_dir = attempt_dir / "update-capture"
    if not capture_dir.exists() and not capture_dir.is_symlink():
        return {"state": "absent", "counts": dict.fromkeys(
            ("aligned", "mismatch", "pending", "invalid"), 0), "updates": []}
    if capture_dir.is_symlink():
        return {"state": "invalid", "reason": "update-capture: symlink is not accepted",
                "counts": dict.fromkeys(("aligned", "mismatch", "pending", "invalid"), 0),
                "updates": []}
    if not capture_dir.is_dir():
        return {"state": "invalid", "reason": "update-capture: expected real directory",
                "counts": dict.fromkeys(("aligned", "mismatch", "pending", "invalid"), 0),
                "updates": []}
    try:
        inspected = inspect_capture(capture_dir, job_id, strict_names=True)
    except (OSError, ValueError) as exc:
        reason = str(exc).replace(f"{attempt_dir}/", "").replace(str(attempt_dir), ".")
        return {"state": "invalid", "reason": reason,
                "counts": dict.fromkeys(("aligned", "mismatch", "pending", "invalid"), 0),
                "updates": []}
    return {"state": "inspected", "accounting": inspected["accounting"],
            "counts": inspected["counts"], "updates": inspected["updates"]}


def audit_attempt(attempt_dir: Path, job_id: str, sacct: Path, *,
                  config: Path | None = None, checkpoint_ref: Path | None = None,
                  replay: Path | None = None) -> dict:
    """Audit one attempt using only its archived files.

    Optional provenance files are identities only: their presence and hashes do
    not establish model correctness, checkpoint contents, or holdout quality.
    """
    if not isinstance(job_id, str) or not job_id.isdecimal():
        raise ContractError("job_id: expected decimal whole-job ID")
    root = _absolute(Path(attempt_dir))
    if root.is_symlink() or (root.exists() and not root.is_dir()):
        raise ContractError("attempt_dir: expected real directory")

    allocation = _allocation(Path(sacct), job_id, required_device_count=None)
    sources = {
        "config": _source(config, root, "config"),
        "checkpoint_ref": _source(checkpoint_ref, root, "checkpoint_ref"),
        "replay": _source(replay, root, "replay"),
    }
    capture = _capture(root, job_id)
    missing = [name for name in _SOURCE_NAMES if sources[name]["status"] == "missing"]
    if allocation["status"] == "missing":
        missing.append("sacct")
    if capture["state"] == "absent" or (
        capture["state"] == "inspected" and not capture["updates"]
    ):
        missing.append("capture")

    invalid = (allocation["status"] == "unverified"
               or any(source["status"] == "invalid" for source in sources.values())
               or capture["state"] == "invalid"
               or capture["counts"]["invalid"] > 0)
    incomplete = (bool(missing)
                  or allocation["status"] in {"missing", "nonterminal", "unknown"}
                  or capture["counts"]["pending"] > 0)
    status = "invalid" if invalid else "incomplete" if incomplete else "complete"
    return {"schema": "launcher-attempt-evidence/v1", "job_id": job_id,
            "status": status, "allocation": allocation, "sources": sources,
            "capture": capture, "missing": missing}

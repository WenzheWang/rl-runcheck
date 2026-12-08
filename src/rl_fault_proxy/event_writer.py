"""Synchronous, single-owner JSONL event producer for one fresh run."""

from __future__ import annotations

import json
import math
import os
import threading
import time
from pathlib import Path

from .contracts import ContractError
from .event_contracts import validate_header, validate_record


class EventWriter:
    def __init__(self, path: str | Path, header: dict, *, clock=time.monotonic):
        self._pid = os.getpid()
        self._thread = threading.get_ident()
        self._clock = clock
        self._base_time = clock()
        if (not isinstance(self._base_time, (int, float)) or isinstance(self._base_time, bool)
                or not math.isfinite(self._base_time) or self._base_time < 0):
            raise ContractError("event clock must start at a finite nonnegative value")
        self._file = None
        self._closed = False
        self._seq = 0
        self._last_time = 0.0
        # JSON round-trip snapshots nested values and rejects values JSON cannot represent.
        snapshot = self._snapshot(header)
        validate_header(snapshot)
        start = {"seq": 0, "time_s": 0.0, "kind": "run_start", "payload": snapshot}
        validate_record(start)
        self._file = Path(path).open("x", encoding="utf-8")
        try:
            self._write(start)
        except BaseException:
            self._close_safely()
            raise

    @staticmethod
    def _snapshot(value):
        try:
            return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
        except (TypeError, ValueError, OverflowError, RecursionError) as exc:
            raise ContractError(f"event value is not JSON: {exc}") from exc

    def _owner(self):
        if os.getpid() != self._pid or threading.get_ident() != self._thread:
            raise RuntimeError("event writer belongs to its creating PID and thread")

    def _active(self):
        self._owner()
        if self._closed:
            raise RuntimeError("event writer is closed")

    def _write(self, record):
        try:
            self._file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
            self._file.flush()
        except BaseException:
            self._close_safely()
            raise
        self._seq += 1

    def _prepare_record(self, kind, payload):
        self._active()
        try:
            return self._prepare_active_record(kind, payload)
        except ContractError:
            # A rejected value has not transferred ownership to a write.
            raise
        except BaseException:
            self._close_safely()
            raise

    def _prepare_active_record(self, kind, payload):
        snapshot = self._snapshot(payload)
        current = self._clock()
        if (not isinstance(current, (int, float)) or isinstance(current, bool)
                or not math.isfinite(current) or current < self._base_time):
            raise ContractError("event clock must be finite, nonnegative and nondecreasing")
        elapsed = current - self._base_time
        if (not isinstance(elapsed, (int, float)) or isinstance(elapsed, bool)
                or not math.isfinite(elapsed) or elapsed < self._last_time or elapsed < 0):
            raise ContractError("event clock must be finite, nonnegative and nondecreasing")
        record = {"seq": self._seq, "time_s": elapsed, "kind": kind, "payload": snapshot}
        validate_record(record)
        return record, elapsed

    def _record(self, kind, payload):
        record, elapsed = self._prepare_record(kind, payload)
        self._write(record)
        self._last_time = elapsed

    def emit(self, kind: str, payload: dict) -> None:
        self._active()
        if kind in ("run_start", "run_end"):
            raise ContractError("terminal and start records require writer lifecycle methods")
        self._record(kind, payload)

    def finish(self, status: str = "completed", reason: str | None = None) -> None:
        self._active()
        payload = {"status": status}
        if reason is not None:
            payload["reason"] = reason
        record, elapsed = self._prepare_record("run_end", payload)
        try:
            self._write(record)
            self._last_time = elapsed
        finally:
            if self._closed:
                self._close_safely()
            else:
                self.close()

    def _close_safely(self) -> None:
        try:
            self.close()
        except BaseException:
            pass

    def close(self) -> None:
        self._owner()
        if not self._closed:
            self._closed = True
            if self._file is not None:
                self._file.close()

    def __enter__(self):
        self._active()
        return self

    def __exit__(self, exc_type, exc, traceback):
        if self._closed:
            return False
        if exc_type is None:
            self.finish()
        else:
            try:
                self.finish("failed", exc_type.__name__)
            except BaseException:
                self._close_safely()
        return False

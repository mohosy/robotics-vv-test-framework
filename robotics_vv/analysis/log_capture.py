"""Structured logging system for V&V simulation runs."""

from __future__ import annotations

import csv
import io
import json
from collections import deque
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from typing import Any, Deque, Dict, List, Optional


class LogLevel(IntEnum):
    """Log severity levels."""

    DEBUG = 0
    INFO = 1
    WARN = 2
    ERROR = 3
    CRITICAL = 4


_LEVEL_NAMES = {
    LogLevel.DEBUG: "DEBUG",
    LogLevel.INFO: "INFO",
    LogLevel.WARN: "WARN",
    LogLevel.ERROR: "ERROR",
    LogLevel.CRITICAL: "CRITICAL",
}

_NAME_TO_LEVEL = {v: k for k, v in _LEVEL_NAMES.items()}


@dataclass
class LogEntry:
    """A single log entry.

    Attributes:
        timestamp: Simulation time in seconds.
        level: Severity level.
        source: Module or component that produced the log.
        message: Human-readable log message.
        data: Optional structured data payload.
    """

    timestamp: float
    level: str  # "DEBUG", "INFO", "WARN", "ERROR", "CRITICAL"
    source: str
    message: str
    data: Dict[str, Any] = field(default_factory=dict)


class SimulationLogger:
    """Ring-buffered, queryable simulation logger.

    Captures timestamped log entries from all simulation modules with
    configurable buffer size to limit memory consumption.

    Args:
        max_entries: Maximum number of entries retained in the ring buffer.
            Oldest entries are dropped when the limit is exceeded.
    """

    def __init__(self, max_entries: int = 100_000) -> None:
        self._buffer: Deque[LogEntry] = deque(maxlen=max_entries)
        self._max_entries = max_entries

    # ------------------------------------------------------------------
    # Logging API
    # ------------------------------------------------------------------

    def log(
        self,
        timestamp: float,
        level: str,
        source: str,
        message: str,
        data: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Append a log entry.

        Args:
            timestamp: Simulation time.
            level: One of DEBUG, INFO, WARN, ERROR, CRITICAL.
            source: Source module name.
            message: Log message.
            data: Optional structured data.
        """
        entry = LogEntry(
            timestamp=timestamp,
            level=level.upper(),
            source=source,
            message=message,
            data=data if data is not None else {},
        )
        self._buffer.append(entry)

    def debug(self, timestamp: float, source: str, message: str, data: Optional[Dict[str, Any]] = None) -> None:
        self.log(timestamp, "DEBUG", source, message, data)

    def info(self, timestamp: float, source: str, message: str, data: Optional[Dict[str, Any]] = None) -> None:
        self.log(timestamp, "INFO", source, message, data)

    def warn(self, timestamp: float, source: str, message: str, data: Optional[Dict[str, Any]] = None) -> None:
        self.log(timestamp, "WARN", source, message, data)

    def error(self, timestamp: float, source: str, message: str, data: Optional[Dict[str, Any]] = None) -> None:
        self.log(timestamp, "ERROR", source, message, data)

    def critical(self, timestamp: float, source: str, message: str, data: Optional[Dict[str, Any]] = None) -> None:
        self.log(timestamp, "CRITICAL", source, message, data)

    # ------------------------------------------------------------------
    # Query API
    # ------------------------------------------------------------------

    def query(
        self,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
        level: Optional[str] = None,
        source: Optional[str] = None,
    ) -> List[LogEntry]:
        """Filter log entries by time range, level, and/or source.

        Args:
            start_time: Include entries at or after this time.
            end_time: Include entries at or before this time.
            level: Minimum severity level string (e.g. 'WARN').
            source: Exact source name to filter by.

        Returns:
            List of matching LogEntry objects.
        """
        min_level = _NAME_TO_LEVEL.get(level.upper(), LogLevel.DEBUG) if level else LogLevel.DEBUG
        results: List[LogEntry] = []

        for entry in self._buffer:
            if start_time is not None and entry.timestamp < start_time:
                continue
            if end_time is not None and entry.timestamp > end_time:
                continue
            entry_level = _NAME_TO_LEVEL.get(entry.level, LogLevel.DEBUG)
            if entry_level < min_level:
                continue
            if source is not None and entry.source != source:
                continue
            results.append(entry)

        return results

    @property
    def entries(self) -> List[LogEntry]:
        """Return all entries currently in the buffer."""
        return list(self._buffer)

    def clear(self) -> None:
        """Clear all log entries."""
        self._buffer.clear()

    def __len__(self) -> int:
        return len(self._buffer)

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def export_json(self, path: str) -> None:
        """Export all log entries to a JSON file.

        Args:
            path: Destination file path.
        """
        records = [asdict(e) for e in self._buffer]
        with open(path, "w") as fh:
            json.dump(records, fh, indent=2, default=str)

    def export_csv(self, path: str) -> None:
        """Export all log entries to a CSV file.

        Args:
            path: Destination file path.
        """
        with open(path, "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["timestamp", "level", "source", "message", "data"])
            for entry in self._buffer:
                writer.writerow([
                    entry.timestamp,
                    entry.level,
                    entry.source,
                    entry.message,
                    json.dumps(entry.data, default=str),
                ])

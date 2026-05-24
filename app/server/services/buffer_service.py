"""Recent in-memory buffer for structured valid records."""

from __future__ import annotations

from collections import deque
from typing import Any


class RecentBuffer:
    """Store the most recent valid records in memory."""

    def __init__(self, max_size: int) -> None:
        self._records: deque[dict[str, Any]] = deque(maxlen=max_size)

    def append(self, record: dict[str, Any]) -> None:
        """Append one enriched record."""
        self._records.append(record)

    def clear(self) -> None:
        """Remove all buffered records."""
        self._records.clear()

    def latest(self) -> dict[str, Any] | None:
        """Return the latest record if present."""
        if not self._records:
            return None
        return self._records[-1]

    def has_data(self) -> bool:
        """Return whether the buffer contains records."""
        return bool(self._records)

    def to_list(self) -> list[dict[str, Any]]:
        """Return buffered records as a list."""
        return list(self._records)

    def history(self, variable_name: str, limit: int) -> list[dict[str, Any]]:
        """Return recent timestamp/value pairs for a variable."""
        rows: list[dict[str, Any]] = []
        for record in list(self._records)[-limit:]:
            values = record.get("record_by_variable", {})
            if variable_name in values:
                rows.append(
                    {
                        "timestamp_utc": record.get("timestamp_utc"),
                        "tag": variable_name,
                        "value": values[variable_name],
                    }
                )
        return rows

"""Validation and reconstruction helpers for ingested raw lines."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ParsedRecord:
    """A valid raw line reconstructed into tag and variable mappings."""

    raw_line: str
    values: list[float]
    record_by_tag: dict[str, float]
    record_by_variable: dict[str, float]


@dataclass(frozen=True)
class ValidationResult:
    """Result of validating a raw input line."""

    is_valid: bool
    status: str
    message: str
    expected_field_count: int
    received_field_count: int
    parsed_record: ParsedRecord | None = None


def parse_raw_line(
    raw_line: str | None,
    tags: list[str],
    sensor_to_variable: dict[str, str],
    separator: str,
    decimal_separator: str,
) -> ValidationResult:
    """Validate and reconstruct one raw semicolon-separated line."""
    expected_count = len(tags)
    if raw_line is None:
        return ValidationResult(False, "DISCARDED_EMPTY_LINE", "raw_line_missing", expected_count, 0)

    cleaned_line = raw_line.strip()
    if not cleaned_line:
        return ValidationResult(False, "DISCARDED_EMPTY_LINE", "raw_line_empty", expected_count, 0)

    parts = [part.strip() for part in cleaned_line.split(separator)]
    received_count = len(parts)
    if received_count != expected_count:
        return ValidationResult(
            False,
            "DISCARDED_FIELD_COUNT",
            "field_count_mismatch",
            expected_count,
            received_count,
        )

    values: list[float] = []
    for part in parts:
        normalized = part.replace(decimal_separator, ".") if decimal_separator != "." else part
        try:
            values.append(float(normalized))
        except ValueError:
            return ValidationResult(
                False,
                "DISCARDED_TYPE_ERROR",
                f"non_numeric_value: {part}",
                expected_count,
                received_count,
            )

    record_by_tag = dict(zip(tags, values))
    record_by_variable = {
        sensor_to_variable[sensor_id]: value
        for sensor_id, value in record_by_tag.items()
        if sensor_id in sensor_to_variable
    }

    if len(record_by_variable) != expected_count:
        return ValidationResult(
            False,
            "DISCARDED_FIELD_COUNT",
            "tag_dictionary_mapping_incomplete",
            expected_count,
            received_count,
        )

    return ValidationResult(
        True,
        "OK_VALIDATED",
        "raw_line_valid",
        expected_count,
        received_count,
        ParsedRecord(cleaned_line, values, record_by_tag, record_by_variable),
    )

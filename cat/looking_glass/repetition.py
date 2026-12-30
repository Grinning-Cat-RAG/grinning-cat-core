"""Deterministic guard against runaway repeated output from language models.

The guard detects maximal periodic runs whose repeated unit is 1..8 characters
long and whose total length reaches the configured threshold
(``CAT_MAX_REPETITION_CHARS``, default 2000). Such runs are collapsed to a
short prefix of whole repeated units; every other character is left untouched.
"""

from cat.env import get_env_int

DEFAULT_MAX_REPETITION_CHARS = 2000
MAX_PERIOD = 8


def get_max_repetition_chars() -> int:
    """Return the configured runaway-repetition threshold in characters."""
    value = get_env_int("CAT_MAX_REPETITION_CHARS")
    return value if value is not None else DEFAULT_MAX_REPETITION_CHARS


def _resolve_max_run_chars(max_run_chars: int | None) -> int:
    if max_run_chars is not None:
        return max_run_chars
    return get_max_repetition_chars()


def _find_runaway_runs(text: str, threshold: int) -> list[tuple[int, int, int]]:
    """Find maximal periodic runs of length >= threshold with period 1..8.

    Returns non-overlapping ``(start, end, period)`` tuples in text order.
    """
    n = len(text)
    if n < threshold:
        return []

    candidates: list[tuple[int, int, int]] = []
    for period in range(1, MAX_PERIOD + 1):
        if n <= period:
            continue
        run_start = 0
        for j in range(n - period):
            if text[j] != text[j + period]:
                end = j + period
                length = end - run_start
                if length >= threshold and length > period:
                    candidates.append((run_start, end, period))
                run_start = j + 1
        end = n
        length = end - run_start
        if length >= threshold and length > period:
            candidates.append((run_start, end, period))

    if not candidates:
        return []

    # A run with minimal period p also matches every multiple of p up to 8;
    # keep the smallest period for each identical interval.
    by_interval: dict[tuple[int, int], int] = {}
    for start, end, period in candidates:
        key = (start, end)
        if key not in by_interval or period < by_interval[key]:
            by_interval[key] = period

    runs = sorted(
        ((start, end, period) for (start, end), period in by_interval.items()),
        key=lambda run: (run[0], run[1]),
    )

    # Resolve the rare overlap between maximal runs of different periods by
    # trimming the later run to the end of the previous one.
    resolved: list[tuple[int, int, int]] = []
    last_end = 0
    for start, end, period in runs:
        if start < last_end:
            start = last_end
        if end - start >= threshold and end - start > period:
            resolved.append((start, end, period))
            last_end = end
    return resolved


def collapse_runaway_repetition(
    text: str,
    max_run_chars: int | None = None,
    keep_chars: int = 120,
) -> str:
    """Collapse runaway periodic runs in ``text`` to a short prefix.

    Args:
        text: Text to sanitize.
        max_run_chars: Minimum run length to collapse; defaults to
            ``CAT_MAX_REPETITION_CHARS`` (2000).
        keep_chars: Maximum number of characters kept from a collapsed run.
            Whole repeated units are kept, at least one unit.

    Returns:
        The sanitized text, or ``text`` unchanged when no run qualifies.
    """
    threshold = _resolve_max_run_chars(max_run_chars)
    runs = _find_runaway_runs(text, threshold)
    if not runs:
        return text

    parts: list[str] = []
    cursor = 0
    for start, end, period in runs:
        parts.append(text[cursor:start])
        run_length = end - start
        if run_length <= keep_chars:
            parts.append(text[start:end])
        else:
            unit = text[start:start + period]
            keep_units = max(1, keep_chars // period)
            parts.append(unit * keep_units)
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


def is_runaway_tail(text: str, max_run_chars: int | None = None) -> bool:
    """Return True when ``text`` ends with a runaway periodic run.

    Only the last ``max_run_chars`` characters are inspected: if they are
    periodic with a unit of length 1..8, the text ends with a qualifying run.
    """
    threshold = _resolve_max_run_chars(max_run_chars)
    if len(text) < threshold:
        return False
    suffix = text[-threshold:]
    for period in range(1, MAX_PERIOD + 1):
        if period >= len(suffix):
            break
        if suffix[period:] == suffix[:-period]:
            return True
    return False

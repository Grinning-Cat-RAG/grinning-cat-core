"""Pure helpers for the closed page-metadata whitelist.

Page fields are ``page_start``/``page_end`` (1-based inclusive range),
``page_number`` (1-based) and ``page`` (0-based, PyMuPDF style). Bools are
never accepted as ints and out-of-range values are ignored. Non-paged metadata
never gains page keys.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypeGuard


def _is_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _valid_page_number(value: Any) -> int | None:
    if _is_int(value) and value >= 1:
        return value
    return None


def _valid_page(value: Any) -> int | None:
    if _is_int(value) and value >= 0:
        return value + 1
    return None


def _valid_range(metadata: Mapping[str, Any]) -> tuple[int, int] | None:
    start = metadata.get("page_start")
    end = metadata.get("page_end")
    if _is_int(start) and _is_int(end) and 1 <= start <= end:
        return start, end
    return None


def page_number_from_metadata(metadata: Mapping[str, Any] | None) -> int | None:
    """Return the 1-based page number from ``page_number`` or 0-based ``page``.

    ``page_number`` (int, not bool, >= 1) is preferred; otherwise a valid
    ``page`` (int, not bool, >= 0) is converted to 1-based. Returns ``None``
    when no valid page information exists.
    """
    if not metadata:
        return None
    number = _valid_page_number(metadata.get("page_number"))
    if number is not None:
        return number
    return _valid_page(metadata.get("page"))


def page_range_from_metadata(
    metadata: Mapping[str, Any] | None,
) -> tuple[int, int] | None:
    """Return a valid 1-based inclusive page range, or ``None``.

    A valid existing ``page_start``/``page_end`` pair wins; otherwise the range
    is derived from :func:`page_number_from_metadata`.
    """
    if not metadata:
        return None
    page_range = _valid_range(metadata)
    if page_range is not None:
        return page_range
    number = page_number_from_metadata(metadata)
    if number is None:
        return None
    return number, number


def normalize_page_metadata(metadata: dict[str, Any]) -> None:
    """Normalize page keys in ``metadata`` in place.

    A valid ``page_start``/``page_end`` range is kept; otherwise invalid range
    keys are removed and the range is derived from ``page_number``/``page``.
    Invalid or bool ``page``/``page_number`` keys are dropped while valid ones
    are kept. Non-paged metadata is left without page keys.
    """
    if not isinstance(metadata, dict):
        return
    has_valid_range = _valid_range(metadata) is not None
    if not has_valid_range:
        metadata.pop("page_start", None)
        metadata.pop("page_end", None)
    if "page_number" in metadata and _valid_page_number(metadata["page_number"]) is None:
        metadata.pop("page_number")
    if "page" in metadata and _valid_page(metadata["page"]) is None:
        metadata.pop("page")
    if not has_valid_range:
        number = page_number_from_metadata(metadata)
        if number is not None:
            metadata["page_start"] = number
            metadata["page_end"] = number

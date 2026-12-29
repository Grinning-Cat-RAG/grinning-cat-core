"""Unit tests for the pure page-metadata helpers in ``cat.page_metadata``.

The helpers normalize the closed page-field whitelist (``page_start``,
``page_end``, ``page_number``, ``page``): ``page_number`` is 1-based, ``page``
is 0-based, bools and out-of-range values are ignored, and non-paged metadata
never gains page keys.
"""

from __future__ import annotations

import pytest

from cat.page_metadata import (
    normalize_page_metadata,
    page_number_from_metadata,
    page_range_from_metadata,
)


# ---------------------------------------------------------------------------
# page_number_from_metadata
# ---------------------------------------------------------------------------


def test_page_number_from_zero_based_page():
    assert page_number_from_metadata({"page": 0}) == 1
    assert page_number_from_metadata({"page": 2}) == 3


def test_page_number_from_one_based_page_number():
    assert page_number_from_metadata({"page_number": 3}) == 3


def test_page_number_prefers_page_number_over_page():
    assert page_number_from_metadata({"page": 2, "page_number": 3}) == 3


def test_page_number_invalid_page_number_falls_back_to_page():
    assert page_number_from_metadata({"page_number": 0, "page": 2}) == 3
    assert page_number_from_metadata({"page_number": -1, "page": 2}) == 3
    assert page_number_from_metadata({"page_number": "3", "page": 2}) == 3
    assert page_number_from_metadata({"page_number": True, "page": 2}) == 3


@pytest.mark.parametrize(
    "metadata",
    [
        {},
        {"source": "doc.pdf"},
        {"page": True},
        {"page": False},
        {"page": -1},
        {"page": "2"},
        {"page": 2.0},
        {"page": None},
        {"page_number": True},
        {"page_number": False},
        {"page_number": 0},
        {"page_number": -1},
        {"page_number": "3"},
        {"page_number": 3.0},
        {"page_number": None},
    ],
)
def test_page_number_ignores_bool_negative_and_string(metadata):
    assert page_number_from_metadata(metadata) is None


# ---------------------------------------------------------------------------
# page_range_from_metadata
# ---------------------------------------------------------------------------


def test_page_range_keeps_valid_range():
    assert page_range_from_metadata({"page_start": 2, "page_end": 5}) == (2, 5)
    assert page_range_from_metadata({"page_start": 1, "page_end": 1}) == (1, 1)
    # A valid existing range wins over page_number/page.
    assert page_range_from_metadata({"page_start": 2, "page_end": 5, "page_number": 9, "page": 0}) == (2, 5)


def test_page_range_derives_from_page_number_and_page():
    assert page_range_from_metadata({"page_number": 3}) == (3, 3)
    assert page_range_from_metadata({"page": 0}) == (1, 1)
    assert page_range_from_metadata({"page": 2}) == (3, 3)
    assert page_range_from_metadata({"page": 2, "page_number": 3}) == (3, 3)


@pytest.mark.parametrize(
    "metadata",
    [
        {"page_start": 5, "page_end": 2},
        {"page_start": 0, "page_end": 2},
        {"page_start": -1, "page_end": 2},
        {"page_start": True, "page_end": 2},
        {"page_start": 2, "page_end": True},
        {"page_start": 2, "page_end": "5"},
        {"page_start": "2", "page_end": 5},
        {"page_start": 2},
        {"page_end": 5},
    ],
)
def test_page_range_invalid_range_is_ignored(metadata):
    assert page_range_from_metadata(metadata) is None


def test_page_range_invalid_range_falls_back_to_page_number():
    assert page_range_from_metadata({"page_start": 5, "page_end": 2, "page_number": 3}) == (3, 3)
    assert page_range_from_metadata({"page_start": True, "page_end": 2, "page": 0}) == (1, 1)


def test_page_range_no_page_info_returns_none():
    assert page_range_from_metadata({}) is None
    assert page_range_from_metadata({"source": "doc.pdf", "custom": 1}) is None


# ---------------------------------------------------------------------------
# normalize_page_metadata
# ---------------------------------------------------------------------------


def test_normalize_keeps_valid_range_and_valid_page_keys():
    metadata = {"page_start": 2, "page_end": 5, "page": 1, "page_number": 2}
    normalize_page_metadata(metadata)
    assert metadata == {
        "page_start": 2,
        "page_end": 5,
        "page": 1,
        "page_number": 2,
    }


def test_normalize_derives_range_from_page_number_and_page():
    metadata = {"page_number": 3}
    normalize_page_metadata(metadata)
    assert metadata == {"page_number": 3, "page_start": 3, "page_end": 3}

    metadata = {"page": 0}
    normalize_page_metadata(metadata)
    assert metadata == {"page": 0, "page_start": 1, "page_end": 1}

    metadata = {"page": 2}
    normalize_page_metadata(metadata)
    assert metadata == {"page": 2, "page_start": 3, "page_end": 3}


@pytest.mark.parametrize(
    "metadata",
    [
        {"page_start": 5, "page_end": 2},
        {"page_start": 0, "page_end": 2},
        {"page_start": -1, "page_end": 2},
        {"page_start": True, "page_end": 2},
        {"page_start": 2, "page_end": True},
        {"page_start": 2, "page_end": "5"},
        {"page_start": "2", "page_end": 5},
        {"page_start": 2},
        {"page_end": 5},
    ],
)
def test_normalize_removes_invalid_range_without_page_info(metadata):
    normalize_page_metadata(metadata)
    assert "page_start" not in metadata
    assert "page_end" not in metadata


def test_normalize_removes_invalid_range_and_derives_from_page_number():
    metadata = {"page_start": 5, "page_end": 2, "page_number": 3}
    normalize_page_metadata(metadata)
    assert metadata == {"page_number": 3, "page_start": 3, "page_end": 3}

    metadata = {"page_start": True, "page_end": 2, "page": 0}
    normalize_page_metadata(metadata)
    assert metadata == {"page": 0, "page_start": 1, "page_end": 1}


def test_normalize_drops_invalid_page_keys_and_keeps_valid_ones():
    metadata = {"page": True, "page_number": "3", "source": "doc.pdf"}
    normalize_page_metadata(metadata)
    assert metadata == {"source": "doc.pdf"}

    metadata = {"page": 2, "page_number": 0}
    normalize_page_metadata(metadata)
    assert metadata == {"page": 2, "page_start": 3, "page_end": 3}

    metadata = {"page": -1, "page_number": 4}
    normalize_page_metadata(metadata)
    assert metadata == {"page_number": 4, "page_start": 4, "page_end": 4}


def test_normalize_keeps_valid_range_and_drops_invalid_page_keys():
    metadata = {"page_start": 2, "page_end": 4, "page": True, "page_number": -1}
    normalize_page_metadata(metadata)
    assert metadata == {"page_start": 2, "page_end": 4}


def test_normalize_no_page_info_does_not_invent_pages():
    metadata = {"source": "doc.pdf", "custom": 1}
    normalize_page_metadata(metadata)
    assert metadata == {"source": "doc.pdf", "custom": 1}
    assert "page_start" not in metadata
    assert "page_end" not in metadata

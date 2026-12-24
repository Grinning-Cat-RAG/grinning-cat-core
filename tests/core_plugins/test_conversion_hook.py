from __future__ import annotations

from pathlib import Path

from langchain_core.documents.base import Blob

from cat.core_plugins.base_plugin.hooks.rabbithole import rabbithole_converts_source_to_pdf


def test_conversion_hook_default_is_a_noop(tmp_path: Path):
    blob = Blob(data=b"x", mimetype="text/plain", path="a.txt")
    assert rabbithole_converts_source_to_pdf.function(blob, tmp_path) is None
    assert rabbithole_converts_source_to_pdf.function(blob, tmp_path, None) is None

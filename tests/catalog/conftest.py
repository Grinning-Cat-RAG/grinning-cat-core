"""Host-side fixtures for the CATALOG integration test.

The cat_alog plugin is not installed in this host, so the test needs it on the
host's core-plugins path to let the REAL plugin manager discover and import it.
A temporary symlink is created before the app fixtures boot and removed
afterwards (see AGENTS.md plugin conventions: no test may leave state behind).
"""

import os
import pytest

PLUGIN_LINK = os.path.join("cat", "core_plugins", "cat_alog")
PLUGIN_TARGET = "/root/git/plugins/cat_alog"


@pytest.fixture(autouse=True)
def cat_alog_plugin_symlink():
    created = False
    if not os.path.lexists(PLUGIN_LINK):
        os.symlink(PLUGIN_TARGET, PLUGIN_LINK)
        created = True
    try:
        yield
    finally:
        if created and os.path.lexists(PLUGIN_LINK):
            os.remove(PLUGIN_LINK)

"""Exceptions raised by the deterministic install path."""

from __future__ import annotations


class InstallError(RuntimeError):
    """Base class for install-time failures (CLI maps it to an abort)."""


class ResolveError(InstallError):
    """A repo identifier did not resolve to a manifest entry."""


class DirtyTreeError(InstallError):
    """The source work tree has uncommitted changes (no ``allow_dirty``)."""


class OwnershipError(InstallError):
    """The installed tree could not be chowned to the deployment uid/gid."""

"""Human and machine output rendering for the ``converge`` CLI."""

from __future__ import annotations

import json
import sys
from typing import Sequence

EXIT_OK = 0
EXIT_DRIFT = 1
EXIT_USAGE = 2
EXIT_ABORTED = 3

_BAD_RESULT_STATUSES = frozenset({"error", "skipped", "blocked", "push_blocked"})
_SEVERITY_ORDER = {"info": 1, "warning": 2, "error": 3}
_SEVERITY_LABEL = {0: "-", 1: "info", 2: "warning", 3: "error"}


def severity_of(item) -> str:
    if isinstance(item, dict):
        return str(item.get("severity", ""))
    return item.severity


def worst(findings) -> str:
    rank = max((_SEVERITY_ORDER.get(severity_of(f), 0) for f in findings), default=0)
    return _SEVERITY_LABEL[rank]


def render_status_table(payload: dict) -> None:
    headers = ("NAME", "KIND", "STATUS", "MANAGED", "WORST", "N")
    rows = []
    for entry in payload["repos"]:
        findings = entry["findings"]
        rows.append(
            (
                entry["name"],
                entry["kind"],
                entry["status"],
                "yes" if entry["managed"] else "no",
                worst(findings),
                str(len(findings)),
            )
        )
    widths = [
        max(len(str(row[index])) for row in (headers, *rows))
        for index in range(len(headers))
    ]

    def render(row: tuple[str, ...]) -> str:
        return "  ".join(
            str(cell).ljust(widths[index]) for index, cell in enumerate(row)
        ).rstrip()

    print(render(headers))
    for row in rows:
        print(render(row))
    print_summary(payload["summary"])


def print_summary(summary: dict) -> None:
    ok = "ok" if summary["ok"] else "drift"
    print(
        f"summary: {ok} errors={summary['errors']} "
        f"warnings={summary['warnings']} info={summary['info']}"
    )


def exit_for_results(results: Sequence[dict], acting: bool) -> int:
    """Map action results to an exit code (see the CLI exit-code contract)."""
    for result in results:
        status = result.get("status")
        if status == "error" or result.get("error_kind") in _BAD_RESULT_STATUSES:
            return EXIT_DRIFT
        if acting and status in _BAD_RESULT_STATUSES:
            return EXIT_DRIFT
    return EXIT_OK


def emit(args, payload) -> None:
    if getattr(args, "json", False):
        print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    else:
        render_results(payload)


def render_results(payload) -> None:
    results = payload if isinstance(payload, list) else [payload]
    for result in results:
        status = result.get("status", "")
        name = result.get("repo") or result.get("installed_id") or ""
        reason = (
            result.get("reason")
            or result.get("skipped")
            or result.get("error")
            or result.get("stderr")
            or ""
        )
        line = f"{status:16} {name}"
        if reason:
            line += f": {reason}"
        print(line.rstrip())
        for command in result.get("commands", []) or []:
            print(f"  {command}")
        if result.get("compare_url"):
            print(f"  compare: {result['compare_url']}")


def fail(args, exc: BaseException, code: int, *, message: str | None = None) -> int:
    text = message or str(exc) or type(exc).__name__
    if getattr(args, "json", False):
        print(
            json.dumps(
                {"status": "error", "error": text, "exit_code": code},
                ensure_ascii=False,
            )
        )
    else:
        print(f"error: {text}", file=sys.stderr)
    return code

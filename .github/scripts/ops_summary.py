#!/usr/bin/env python3

# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Create compact per-backend records and one GitHub Actions Markdown table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

COUNT_FIELDS = ("passed", "failed", "skipped", "not_found", "error", "timeout")
TABLE_FIELDS = (
    "vendor",
    "backend",
    "device",
    "driver",
    "runtime",
    "runtime_version",
    "flagtree",
    "flagtree_version",
    "ops",
    "accuracy",
    "performance",
    "duration",
    "result",
)
STATUS_LABELS = {
    "success": "✅ Passed",
    "failure": "❌ Failed",
    "timed_out": "⏱️ Timed out",
    "skipped": "⏭️ Skipped",
    "cancelled": "⏹️ Cancelled",
    "no_result": "❔ No result",
}


def _text(value: Any, default: str = "—") -> str:
    """Return a single-line display value without turning false values empty."""
    if value is None:
        return default
    text = str(value).strip()
    return text or default


def _counts(value: Any) -> dict[str, int]:
    """Normalize a summary count mapping to the displayed categories."""
    if not isinstance(value, dict):
        return dict.fromkeys(COUNT_FIELDS, 0)
    result = {}
    for field in COUNT_FIELDS:
        try:
            number = int(value.get(field, 0) or 0)
        except (TypeError, ValueError):
            number = 0
        result[field] = max(number, 0)
    return result


def _format_counts(value: Any) -> str:
    """Format counts in the documented table order."""
    counts = _counts(value)
    if not isinstance(value, dict):
        return "—"
    return "/".join(str(counts[field]) for field in COUNT_FIELDS)


def _read_summary(path: Path) -> dict[str, Any]:
    """Read a scheduler summary, treating missing or malformed files as absent."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def make_record(
    *,
    summary_path: Path,
    repository: str,
    backend: str,
    configured_vendor: str,
    job_status: str,
    gpu_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the JSON record consumed by the aggregate summary job."""
    summary = _read_summary(summary_path)
    env = summary.get("env") if isinstance(summary.get("env"), dict) else {}
    gpu_metadata = gpu_metadata if isinstance(gpu_metadata, dict) else {}

    def metadata(name: str) -> Any:
        return env.get(name) or gpu_metadata.get(name)

    flagtree_version = env.get("flagtree")
    flagtree_name = env.get("flagtree_name")
    if flagtree_version and not flagtree_name:
        flagtree_name = "flagtree"

    return {
        "repository": _text(repository),
        "vendor": _text(metadata("vendor"), _text(configured_vendor)),
        "backend": _text(backend),
        "device": _text(metadata("device")),
        "driver": _text(metadata("driver")),
        "runtime": _text(metadata("runtime")),
        "runtime_version": _text(metadata("runtime_version")),
        "flagtree": _text(flagtree_name),
        "flagtree_version": _text(flagtree_version),
        "ops": _text(summary.get("total_ops")),
        "accuracy": _format_counts(summary.get("accuracy_counts")),
        "performance": _format_counts(summary.get("performance_counts")),
        "duration": _text(summary.get("total_duration")),
        "result": STATUS_LABELS.get(job_status, STATUS_LABELS["no_result"]),
    }


def write_record(record: dict[str, Any], output: Path) -> None:
    """Atomically write one JSON record for artifact upload."""
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(output)


def _escape_cell(value: Any) -> str:
    """Escape values for a Markdown table cell."""
    return (
        _text(value)
        .replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("\r", " ")
        .replace("\n", "<br>")
    )


def _missing_record(*, repository: str, backend: str, vendor: str) -> dict[str, Any]:
    return {
        "repository": repository,
        "vendor": _text(vendor),
        "backend": _text(backend),
    }


def _load_records(records_dir: Path) -> dict[str, dict[str, Any]]:
    records = {}
    if not records_dir.is_dir():
        return records
    for path in sorted(records_dir.rglob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError):
            continue
        if isinstance(data, dict) and data.get("backend"):
            records[str(data["backend"])] = data
    return records


def render_markdown(
    *,
    repository: str,
    records_dir: Path,
    expected_matrix: dict[str, Any],
    library_name: str,
    job_results: dict[str, str | None],
) -> str:
    """Render one repository heading and one compact horizontal table."""
    records = _load_records(records_dir)
    expected = expected_matrix.get("include", [])
    if not isinstance(expected, list):
        expected = []

    rows = []
    seen = set()
    for item in expected:
        if not isinstance(item, dict):
            continue
        backend = str(item.get("name") or "").strip()
        if not backend:
            continue
        seen.add(backend)
        rows.append(
            records.get(backend)
            or _missing_record(
                repository=repository,
                backend=backend,
                vendor=str(item.get("vendor") or ""),
            )
        )
    rows.extend(record for backend, record in records.items() if backend not in seen)

    lines = [
        f"# {_escape_cell(repository)}",
        "",
        "> `accuracy` / `performance` format: "
        "`passed / failed / skipped / not_found / error / timeout`.",
        "> `result` is the GitHub Actions backend job conclusion.",
        "> `—` means that the field is unavailable.",
        "",
        "| " + " | ".join(TABLE_FIELDS) + " |",
        "| "
        + " | ".join("---:" if field == "ops" else "---" for field in TABLE_FIELDS)
        + " |",
    ]
    for record in rows:
        conclusion = job_results.get(f"{library_name} ({record['backend']})")
        result = (
            STATUS_LABELS.get(conclusion, _text(conclusion))
            if conclusion
            else record.get("result", STATUS_LABELS["no_result"])
        )
        record = record | {"result": result}
        lines.append(
            "| "
            + " | ".join(_escape_cell(record.get(field)) for field in TABLE_FIELDS)
            + " |"
        )
    return "\n".join(lines) + "\n"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    record = commands.add_parser("record")
    record.add_argument("--summary", type=Path, required=True)
    record.add_argument("--output", type=Path, required=True)
    record.add_argument("--repository", required=True)
    record.add_argument("--backend", required=True)
    record.add_argument("--configured-vendor", default="")
    record.add_argument("--job-status", default="")

    render = commands.add_parser("render")
    render.add_argument("--records-dir", type=Path, required=True)
    render.add_argument("--repository", required=True)
    render.add_argument("--expected-matrix", required=True)
    render.add_argument("--library-name", required=True)
    render.add_argument("--job-results", type=json.loads, default="{}")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "record":
        record = make_record(
            summary_path=args.summary,
            repository=args.repository,
            backend=args.backend,
            configured_vendor=args.configured_vendor,
            job_status=args.job_status,
        )
        write_record(record, args.output)
        return 0

    try:
        expected = json.loads(args.expected_matrix)
    except (TypeError, ValueError):
        expected = {"include": []}
    if not isinstance(expected, dict):
        expected = {"include": []}
    print(
        render_markdown(
            repository=args.repository,
            records_dir=args.records_dir,
            expected_matrix=expected,
            library_name=args.library_name,
            job_results=args.job_results,
        ),
        end="",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

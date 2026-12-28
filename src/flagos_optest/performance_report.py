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

"""Pure benchmark report parsing, shared by the scheduler and host tests."""

import json
from typing import Any, cast

if __package__:
    from .consts import DTYPE_MAP
else:
    from consts import DTYPE_MAP  # type: ignore[no-redef]


def _case_record(result, default=None):
    """Extract latency and speedup measurements from a benchmark result.

    Two speedup ratios may be present per shape:
      - "speedup": the benchmark ratio, with optional native baseline metadata
      - "compared_speedup": the vs-baseline ratio (from --base-data, if matched)
    Both are preserved independently in the record when available.
    """
    record = {
        "base": result.get("latency_base", default),
        "gems": result.get("latency", default),
        "speedup": result.get("speedup", default),
    }
    for field in (
        "compared_speedup",
        "base_raw_speedup",
        "base_data_source",
        "base_shape_key",
        "base_latency_ms",
        "base_scaling_factor",
        "base_miss_reason",
        "equivalent_baseline",
        "performance_gate",
        "timing_mode",
        "timing_reason",
        "benchmark_config",
    ):
        if result.get(field) is not None:
            record[field] = result[field]
    return record


def parse_perf_data(op, result_file):
    raw_data = {}
    try:
        with result_file.open("r") as f:
            raw_data = json.load(f)
    except (json.JSONDecodeError, ValueError):
        return {
            "status": "Error",
            "reason": f"Invalid JSON in {result_file}",
        }

    data = raw_data.get(op, {})
    if not data:
        return {"status": "NotFound"}

    result = data.get("result", "NotFound")
    if result in ["failed", "skipped"]:
        return {
            "status": result.title(),
            "reason": data.get("reason", "Unknown"),
            "test_case": data.get("test_case", "Unknown"),
        }

    bench_res: dict[str, dict[str, Any]] = {}
    records = data.get("details", [])
    if not any(item.get("native_baseline_skip_reason") for item in records):
        for item in records:
            dtype = DTYPE_MAP.get(item["dtype"], item["dtype"])
            details: dict[str, dict[str, Any]] = {}
            total = 0.0
            compared_total = 0.0
            count = 0
            compared_count = 0
            for res in item.get("result", []):
                shape = str(res.get("shape_detail", "Unknown")).replace(" ", "")
                details.setdefault(shape, {})
                record = _case_record(res, default=0.0)
                details[shape].update(record)
                # A shape with no usable on-machine reference carries
                # speedup=None, which is a normal benchmark outcome, not an
                # error. Skip it on both sides of the mean, exactly as the
                # native_baseline_skip_reason branch below does: counting it in
                # the denominator understates the average, and adding it to the
                # total raised TypeError, which the scheduler turned into a
                # failed operator.
                speedup = record["speedup"]
                if isinstance(speedup, (int, float)):
                    count += 1
                    total += speedup
                compared_speedup = record.get("compared_speedup")
                if isinstance(compared_speedup, (int, float)):
                    compared_count += 1
                    compared_total += compared_speedup

            if details:
                dtype_result = {
                    "result": "OK",
                    "details": details,
                    "speedup": total / count if count else None,
                }
                if compared_count > 0:
                    dtype_result["compared_speedup"] = compared_total / compared_count
                bench_res[dtype] = dtype_result
            else:
                bench_res[dtype] = {
                    "result": "Unknown",
                    "details": {},
                    "speedup": 0,
                }

        return {
            "status": result.title(),
            "data": bench_res,
            "test_case": data.get("test_case", "Unknown"),
        }

    native_baseline_skip_reasons: list[str] = []
    speedup_totals: dict[str, float] = {}
    speedup_counts: dict[str, int] = {}
    compared_speedup_totals: dict[str, float] = {}
    compared_speedup_counts: dict[str, int] = {}

    for item in records:
        dtype = DTYPE_MAP.get(item["dtype"], item["dtype"])
        skip_reason = item.get("native_baseline_skip_reason")
        if skip_reason and skip_reason not in native_baseline_skip_reasons:
            native_baseline_skip_reasons.append(skip_reason)
        dtype_result = bench_res.setdefault(
            dtype,
            {
                "result": "Unknown",
                "details": {},
                "speedup": None,
            },
        )
        dtype_details = cast(dict[str, Any], dtype_result["details"])
        for res in item.get("result", []):
            shape = str(res.get("shape_detail", "Unknown")).replace(" ", "")
            dtype_details.setdefault(shape, {})
            record = _case_record(res)
            dtype_details[shape].update(record)
            speedup = record["speedup"]
            if isinstance(speedup, (int, float)):
                speedup_counts[dtype] = speedup_counts.get(dtype, 0) + 1
                speedup_totals[dtype] = speedup_totals.get(dtype, 0.0) + speedup
            compared_speedup = record.get("compared_speedup")
            if isinstance(compared_speedup, (int, float)):
                compared_speedup_counts[dtype] = (
                    compared_speedup_counts.get(dtype, 0) + 1
                )
                compared_speedup_totals[dtype] = (
                    compared_speedup_totals.get(dtype, 0.0) + compared_speedup
                )

        if dtype_details:
            dtype_result["result"] = "OK"

    for dtype, dtype_result in bench_res.items():
        count = speedup_counts.get(dtype, 0)
        dtype_result["speedup"] = (
            speedup_totals.get(dtype, 0.0) / count if count else None
        )
        compared_count = compared_speedup_counts.get(dtype, 0)
        if compared_count > 0:
            dtype_result["compared_speedup"] = (
                compared_speedup_totals.get(dtype, 0.0) / compared_count
            )

    parsed_result = {
        "status": result.title(),
        "data": bench_res,
        "test_case": data.get("test_case", "Unknown"),
    }
    # Entering this parser branch requires at least one truthy skip reason.
    if native_baseline_skip_reasons:  # pragma: no branch
        parsed_result["native_baseline_skip_reason"] = "; ".join(
            native_baseline_skip_reasons
        )
    return parsed_result

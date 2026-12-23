# Copyright 2026 FlagOS Contributors

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "ops_summary", ROOT / ".github/scripts/ops_summary.py"
)
ops_summary = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(ops_summary)


def _summary(path, *, valid=True, counts=None):
    if not valid:
        path.write_text("not json", encoding="utf-8")
        return
    counts = counts or {key: 0 for key in ops_summary.COUNT_FIELDS}
    path.write_text(
        json.dumps(
            {
                "total_ops": 3,
                "total_duration": "0:01:02",
                "env": {
                    "vendor": "nvidia",
                    "device": "H800",
                    "driver": "610.57.04",
                    "runtime": "CUDA",
                    "runtime_version": "13.3.0",
                    "flagtree_name": "flagtree-nvidia",
                    "flagtree": "0.7.1",
                },
                "accuracy_counts": counts,
                "performance_counts": counts,
            }
        ),
        encoding="utf-8",
    )


def test_counts_and_text_normalization():
    assert ops_summary._text(None) == "—"
    assert ops_summary._text(0) == "0"
    assert ops_summary._text("  x ") == "x"
    assert ops_summary._text("") == "—"
    assert ops_summary._counts(None) == dict.fromkeys(ops_summary.COUNT_FIELDS, 0)
    assert ops_summary._counts({"passed": "2", "failed": "bad"}) == {
        "passed": 2,
        "failed": 0,
        "skipped": 0,
        "error": 0,
        "timeout": 0,
    }
    assert ops_summary._format_counts(None) == "—"
    assert ops_summary._format_counts({"passed": 1}) == "1/0/0/0/0"
    assert (
        ops_summary.classify_status(
            summary_valid=True,
            job_status="success",
            test_outcome="success",
            accuracy={key: 0 for key in ops_summary.COUNT_FIELDS},
            performance={key: 0 for key in ops_summary.COUNT_FIELDS},
        )
        == "skipped"
    )


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        (
            {
                "summary_valid": True,
                "job_status": "cancelled",
                "test_outcome": "success",
            },
            "cancelled",
        ),
        (
            {
                "summary_valid": True,
                "job_status": "success",
                "test_outcome": "cancelled",
            },
            "cancelled",
        ),
        (
            {
                "summary_valid": False,
                "job_status": "failure",
                "test_outcome": "failure",
            },
            "error",
        ),
        (
            {
                "summary_valid": False,
                "job_status": "timed_out",
                "test_outcome": "cancelled",
            },
            "cancelled",
        ),
        (
            {
                "summary_valid": False,
                "job_status": "success",
                "test_outcome": "timed_out",
            },
            "error",
        ),
        (
            {
                "summary_valid": False,
                "job_status": "success",
                "test_outcome": "success",
            },
            "no_result",
        ),
        (
            {"summary_valid": True, "job_status": "success", "test_outcome": "failure"},
            "failed",
        ),
        (
            {
                "summary_valid": True,
                "job_status": "success",
                "test_outcome": "success",
                "accuracy": {"passed": 1, "skipped": 1},
                "performance": {},
            },
            "partial",
        ),
        (
            {
                "summary_valid": True,
                "job_status": "success",
                "test_outcome": "success",
                "accuracy": {"passed": 1},
                "performance": {},
            },
            "passed",
        ),
        (
            {
                "summary_valid": True,
                "job_status": "success",
                "test_outcome": "success",
                "accuracy": {"skipped": 1},
                "performance": {},
            },
            "skipped",
        ),
    ],
)
def test_classify_status(kwargs, expected):
    accuracy = {key: 0 for key in ops_summary.COUNT_FIELDS}
    performance = {key: 0 for key in ops_summary.COUNT_FIELDS}
    accuracy.update(kwargs.pop("accuracy", {}))
    performance.update(kwargs.pop("performance", {}))
    assert (
        ops_summary.classify_status(
            accuracy=accuracy, performance=performance, **kwargs
        )
        == expected
    )


def test_make_record_and_fallbacks(tmp_path):
    summary = tmp_path / "summary.json"
    _summary(summary, counts={"passed": 2, "failed": 1})
    record = ops_summary.make_record(
        summary_path=summary,
        repository="flagos-ai/FlagGems",
        backend="H800",
        configured_vendor="Nvidia",
        job_status="success",
        test_outcome="success",
    )
    assert record["device"] == "H800"
    assert record["flagtree"] == "flagtree-nvidia"
    assert record["accuracy"] == "2/1/0/0/0"
    assert record["result"] == "❌ Failed"

    missing = ops_summary.make_record(
        summary_path=tmp_path / "missing.json",
        repository="repo",
        backend="C550",
        configured_vendor="Metax",
        job_status="cancelled",
        test_outcome="cancelled",
    )
    assert missing["result"] == "⏹️ Cancelled"
    failed_missing = ops_summary.make_record(
        summary_path=tmp_path / "missing-failed.json",
        repository="repo",
        backend="TX8110",
        configured_vendor="TsingMicro",
        job_status="failure",
        test_outcome="failure",
    )
    assert failed_missing["result"] == "❌ Error"
    failed_with_gpu_metadata = ops_summary.make_record(
        summary_path=tmp_path / "missing-gpu.json",
        repository="repo",
        backend="TX8110",
        configured_vendor="TsingMicro",
        job_status="failure",
        test_outcome="failure",
        gpu_metadata={
            "vendor": "tsingmicro",
            "device": "TX8110",
            "driver": "5.6.3",
            "runtime": "torch",
            "runtime_version": "2.3.0",
        },
    )
    assert failed_with_gpu_metadata["device"] == "TX8110"
    assert failed_with_gpu_metadata["driver"] == "5.6.3"
    malformed = tmp_path / "bad.json"
    _summary(malformed, valid=False)
    no_result = ops_summary.make_record(
        summary_path=malformed,
        repository="repo",
        backend="C550",
        configured_vendor="Metax",
        job_status="success",
        test_outcome="success",
    )
    assert no_result["result"] == "❔ No result"
    _summary(summary, counts={"passed": 1})
    data = json.loads(summary.read_text(encoding="utf-8"))
    data["env"].pop("flagtree_name")
    summary.write_text(json.dumps(data), encoding="utf-8")
    fallback = ops_summary.make_record(
        summary_path=summary,
        repository="repo",
        backend="H800",
        configured_vendor="Nvidia",
        job_status="success",
        test_outcome="success",
    )
    assert fallback["flagtree"] == "flagtree"
    summary.write_text("[]", encoding="utf-8")
    invalid_root = ops_summary.make_record(
        summary_path=summary,
        repository="repo",
        backend="H800",
        configured_vendor="Nvidia",
        job_status="success",
        test_outcome="success",
    )
    assert invalid_root["result"] == "❔ No result"


def test_write_and_render_markdown(tmp_path):
    summary = tmp_path / "summary.json"
    _summary(summary, counts={"passed": 3})
    record = ops_summary.make_record(
        summary_path=summary,
        repository="repo",
        backend="H800",
        configured_vendor="Nvidia",
        job_status="success",
        test_outcome="success",
    )
    records = tmp_path / "records"
    ops_summary.write_record(record, records / "h800.json")
    nested_record = records / "nested" / "mtt.json"
    ops_summary.write_record(record | {"backend": "MTT-S5000"}, nested_record)
    (records / "invalid.json").write_text("{", encoding="utf-8")
    text = ops_summary.render_markdown(
        repository="flagos-ai/Flag|Gems",
        records_dir=records,
        expected_matrix={
            "include": [
                {"name": "H800", "vendor": "Nvidia"},
                {"name": "C550", "vendor": "Metax"},
                {"name": ""},
                "invalid item",
            ]
        },
        job_result="failure",
    )
    assert "# flagos-ai/Flag\\|Gems" in text
    assert "| vendor | backend | device |" in text
    assert "| nvidia | H800 | H800 |" in text
    assert "| Metax | C550 | — |" in text
    assert ops_summary.render_markdown(
        repository="repo",
        records_dir=tmp_path / "absent",
        expected_matrix={"include": "invalid"},
        job_result="success",
    ).endswith("\n")
    assert ops_summary.render_markdown(
        repository="repo",
        records_dir=tmp_path / "absent",
        expected_matrix={"include": [{}]},
        job_result="success",
    ).endswith("\n")


def test_cli_record_and_render(tmp_path, capsys):
    summary = tmp_path / "summary.json"
    _summary(summary, counts={"passed": 1})
    output = tmp_path / "record.json"
    assert (
        ops_summary.main(
            [
                "record",
                "--summary",
                str(summary),
                "--output",
                str(output),
                "--repository",
                "repo",
                "--backend",
                "H800",
                "--configured-vendor",
                "Nvidia",
                "--job-status",
                "success",
                "--test-outcome",
                "success",
            ]
        )
        == 0
    )
    assert json.loads(output.read_text(encoding="utf-8"))["result"] == "✅ Passed"
    assert (
        ops_summary.main(
            [
                "render",
                "--records-dir",
                str(tmp_path),
                "--repository",
                "repo",
                "--expected-matrix",
                "bad-json",
                "--job-result",
                "cancelled",
            ]
        )
        == 0
    )
    assert "# repo" in capsys.readouterr().out
    assert (
        ops_summary.main(
            [
                "render",
                "--records-dir",
                str(tmp_path),
                "--repository",
                "repo",
                "--expected-matrix",
                "[]",
                "--job-result",
                "success",
            ]
        )
        == 0
    )

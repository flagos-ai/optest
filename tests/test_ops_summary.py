# Copyright 2026 FlagOS Contributors

import importlib.util
import json
from pathlib import Path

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
        "not_found": 0,
        "error": 0,
        "timeout": 0,
    }
    assert ops_summary._format_counts(None) == "—"
    assert ops_summary._format_counts({"passed": 1}) == "1/0/0/0/0/0"


def test_make_record_and_fallbacks(tmp_path):
    summary = tmp_path / "summary.json"
    _summary(summary, counts={"passed": 2, "failed": 1})
    record = ops_summary.make_record(
        summary_path=summary,
        repository="flagos-ai/FlagGems",
        backend="H800",
        configured_vendor="Nvidia",
        job_status="success",
    )
    assert record["device"] == "H800"
    assert record["flagtree"] == "flagtree-nvidia"
    assert record["accuracy"] == "2/1/0/0/0/0"
    assert record["result"] == "✅ Passed"

    missing = ops_summary.make_record(
        summary_path=tmp_path / "missing.json",
        repository="repo",
        backend="C550",
        configured_vendor="Metax",
        job_status="cancelled",
    )
    assert missing["result"] == "⏹️ Cancelled"
    failed_missing = ops_summary.make_record(
        summary_path=tmp_path / "missing-failed.json",
        repository="repo",
        backend="TX8110",
        configured_vendor="TsingMicro",
        job_status="failure",
    )
    assert failed_missing["result"] == "❌ Failed"
    failed_with_gpu_metadata = ops_summary.make_record(
        summary_path=tmp_path / "missing-gpu.json",
        repository="repo",
        backend="TX8110",
        configured_vendor="TsingMicro",
        job_status="failure",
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
    )
    assert no_result["result"] == "✅ Passed"
    assert no_result["accuracy"] == "—"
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
    )
    assert fallback["flagtree"] == "flagtree"
    summary.write_text("[]", encoding="utf-8")
    invalid_root = ops_summary.make_record(
        summary_path=summary,
        repository="repo",
        backend="H800",
        configured_vendor="Nvidia",
        job_status="success",
    )
    assert invalid_root["ops"] == "—"


def test_write_and_render_markdown(tmp_path):
    summary = tmp_path / "summary.json"
    _summary(summary, counts={"passed": 3})
    record = ops_summary.make_record(
        summary_path=summary,
        repository="repo",
        backend="H800",
        configured_vendor="Nvidia",
        job_status="success",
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
        library_name="FlagGems",
        job_results={
            "FlagGems (H800)": "failure",
            "FlagGems (C550)": "timed_out",
            "FlagGems (MTT-S5000)": None,
        },
    )
    assert "# flagos-ai/Flag\\|Gems" in text
    assert "| vendor | backend | driver |" in text
    assert "| device |" not in text
    assert "| nvidia | H800 | 610.57.04 |" in text
    rows = {
        line.split(" | ")[1]: line
        for line in text.splitlines()
        if line.startswith("| ")
    }
    assert rows["H800"].endswith("| ❌ Failed |")
    assert rows["C550"].endswith("| ⏱️ Timed out |")
    assert rows["MTT-S5000"].endswith("| ✅ Passed |")
    assert "passed / failed / skipped / not_found / error / timeout" in text
    assert ops_summary.render_markdown(
        repository="repo",
        records_dir=tmp_path / "absent",
        expected_matrix={"include": "invalid"},
        library_name="FlagGems",
        job_results={},
    ).endswith("\n")
    assert ops_summary.render_markdown(
        repository="repo",
        records_dir=tmp_path / "absent",
        expected_matrix={"include": [{}]},
        library_name="FlagGems",
        job_results={},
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
                "--library-name",
                "FlagGems",
                "--job-results",
                '{"FlagGems (H800)":"cancelled"}',
            ]
        )
        == 0
    )
    assert "| ⏹️ Cancelled |" in capsys.readouterr().out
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
                "--library-name",
                "FlagGems",
            ]
        )
        == 0
    )


def test_render_replays_backend_job_and_scheduler_results(tmp_path):
    summary = tmp_path / "summary.json"
    _summary(summary)
    data = json.loads(summary.read_text(encoding="utf-8"))
    data.update(
        total_ops=249,
        total_duration="2:14:03",
        accuracy_counts={
            "passed": 189,
            "failed": 14,
            "skipped": 36,
            "not_found": 9,
            "error": 1,
        },
        performance_counts={
            "passed": 169,
            "failed": 10,
            "skipped": 48,
            "not_found": 20,
            "timeout": 2,
        },
    )
    summary.write_text(json.dumps(data), encoding="utf-8")
    records = tmp_path / "records"
    ops_summary.write_record(
        ops_summary.make_record(
            summary_path=summary,
            repository="flagos-ai/FlagGems-vllm",
            backend="C550",
            configured_vendor="metax",
            job_status="success",
        ),
        records / "c550.json",
    )
    text = ops_summary.render_markdown(
        repository="flagos-ai/FlagGems-vllm",
        records_dir=records,
        expected_matrix={
            "include": [{"name": "C550"}, {"name": "910B"}, {"name": "H800"}]
        },
        library_name="FlagGems-vllm",
        job_results={
            "FlagGems-vllm (C550)": "success",
            "FlagGems-vllm (910B)": "failure",
        },
    )
    assert "| 249 | 189/14/36/9/1/0 | 169/10/48/20/0/2 | 2:14:03 | ✅ Passed |" in text
    assert "| 910B | — | — | — | — | — | — | — | — | — | ❌ Failed |" in text
    assert "| H800 | — | — | — | — | — | — | — | — | — | ❔ No result |" in text

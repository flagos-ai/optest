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

import json
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

from flagos_optest import run_tests
from flagos_optest.result_details import hydrate_operator_details


@pytest.fixture
def native(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    inventory = tmp_path / "build/nvidia/conf/operators.yaml"
    inventory.parent.mkdir(parents=True)
    inventory.write_text(
        "ops:\n- {id: add, stages: [{stable: appoint}]}\n"
        "- {id: identity, stages: [{stable: appoint}]}\n"
        "- {id: extra, stages: []}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(run_tests, "CFG", types.SimpleNamespace())
    monkeypatch.setattr(run_tests, "OPTS", None)
    monkeypatch.setattr(run_tests, "ROOT", tmp_path)
    monkeypatch.setattr(run_tests, "ENV_INFO", {"torch": {"device_count": 2}})
    monkeypatch.setattr(run_tests, "_probe_torch", mock.Mock())
    monkeypatch.setattr(
        run_tests, "_probe_flagtree_distribution", mock.Mock(return_value=None)
    )
    monkeypatch.setattr(run_tests, "check_shared_memory", mock.Mock())
    monkeypatch.setattr(run_tests.signal, "signal", mock.Mock())
    process = mock.Mock()
    monkeypatch.setattr(run_tests.subprocess, "run", process)
    return process


def invoke(*args):
    with (
        mock.patch.object(
            sys,
            "argv",
            ["flagos-optest", "--runner", "flagdnn", "--output-dir", "out", *args],
        ),
        pytest.raises(SystemExit) as stopped,
    ):
        run_tests.main()
    return stopped.value.code


def report(entries, rc=0):
    def run(command, check):
        for entry in entries.values():
            for suite in ("accuracy", "performance"):
                if path := entry[suite].get("data_file"):
                    detail = Path("out") / path
                    detail.parent.mkdir(parents=True, exist_ok=True)
                    detail.write_text("{}")
        Path("out/summary.json").write_text(
            json.dumps(
                {
                    "env": {"flag_dnn": {"version": "1"}},
                    "result": entries,
                }
            ),
            encoding="utf-8",
        )
        return types.SimpleNamespace(returncode=rc)

    return run


def record(op):
    return {
        "accuracy": {
            "status": "Passed",
            "passed": 1,
            "details": {},
            "data_file": f"{op}/accuracy_result.json",
        },
        "performance": {
            "status": "Passed",
            "exit_code": 0,
            "data_file": f"{op}/performance_result.json",
            "data": {
                "fp32": {"details": {"case": {"base": 2, "gems": 1, "speedup": 2}}}
            },
        },
    }


def test_appointed_suite_uses_native_scheduler_and_compact_reports(native):
    native.side_effect = report({op: record(op) for op in ("add", "identity")})
    assert (
        invoke("--stages", "all", "--gpus", "all", "--dump-output", "--timeout", "3600")
        == 0
    )
    cmd = native.call_args.args[0]
    assert cmd[1:5] == ["tools/run_tests.py", "--optest", "--platform", "nvidia"]
    assert cmd[cmd.index("--gpus") + 1] == "0,1"
    assert cmd[cmd.index("--timeout") + 1] == "3600"
    assert "--appoint" in cmd and "--ops" not in cmd and "--dump-output" in cmd
    summary = json.loads(Path("out/summary.json").read_text())
    assert summary["total_ops"] == 2
    assert summary["env"]["flag_dnn"]["library_name"] == "FlagDNN"
    assert summary["accuracy_counts"]["passed"] == 2
    item = summary["result"]["add"]
    assert item["accuracy"]["errors"] == 0
    assert item["accuracy"]["details_mode"] == "external"
    assert item["performance"]["data"]["fp32"] == {
        "base": 2,
        "gems": 1,
        "shape_count": 1,
    }


@pytest.mark.parametrize(
    "platform,device",
    [
        ("nvidia", "cuda"),
        ("hygon", "cuda"),
        ("iluvatar", "cuda"),
        ("thead", "cuda"),
        ("ascend", "npu"),
        ("mthreads", "musa"),
    ],
)
def test_native_platform_and_visible_devices(native, monkeypatch, platform, device):
    if platform != "nvidia":
        Path("build/nvidia").rename(f"build/{platform}")
    native.side_effect = report({op: record(op) for op in ("add", "identity")})
    run_tests._probe_flagtree_distribution.return_value = (
        f"flagtree-{platform}",
        "0.7",
    )
    api = types.SimpleNamespace(device_count=lambda: 3)
    torch = types.SimpleNamespace(**{device: api})
    modules = {"torch": torch, f"torch_{device}": object()}
    importer = mock.Mock(side_effect=modules.__getitem__)
    monkeypatch.setattr(run_tests.importlib, "import_module", importer)
    assert invoke("--flagdnn-platform", platform, "--gpus", "all") == 0
    assert json.loads(Path("out/summary.json").read_text())["env"]["flagtree"] == "0.7"
    command = native.call_args.args[0]
    assert command[command.index("--platform") + 1] == platform
    assert command[command.index("--build-dir") + 1] == f"build/{platform}"
    assert command[command.index("--gpus") + 1] == "0,1"
    if device != "cuda":
        importer.assert_any_call(f"torch_{device}")


def test_explicit_selection_keeps_skips_and_native_failure(native):
    entry = record("extra")
    entry["performance"].update(status="Skipped", data={})
    native.side_effect = report({"extra": entry}, rc=7)
    assert invoke("--ops", "extra,add", "--exclude-ops", "add") == 7
    cmd = native.call_args.args[0]
    assert cmd[cmd.index("--ops") + 1] == "extra"
    assert "--appoint" not in cmd and "--dump-output" not in cmd
    perf = json.loads(Path("out/summary.json").read_text())["result"]["extra"][
        "performance"
    ]
    assert perf["status"] == "Skipped" and perf["reason"]


def test_native_timeout_and_bad_measurements(native):
    bad = record("add")
    bad["performance"]["data"]["fp32"]["details"]["case"]["gems"] = 0
    timeout = {"status": "Timeout", "exit_code": -100}
    native.side_effect = report(
        {
            "add": bad,
            "identity": {"accuracy": timeout, "performance": {**timeout, "data": {}}},
        }
    )
    assert invoke() == 1
    results = json.loads(Path("out/summary.json").read_text())["result"]
    assert results["add"]["performance"]["status"] == "Error"
    assert results["identity"]["performance"]["status"] == "Timeout"


@pytest.mark.parametrize(
    "args",
    [
        ("--quick",),
        ("--base-data", "other.json"),
        ("--speedup-source", "nv_baseline"),
        ("--ops", "unknown"),
    ],
)
def test_rejects_incompatible_options_before_launch(native, args):
    assert invoke(*args) == 2
    native.assert_not_called()


def test_missing_details_cannot_succeed(native):
    def missing_file(command, check):
        process = report({"add": record("add")})(command, check)
        Path("out/add/performance_result.json").unlink()
        return process

    native.side_effect = missing_file
    assert invoke("--ops", "add") == 2


def test_missing_and_incomplete_reports_cannot_succeed(native):
    Path("out").mkdir()
    Path("out/summary.json").write_text('{"result": {}}')
    native.return_value.returncode = 0
    assert invoke() == 1
    assert not Path("out/summary.json").exists()
    native.side_effect = report({"add": record("add")})
    assert invoke() == 1
    entry = record("add")
    entry["performance"]["data_file"] = "add/performance_result.log"
    native.side_effect = report({"add": entry})
    assert invoke("--ops", "add") == 2


def test_hydration_preserves_native_baseline_and_gate(tmp_path):
    metadata = {
        "equivalent_baseline": {"equivalent_time_us": 6.0},
        "performance_gate": {"enabled": True, "passed": True},
        "timing_mode": "hip_graph",
        "timing_reason": "capture",
        "benchmark_config": {"iterations": 100},
    }
    row = {
        "shape_detail": "add_bf16",
        "latency_base": 0.006,
        "latency": 0.004,
        "speedup": 1.5,
        **metadata,
    }
    path = tmp_path / "add/performance_result.json"
    path.parent.mkdir()
    path.write_text(
        json.dumps(
            {
                "add": {
                    "result": "passed",
                    "details": [{"dtype": "torch.bfloat16", "result": [row]}],
                }
            }
        )
    )
    entry = record("add")
    entry["performance"]["details_mode"] = "external"
    assert not hydrate_operator_details(tmp_path, "add", entry)
    case = entry["performance"]["data"]["bf16"]["details"]["add_bf16"]
    assert case == {"base": 0.006, "gems": 0.004, "speedup": 1.5, **metadata}

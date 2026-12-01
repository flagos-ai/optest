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


import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


@pytest.mark.parametrize(
    "empty_report", [False, True], ids=["missing-report", "no-kernels"]
)
@pytest.mark.parametrize("is_inplace", [False, True], ids=["out-of-place", "in-place"])
def test_ncu_retry_keeps_input_setup_outside_capture(
    monkeypatch, tmp_path, empty_report, is_inplace
):
    src = Path(__file__).resolve().parents[1] / "src"
    monkeypatch.syspath_prepend(str(src))
    samples = []
    capturing = False

    def range_push(name):
        nonlocal capturing
        assert name == "kiro_target" and not capturing
        capturing = True

    def range_pop():
        nonlocal capturing
        assert capturing
        capturing = False

    torch = ModuleType("torch")
    torch.float32 = object()
    torch.cuda = SimpleNamespace(
        synchronize=lambda: None,
        nvtx=SimpleNamespace(range_push=range_push, range_pop=range_pop),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "triton", ModuleType("triton"))

    def op(value):
        if capturing:
            samples.append(value[0])
        if is_inplace:
            value[0] += 1

    def build_inputs(binding, dtype, device):
        assert not capturing
        return ([7],), {}

    operator = ModuleType("ncu_retry_operator")
    operator.native = lambda: op
    operator.build_inputs = build_inputs
    monkeypatch.setitem(sys.modules, operator.__name__, operator)

    spec = importlib.util.spec_from_file_location(
        "nv_baseline._retry_test_collector",
        src / "nv_baseline/collect_baseline_nvidia.py",
    )
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)

    attempts = []

    def run_ncu(command, **_):
        if "--import" in command:
            return subprocess.CompletedProcess(command, 0, stdout="Kernel Name\n")
        script_path = Path(command[-1])
        exec(compile(script_path.read_text(), str(script_path), "exec"), {})
        attempts.append(samples.copy())
        samples.clear()
        if empty_report:
            Path(command[command.index("--export") + 1] + ".ncu-rep").touch()
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(collector, "run_with_cleanup", run_ncu)
    profile_script = collector._build_profile_script_ops(
        tmp_path, operator.__name__, {}, "torch.float32", warmup=1
    )
    collector.profile_with_ncu(
        "fake", profile_script, [1], "torch.float32", tmp_path, is_inplace=is_inplace
    )

    assert attempts == [[7], [7] * 100]

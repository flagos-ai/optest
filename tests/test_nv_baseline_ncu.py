"""Focused coverage for the NCU profiling arguments and report naming.

Both regressions guarded here silently produced a complete-looking baseline:
every operator kept its measured latency and lost every NCU metric, which the
workflow grades as a mere warning. The module lives in src/nv_baseline, which
is not part of the flagos_optest wheel, so it is loaded by path with torch and
triton stubbed out; nothing here needs a GPU.
"""

import importlib.util
import json
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "src" / "nv_baseline" / "collect_baseline_nvidia.py"


@pytest.fixture(scope="module")
def collector():
    stubs = {
        "torch": types.ModuleType("torch"),
        "triton": types.ModuleType("triton"),
    }
    stubs["torch"].cuda = types.SimpleNamespace()
    spec = importlib.util.spec_from_file_location("_cbn_under_test", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, stubs):
        with mock.patch.object(sys, "path", [str(MODULE_PATH.parent), *sys.path]):
            spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def source():
    return MODULE_PATH.read_text(encoding="utf-8")


class TestProfilerEnableState:
    def test_profiling_is_not_disabled_at_process_start(self, source):
        # --profile-from-start off leaves the profiler disabled until the
        # application calls cudaProfilerStart(). The generated profile script
        # never does, so ncu captured no kernel at all and wrote no report:
        # 16096 "produced no report file" lines and zero completed operators in
        # the 2026-11-25 FlagGems run. An NVTX range only filters; it cannot
        # enable profiling. Re-adding this flag requires adding
        # cudaProfilerStart/Stop to _build_profile_script_ops at the same time.
        assert "--profile-from-start" not in source

    def test_the_nvtx_range_the_filter_expects_is_the_one_the_script_pushes(
        self, collector
    ):
        script = collector._build_profile_script_ops(
            "/ops", "some_op", {"shape": [1]}, "torch.float16", warmup=3
        )
        assert 'torch.cuda.nvtx.range_push("kiro_target")' in script
        assert "torch.cuda.nvtx.range_pop()" in script


class TestNonFiniteBinding:
    """repr(float("inf")) is "inf", which is not a name any script defines."""

    @pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
    def test_a_non_finite_binding_value_compiles(self, collector, value):
        script = collector._build_profile_script_ops(
            "/ops", "dist", [[[16], [16]], {"p": value}], "torch.float16", warmup=3
        )
        compile(script, "<profile script>", "exec")


class TestNcuDiagnosis:
    """Why ncu wrote no report has to survive the 300-character budget."""

    def test_the_warning_is_reported_not_the_connection_banner(self, collector):
        out = (
            "==PROF== Connected to process 68273 "
            + "(/root/.local/share/uv/python/cpython-3.12.13-linux-x86_64-gnu"
            "/bin/python3.12)\n" * 4 + "==PROF== Disconnected from process 68273\n"
            "==WARNING== No kernels were profiled.\n"
        )
        said = collector._ncu_diagnosis(types.SimpleNamespace(stdout=out, stderr=""))
        assert said == "==WARNING== No kernels were profiled."

    def test_repeated_lines_are_reported_once(self, collector):
        said = collector._ncu_diagnosis(
            types.SimpleNamespace(
                stdout="==WARNING== a\n==WARNING== a\n", stderr="==ERROR== b\n"
            )
        )
        assert said == "==WARNING== a ==ERROR== b"

    def test_output_without_a_diagnosis_reports_nothing(self, collector):
        assert not collector._ncu_diagnosis(
            types.SimpleNamespace(stdout="==PROF== Connected\n", stderr="")
        )


class TestJsonDefault:
    """An operator's config() may hold torch objects json.dumps refuses."""

    def test_a_layout_is_recorded_like_a_dtype(self, collector):
        class Layout:
            def __str__(self):
                return "torch.sparse_csr"

        with mock.patch.object(collector.torch, "layout", Layout, create=True):
            assert collector._json_default(Layout()) == "torch.sparse_csr"

    def test_a_symint_becomes_an_int(self, collector):
        class SymInt:
            def __int__(self):
                return 4096

        with mock.patch.object(collector.torch, "SymInt", SymInt, create=True):
            assert collector._json_default(SymInt()) == 4096

    @pytest.mark.parametrize(
        "raised", [AttributeError, RuntimeError, ValueError, TypeError]
    )
    def test_a_symint_with_no_width_records_its_symbol(self, collector, raised):
        class SymInt:
            def __int__(self):
                raise raised("NestedIntNode has no int_()")

            def __str__(self):
                return "j1"

        with mock.patch.object(collector.torch, "SymInt", SymInt, create=True):
            assert collector._json_default(SymInt()) == "j1"

    def test_an_unknown_object_still_raises(self, collector):
        with pytest.raises(TypeError, match="not JSON serializable"):
            collector._json_default(object())

    def test_dumps_renders_a_nested_layout(self, collector):
        class Layout:
            def __str__(self):
                return "torch.sparse_csr"

        with mock.patch.object(collector.torch, "layout", Layout, create=True):
            out = collector._dumps({"config": {"kwargs": {"layout": Layout()}}})
        assert '"layout": "torch.sparse_csr"' in out
        assert json.loads(out) == {"config": {"kwargs": {"layout": "torch.sparse_csr"}}}


class TestReportTag:
    """key_shape() returns either a dimension sequence or an opaque string."""

    def test_a_dimension_sequence_keeps_its_readable_form(self, collector):
        tag = collector._report_tag("matmul_persistent", [2, 128, 256], "torch.float16")
        assert tag.startswith("matmul_persistent_2x128x256_")
        assert tag.endswith("_float16")

    @pytest.mark.parametrize(
        "shape",
        [
            # grouped_gemma_rmsnorm: json.dumps(binding)
            json.dumps(
                {"case": 2, "shape": [81000, [[45000, 3]]]}, separators=(",", ":")
            ),
            # triton_reshape_and_cache_flash_per_token_head_quant
            "1/1/64/64/16/contiguous/linear/int8",
            b"1/1/64",
            # Not iterable at all.
            1024,
        ],
    )
    def test_every_shape_form_yields_one_safe_path_segment(self, collector, shape):
        tag = collector._report_tag("op", shape, "torch.float8_e4m3fn")
        # A "/" made ncu export into a directory that does not exist; "{" and
        # '"' made it fail with "Unable to write to file", and both broke the
        # glob that reads the report back.
        assert all(c.isalnum() or c in "._-" for c in tag), tag
        assert len(tag) + len(".ncu-rep.gz") < 255

    def test_shapes_that_share_a_truncated_prefix_stay_distinct(self, collector):
        long_prefix = "d" * 200
        first = collector._report_tag("op", long_prefix + "A", "torch.float16")
        second = collector._report_tag("op", long_prefix + "B", "torch.float16")
        assert first != second


@pytest.mark.parametrize("supported", [("large", "fp32"), None])
def test_preflight_uses_first_supported_case(
    collector, monkeypatch, tmp_path, supported
):
    def build_inputs(binding, dtype, device):
        assert (binding, dtype) == supported
        return (), {}

    module = types.SimpleNamespace(
        OP_NAME="example",
        __name__="example",
        __file__=__file__,
        IS_INPLACE=False,
        DTYPES=["fp16", "fp32"],
        native=lambda: lambda: None,
        grid=lambda: ["small", "large"],
        key_shape=str,
        unsupported_reason=lambda b, d: None if (b, d) == supported else "unsupported",
        build_inputs=mock.Mock(side_effect=build_inputs),
    )
    monkeypatch.setattr(
        collector.torch.cuda, "synchronize", lambda: None, raising=False
    )
    monkeypatch.setattr(
        collector.torch.cuda, "empty_cache", lambda: None, raising=False
    )
    monkeypatch.setattr(collector, "_measure_latency", lambda *a, **kw: 1.0)
    monkeypatch.setattr(
        collector, "profile_with_ncu", lambda *a, **kw: collector._empty_result()
    )

    checked = collector._check_one_op(module)
    entry = collector._collect_one_op_ops(module, tmp_path)
    if supported is None:
        assert checked["status"] == "skip"
        assert entry is None
        module.build_inputs.assert_not_called()
    else:
        assert (checked["shape"], checked["dtype"]) == supported
        assert checked["status"] == "ok"
        assert entry["shapes"]["small"]["fp32"]["reason"] == "unsupported"
        assert entry["shapes"]["large"]["fp16"]["status"] == "unsupported"
        assert entry["shapes"]["large"]["fp32"]["latency_ms"] == 1.0

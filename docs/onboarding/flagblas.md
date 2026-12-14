# FlagBLAS onboarding: local preparation

Status: registration complete locally; target-library and hardware validation
pending. No push, publishing remote, PR, workflow dispatch, target import,
target test execution, GPU access, result upload, or notification was performed.
The commands below are plans for a separately authorized remote phase.

## Inspected revisions and scope

- optest base: upstream `main`,
  `5190f74a825f35cc0ec37e626cf5bf4f071f6f8d`, fetched read-only from
  `https://github.com/flagos-ai/optest.git`.
- Local branch: `ci/onboard-flagblas`.
- Target: `flagos-ai/FlagBLAS`, default branch `master`, inspected SHA
  `33195309435dbf73933c4f25553a5c498c2e4629`.
- Target distribution/import: `flag_blas`; declared project version
  `0.4.0-dev1` (installed metadata may normalize this to `0.4.0.dev1`).
- Initial backend: existing shared H800 only. All eleven other backend entries
  are explicitly disabled. No image, package, timeout, or GPU-count overrides.
- Initial operators: `scopy,sdot`, real float32 BLAS Level 1 operators with
  accuracy and performance cases. This is a two-operator run, not a two-case
  run; each marker includes parametrized shape/stride cases.
- This registration exposes centralized manual `workflow_dispatch` testing.
  It does not configure target PR checks, required checks, or scheduled runs.

Read-only GitHub API inspection provided the target files below. All target
links are pinned to the inspected SHA. No target checkout was installed or
executed. A later optional full-source archive/marker audit could not finish
because GitHub requests timed out; complete inventory-to-case coverage remains
part of the full-run gate.

## Source compatibility evidence

| Contract | Source evidence | Finding |
| --- | --- | --- |
| Layout and inventory | [`conf/operators.yaml`](https://github.com/flagos-ai/FlagBLAS/blob/33195309435dbf73933c4f25553a5c498c2e4629/conf/operators.yaml), plus tree entries `tests/`, `benchmark/`, `pyproject.toml` | Parsed 139 unique IDs, all current stage `stable`, each with description/for/labels/kind/stages. `scopy` and `sdot` have inventory IDs; neither has `NoCPU`. Full mapping of all 139 IDs is not established. |
| Import and environment metadata | [`src/flag_blas/__init__.py:23-48`](https://github.com/flagos-ai/FlagBLAS/blob/33195309435dbf73933c4f25553a5c498c2e4629/src/flag_blas/__init__.py#L23-L48) | Imports torch, runtime, and kernels; exposes `device`, `vendor_name`, and metadata-derived `__version__`. Static compatibility only. optest adds this import before preinstalled `flag_gems`; other preinstalled domain libraries earlier in `_KNOWN_LIBS` could still take priority and must be checked on the runner. |
| Accuracy selection | [`tests/test_copy.py:161-189`](https://github.com/flagos-ai/FlagBLAS/blob/33195309435dbf73933c4f25553a5c498c2e4629/tests/test_copy.py#L161-L189), [`tests/test_dot.py:126-154`](https://github.com/flagos-ai/FlagBLAS/blob/33195309435dbf73933c4f25553a5c498c2e4629/tests/test_dot.py#L126-L154) | Float32 parametrizations carry `scopy`/`sdot` markers and call `flag_blas.scopy`/`flag_blas.sdot`, followed by numerical assertions. CPU reference paths use SciPy BLAS (`test_copy.py:123-150`, `test_dot.py:97-117`). |
| Performance selection | [`benchmark/test_copy_perf.py:234-242`](https://github.com/flagos-ai/FlagBLAS/blob/33195309435dbf73933c4f25553a5c498c2e4629/benchmark/test_copy_perf.py#L234-L242), [`benchmark/test_dot_perf.py:165-173`](https://github.com/flagos-ai/FlagBLAS/blob/33195309435dbf73933c4f25553a5c498c2e4629/benchmark/test_dot_perf.py#L165-L173) | Real `scopy`/`sdot` float32 benchmarks compare native BLAS and the target implementation. Additional stride cases use the same markers. `benchmark/conftest.py:50-62` folds internal stride benchmark names under `CURRENT_OP`, retaining the requested operator key. |
| Accuracy options/JSON | [`tests/conftest.py:43-110`](https://github.com/flagos-ai/FlagBLAS/blob/33195309435dbf73933c4f25553a5c498c2e4629/tests/conftest.py#L43-L110), lines 115-146 and 261-322 | Accepts `--ref cpu`, `--record json`, `--output`, `--quick`, `--collect-marks`. Writes node-ID to case-object mapping containing lowercase result, params, and failure/skip reason at the supplied output path. Setup errors/teardown failures are not comprehensively recorded; inspect subprocess failures/logs as well as JSON. |
| Performance options/JSON | [`benchmark/conftest.py:126-132`](https://github.com/flagos-ai/FlagBLAS/blob/33195309435dbf73933c4f25553a5c498c2e4629/benchmark/conftest.py#L126-L132), lines 198-227, 260-263, 354-401 | Accepts `--level core --record json --output`, and `--collect-marks`. JSON has operator key, result, and dtype detail groups. No `--base-data` option was found in this conftest; no central `base_data` is configured. |
| Measurement fields | [`benchmark/attri_util.py:124-143`](https://github.com/flagos-ai/FlagBLAS/blob/33195309435dbf73933c4f25553a5c498c2e4629/benchmark/attri_util.py#L124-L143), [`benchmark/performance_utils.py:593-654`](https://github.com/flagos-ai/FlagBLAS/blob/33195309435dbf73933c4f25553a5c498c2e4629/benchmark/performance_utils.py#L593-L654) | Emits `shape_detail`, `latency_base`, `latency`, and `speedup` beneath dtype/result groups, matching optest's `performance_report.parse_perf_data` structure. Source computes ratio from measured reference/candidate latencies. |
| Timing | [`benchmark/performance_utils.py:344-418`](https://github.com/flagos-ai/FlagBLAS/blob/33195309435dbf73933c4f25553a5c498c2e4629/benchmark/performance_utils.py#L344-L418) | Default kernel mode calls Triton's benchmark helper with warmup/repetition and median timing; synchronized operator mode returns milliseconds too. Positive finite values and actual device execution still require hardware evidence. |
| Collection protocol | Both conftests' `pytest_collection_modifyitems`; [`pytest.ini:15-18`](https://github.com/flagos-ai/FlagBLAS/blob/33195309435dbf73933c4f25553a5c498c2e4629/pytest.ini#L15-L18) | `--collect-marks` writes YAML and clears collected items. pytest.ini adds no explicit operator-marker registry, so the registered-marker exclusion does not currently erase these IDs. The greater-than-ten-operator collection path still requires validation for the full run. |
| Smoke size | [`benchmark/core_shapes.yaml:76-106`](https://github.com/flagos-ai/FlagBLAS/blob/33195309435dbf73933c4f25553a5c498c2e4629/benchmark/core_shapes.yaml#L76-L106), lines 137-153 and 171-172 | Core vector shapes range from 64 to 134217728 elements; stride shapes reach 4194304 elements. Float32 Level 1 is lighter than the GEMM inventory but is not a tiny-shape-only check. Accuracy helpers' exact shape definitions were not retrieved successfully. |

optest's actual generated commands are in
`src/flagos_optest/run_tests.py:1002-1098`: accuracy adds `--ref cpu`, and
performance adds `--level core`. Both pass the operator marker and
`--continue-on-collection-errors`. Source compatibility with those arguments
has been checked; real pytest collection/execution has **NOT RUN**.

## Confirmed target defects and contract gaps

1. **Normalized vendor extras are missing.**
   [`pyproject.toml:48-105`](https://github.com/flagos-ai/FlagBLAS/blob/33195309435dbf73933c4f25553a5c498c2e4629/pyproject.toml#L48-L105)
   defines `nvidia-cuda128` and `mthreads-musa520`, not `nvidia` or `mthreads`.
   Workflow metadata selection uses exact normalized vendor keys
   (`.github/workflows/ops-test.yaml:992-1010`), so H800 selects the existing
   `test` extra plus base requirements, without `nvidia-cuda128`.
   The mismatched extras are not automatically aliases. This is a confirmed
   naming gap, not proof the H800 install must fail: an image can already
   provide compatible packages. The proper dependency contract belongs in the
   target project; no central dependency workaround was added here.
2. **Benchmark aggregate status is last-case-wins.**
   [`benchmark/conftest.py:363-377`](https://github.com/flagos-ai/FlagBLAS/blob/33195309435dbf73933c4f25553a5c498c2e4629/benchmark/conftest.py#L363-L377)
   assigns `entry["result"] = report.outcome` for each call and clears the
   reason after a pass. A later passing parametrization can overwrite an
   earlier failure or skip under the same operator. This is a source-proven
   defect even though no real failure was induced. Do not promote from an
   operator's final `passed` flag alone: review pytest exit code, failure and
   collection-error logs, and per-case outcomes. The target needs a monotonic
   aggregate and preserved case outcomes for robust automated grading.

## Risks requiring runner evidence

- **Installed, imported, and used dependencies differ.** Torch is omitted from
  base requirements and the skipped NVIDIA extra contains `torch>=2.6.0` and
  `cupy-cuda12x`. `tests/test_copy.py:34-62` imports CuPy and eagerly loads
  cuBLAS even when `--ref cpu` is used; dot also imports CuPy at module load.
  Benchmarks use CuPy/cuBLAS directly. The test extra supplies SciPy/NumPy but
  not CuPy. Record installed torch/Triton/CuPy builds, successful target and
  test imports, and the reference library actually used. Dependency names or
  image tags alone do not establish this.
- H800 inherits `harbor.baai.ac.cn/flagos-dev/vllm-plugin-fl:v0.32.0-cuda-dev`,
  configured `flagtree-nvidia==0.7.1.dev20261208` staged at `/opt/flagtree`, and
  the shared `flag-gems` daily wheel. The image's actual driver, runtime,
  cuBLAS sonames, CuPy support, Python version, and active Triton need checking.
  No categorical CUDA 12/13 compatibility conclusion is possible from this
  static audit.
- Every pytest invocation selects a marker across the whole directory, so
  imports in unrelated modules can fail collection even for two operators.
  Never ignore collection errors just because selected cases produced JSON.
- Full inventory mapping, unsupported/fully skipped operators, the collection
  path above ten IDs, failed/skip behavior, timing validity, and report
  hydration remain unvalidated. The target's source-only schema is encouraging
  evidence, not a completed end-to-end result.

## Local validation

The private environment `/tmp/optest-flagblas-venv` contains only optest and
lightweight build/test tools. No target GPU runtime was installed.

| Check | Status | Evidence |
| --- | --- | --- |
| Registration consistency | PASS | Config key `FlagBLAS`, workflow choice, and `(flag_blas, FlagBLAS)` probe; H800-only matrix for empty and `nvidia` filters, empty matrix for `mthreads`. |
| Probe priority regression | PASS | Stub modules verify FlagBLAS wins over preinstalled FlagGems and both are recorded; no target code imported. |
| Full optest suite | PASS | `/tmp/optest-flagblas-venv/bin/python -m pytest -q`: 389 passed, 102 subtests passed; 2318 statements and 850 branches, zero missed/partial, 100% coverage. |
| Ruff changed Python files | PASS | `ruff check`; test files formatted with project-pinned `ruff==0.17.3`. |
| YAML/TOML and inventory audit | PASS | Local optest config tests and data-only parsing of target files; 139 unique stable inventory entries. |
| sdist + wheel | PASS | `python -m build --no-isolation --outdir /tmp/optest-flagblas-dist` inside the private environment. Standard build isolation initially failed because system ensurepip is unavailable; private build requirements were then installed explicitly. |
| Installed console smoke | PASS | Installed the built wheel into the private environment with `--no-deps`; all six console scripts passed `--help`, including GPU check help without probing hardware. |
| Target import/pytest/JSON/report execution | NOT RUN | Target execution excluded from local authorization. |
| H800 two-operator / full run | NOT RUN | No push or dispatch authorized in this phase. |
| Additional hardware / uploads / notifications | NOT RUN | No additional backend enabled and no publishing or notification performed. |

## Planned remote commands (NOT RUN)

After separate authorization, publish this exact local branch to the intended
upstream branch without adding a remote:

```bash
git push https://github.com/flagos-ai/optest.git refs/heads/ci/onboard-flagblas:refs/heads/ci/onboard-flagblas
```

Then dispatch the workflow from the onboarding branch, pinning the target ref
independently:

```bash
gh workflow run ops-test.yaml \
  --repo flagos-ai/optest \
  --ref ci/onboard-flagblas \
  -f repo=FlagBLAS \
  -f ref=33195309435dbf73933c4f25553a5c498c2e4629 \
  -f vendors=nvidia \
  -f ops=scopy,sdot \
  -f upload_log=skip \
  -f send_feishu=skip
```

`vendors` filters normalized vendor names, not hardware names. `nvidia` selects
only H800 because only H800 is enabled for FlagBLAS. Both non-empty skip fields
are deliberate; they disable external publication and notifications. The
workflow passes all available GPUs, and the scheduler caps workers at operator
count, so this smoke run uses at most two workers without changing shared GPU
configuration.

## Smoke-to-full gate and evidence retrieval

Do not start the full stage based on workflow green. optest currently writes
aggregate `accuracy_counts`/`performance_counts` and then returns normally even
when individual operators fail (`run_tests.py:2281-2307`). Per-operator states
and counts in the Actions log are useful partial evidence, not validation of
raw JSON, case coverage, or real latency.

The two-operator gate requires all of the following:

1. Checkout logs identify the pinned target SHA and the intended optest branch;
   detection identifies H800/NVIDIA, `flag_blas`, its version, and the active
   torch/Triton/FlagTree/native reference environment.
2. Both `scopy` and `sdot` execute non-empty real accuracy and performance cases.
   All expected cases are accounted for; no collection/setup/teardown errors,
   timeout, missing result, all-skipped result, or hidden earlier benchmark
   failure is accepted. For this smoke, require passing accuracy and measured
   performance for both IDs, and successful pytest subprocess exits.
3. Retrieve `summary.json`, both operators' `accuracy_result.json` and
   `performance_result.json`, and detailed logs. Check exact operator keys,
   case outcomes, dtype/shape groups, finite positive reference/candidate
   latency in matching units, and speedup consistent with those measurements.
   Validate labels and the generated CSV/HTML reports with these real files.
4. Preserve the evidence before promotion. The workflow's `upload-artifact`
   step is commented out (`ops-test.yaml:1229-1233`), and `upload_log=skip`
   disables op-monitor. It creates a durable runner-local archive such as
   `/data/github-outputs/FlagBLAS/FlagBLAS-H800-<date><time_suffix>.tar.gz`,
   logs its exact path, and removes the unpacked result directory. Authorized
   runner retrieval of that archive or a separately reviewed artifact-export
   change is needed. No such retrieval/export has occurred. Actions logs alone
   leave this gate pending; enabling op-monitor is not an implicit fallback.

Only after that gate is met, run the full stage with the same target SHA and
vendor/skip controls, replacing `-f ops=scopy,sdot` with `-f ops=all` in the
above command. That command is **NOT RUN**. Compare results with all 139 current
stable IDs, audit every missing/failing/skipped operator in both phases, check
collection above ten operators, and validate real report output. Any acceptable
unsupported cases need an explicit evidence-based decision before considering
full validation complete. Fixes in the target require a new inspected target
SHA and a repeated two-operator gate.

## Later hardware candidates and blockers

All candidates below remain disabled and **NOT RUN**. Proceed only after H800
smoke and full gates, then repeat two-operator and full validation per backend.
Existing vendor/backend probes can be reused; no new vendor is proposed here.

| Candidate | Static indication | Blockers before enablement |
| --- | --- | --- |
| BW1000 / Hygon | `_hygon` backend, HIP BLAS reference branches, `hygon` extra | Actual DTK/torch/FlagTree compatibility, hipBLAS availability, FP64 and complete operator support. |
| BI-V150 / Iluvatar | `_iluvatar` backend and `iluvatar` extra | Target pins CoreX 4.4.0 torch family; reconcile with shared image and FlagTree, native BLAS and NumPy requirements. |
| 910B / Ascend | `_ascend` backend and CPU SciPy references; Ascend-specific benchmark paths | Target has no normalized `ascend` extra; verify image-owned dependencies, CANN/FlagTree compatibility, supported precision/operator subset and actual benchmark reference. |
| MTT-S5000 / MThreads | `_mthreads` backend and muBLAS compatibility code | Missing normalized `mthreads` extra; existing suffixed extra pins CPython 3.10 MUSA 5.2 wheels while shared backend toolchain may differ. Verify torch_musa activation, muBLAS system library, toolchain, and operator coverage. |
| PPU-ZW810E / THead | `_thead` backend and `thead` extra | Extra requests CuPy CUDA12; target has special THead reference handling. Verify actual compatible runtime/reference availability and clearly separate any external baseline from measured native performance. |
| C550, MLU590-M9DE, P800, W7900D, TX8110, S60 | No matching implemented backend directory or normalized extra established in this audit | A generic vendor registry is insufficient evidence of implementation support. Require target-owner support evidence, dependency ownership, reference paths, and staged hardware validation first. |

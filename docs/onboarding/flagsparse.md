# FlagSparse central onboarding

Status: **local registration prepared; target execution and remote tests NOT RUN**.
This change registers centralized manual testing. It does not add automatic
FlagSparse PR checks or establish GPU correctness or performance.

## Revisions and scope

- Optest base: `5190f74a825f35cc0ec37e626cf5bf4f071f6f8d` (read-only fetch of main).
- Target: `flagos-ai/FlagSparse`, main at
  `0558f46df6ce9da0185c17d89a9c73aa5fcb2c43`.
- Distribution/import: `flagsparse`; display name: `FlagSparse`.
- Local branch: `ci/onboard-flagsparse`, in an isolated optest worktree.
- Initial backend: existing H800/NVIDIA only. Shared image, FlagTree pin,
  GPU probe, persistent caches and dependency merge rules are reused.
- Initial operators: `gather,spmv_csr`. Both have real accuracy and default
  benchmark definitions. `scatter` is not a suitable second smoke operator:
  it has accuracy coverage but no default benchmark case.
- No target checkout was modified and no target code was imported or executed.
  No push, publishing remote, PR, CI dispatch, result upload or notification was made.

Upstream references below are pinned to the inspected target commit:
<https://github.com/flagos-ai/FlagSparse/tree/0558f46df6ce9da0185c17d89a9c73aa5fcb2c43>.
No root target `AGENTS.md` or `CLAUDE.md` appeared in the recursive tree; the
copies under `capi/deps/libtriton_jit/` apply to that unrelated vendored subtree.

## Contract map

| Contract | Inspected evidence | Finding |
| --- | --- | --- |
| Operator inventory | `conf/operators.yaml:15` and `:586` | 30 parent operator IDs under `ops`; 105 separate `delivery_variants`. Parent entries have stages; smoke IDs are beta. |
| Shared pytest options | `conftest.py:25` | Implements `--record`, `--output`, and `--collect-marks[=FILE]`; collection writes JSON accepted by optest's YAML loader. |
| Accuracy arguments/results | `tests/conftest.py:35`, `:60`, `:68`, `:88` | Implements `--ref cpu`, `--quick`, and case-ID JSON with lowercase result, params and reason. CPU-reference/mark collection restricts collection to `tests/pytest/`. |
| Gather accuracy | `tests/pytest/test_gather_scatter_accuracy.py:88` | Real indexing reference, parameterized values and index types, with a `gather` marker. |
| CSR SpMV accuracy | `tests/pytest/test_spmv_csr_accuracy.py:151` | Real `spmv_csr`-marked correctness cases; helpers build CPU reference data and move inputs to the accelerator. |
| Benchmark arguments/results | `benchmark/conftest.py:22`, `:38`, `:61` | Implements `--level core`, records original operator keys and result/details, writes requested output path. |
| Default benchmark cases | `benchmark/test_sparse_perf.py:35`, `:52`, `:65` | Exactly `gather`, `spmv_csr`, `spmm_csr` unless the delivery environment is enabled. Gather uses `32768:1024`, float32/int32; SpMV uses bundled `wave.mtx`, float32/int32/non. Five warmups and 20 iterations; inner timeout 300 seconds. |
| Benchmark JSON conversion | `run_flagsparse_pytest.py:2751`, `:2775` | Emits dtype groups containing `shape_detail`, `latency_base`, `latency`, `speedup`; default adapter forwards details and marks missing local baselines explicitly (`benchmark/test_sparse_perf.py:126`). |
| Central parser | Optest `result_details.py:29`, `performance_report.py:53` | Expects the above case mapping and operator/dtype/detail layout. Structure agrees by inspection; real result files remain unverified. |
| Dependency ownership | `pyproject.toml:25`, `:49`, `:54` | Empty base requirements intentionally use image torch/Triton; test extra contains NumPy, YAML, SciPy and pytest; **nvidia extra exists**, with `cupy-cuda12x>=13`. torch/Triton are excluded from uv target resolution. |
| Library metadata | `src/flagsparse/__init__.py:17`, `:411` | Provides version, but no top-level `vendor_name`/`device`; unknown attributes raise. |
| Runtime backend | `src/flagsparse/sparse_operations/_common.py:1016`, `:1027`, `:1035` | Native runtime probes default to CUDA and resolve module/device together; the top-level metadata gap alone does not prove H800 execution fails. |

The centralized commands are implemented in optest `run_tests.py:1001` and
`:1077`: accuracy receives `--record json --output PATH --ref cpu`, and
performance receives `--level core --record json --output PATH`, with marker
selection and collection-error continuation. The inspected hooks accept these
arguments. No external `base_data` is configured, so the optional central
`--base-data` argument is not required for this onboarding. Root `pytest.ini`
exists in the tree, but a follow-up content fetch timed out; its complete
marker registration settings were not verified. Target pytest collection was
not executed.

## Confirmed gaps and proposed upstream work

### Default benchmark coverage blocks the full-run gate

Only three of 30 manifest IDs are parameterized by the plain pytest benchmark
adapter. These **27 IDs have no default operator benchmark marker** in that
adapter, even where separate scripts or delivery paths implement them:

```text
scatter axpby spvv gemvi
spmv_coo spmv_csc spmv_sell spmv_bsr spmv_coo_tocsr
spmm_coo spmm_bsr spmm_bell spmm_csc spmm_csr_opt
spmm_csr_opt_alg1 spmm_csr_opt_alg2 alpha_spmm_alg1
spgemm_csr geam_csr sddmm_csr
spsv_csr spsv_coo spsv_sell spsv_descriptor_api
spsm_csr spsm_coo sparse_format_constructors
```

This list describes missing **default benchmark selection**, not a claim that
these algorithms do not exist. Accuracy markers for the two smoke IDs are
confirmed; accuracy coverage for every other parent ID was not fully audited.

Optest `collect_marks` skips collection for at most ten requested operators and
ultimately adds every requested ID back to both collected sets even for larger
runs (`run_tests.py:1900`). It does not prune unsupported benchmark IDs. Empty
JSON or a missing operator key is not a performance pass. Expand FlagSparse's
plain adapter with real cases for the intended full manifest and prove both
accuracy and benchmark selection. Resolve utility/descriptor entries explicitly
upstream rather than inventing timing measurements in optest.

### Wrapper behavior is additional functionality

`tools/run_optest.py:83` selects a backend from the detected normalized vendor,
checks accelerator availability/fallback, injects `flagsparse.vendor_name` and
`flagsparse.device`, and replaces `_KNOWN_LIBS` with FlagSparse alone. With
`--delivery`, it invokes `tools/optest_delivery.py` and uses the 105-variant
registry rather than the ordinary 30-parent test scope. It also supports scaled
H800 baseline options. Central `flagos-optest` performs none of these
FlagSparse-specific wrapper operations.

FlagSparse's `.github/workflows/optest.yml:40` calls the wrapper with
`--delivery --quick`, checks variant-key completeness, and uploads artifacts.
That workflow therefore is not evidence that an ordinary central all-parent
run works. Keep delivery orchestration in the library; do not copy it or its
registry rewriting into the shared scheduler.

### Metadata fallback is inherited and unverified

The new `_KNOWN_LIBS` entry precedes `flag_gems`. The existing probe records
`env.flagsparse` with its own version and null vendor/device, then can inherit
canonical device context from a lower-priority library, notably the retained
shared FlagGems package. A mocked optest regression proves that existing
behavior and preserves the null per-library attributes; it does not prove the
runner environment supplies compatible metadata.

Plain execution without any detected library providing vendor/device exits at
the environment probe. A preinstalled higher-priority library such as
`flaggems_vllm` can instead become the canonical module. Neither possibility
was tested in the shared H800 image. Prefer an upstream fix exporting normalized
`vendor_name` and the real runtime `device` on `flagsparse`; validate canonical
library priority and resulting summary metadata on the actual image. The
vendor/device metadata gap is separate from benchmark marker coverage; the
version attribute is present.

### Dependency and result handling checks remain

The NVIDIA extra exists. Other normalized vendor extras are absent from the
inspected pyproject; the central workflow intentionally falls back to available
extras, so absence alone is a dependency naming-contract gap, not a proven
failure. Verify image-supplied packages per backend before adding extras
upstream. Do not duplicate target dependencies in central `deps`.

The benchmark hook assigns one report per operator key, while the accuracy hook
can replace a previous outcome on later phases (`benchmark/conftest.py:53`,
`tests/conftest.py:83`). Validate teardown failures, failed-then-passed outcomes,
skips, multiple cases/dtypes, and JSON completeness before expanding adapters;
upstream aggregation should preserve failures. Existing static inspection does
not establish those edge cases or positive, finite measured latencies.

## Local validation

| Check | Result |
| --- | --- |
| Registration/configuration and mocked metadata tests | Passed: H800-only matrix, dispatch option, shared image/packages, probe priority and inherited context. |
| Full optest suite | **389 passed**, Python 3.14.4 / pytest 9.2.0 / pytest-cov 7.1.0; **100% statement and branch coverage**, 2318 statements and 850 branches. |
| Scheduler CLI smoke | `python -m flagos_optest.run_tests --help` passed against this source tree. |
| Whitespace validation | `git diff --check` passed. |
| Wheel build / lint tool installation | Not completed: isolated venv creation lacked ensurepip; bootstrap installer could not reach PyPI for build tooling. No heavyweight target dependencies were installed. |
| Target import, pytest collection/execution, GPU, CI | **NOT RUN**, per current local-only permission boundary. |

Tests ran with `PYTHONPATH` pointing to this branch's `src` and the existing
isolated interpreter `/tmp/optest-venv-2AKNPQ/v/bin/python`, without mutating its
packages. An existing workflow test assumed every repository enumerates every
backend; it now treats an omitted backend as disabled, matching matrix behavior.
No scheduler execution semantics were changed.

## Planned smoke dispatch and evidence gate

The following is a handoff command, **NOT EXECUTED**. It requires permission
resolution, publishing this reviewed optest branch by the authorized operator,
and confirmation that the shared H800 image/runner is suitable. The workflow
ref selects optest configuration; input `ref` selects the inspected FlagSparse
commit. `vendors` filters normalized vendor names, so use `nvidia`, not `H800`.
The H800-only repository configuration supplies the hardware restriction.

```bash
gh workflow run ops-test.yaml --repo flagos-ai/optest \
  --ref ci/onboard-flagsparse \
  -f repo=FlagSparse \
  -f ref=0558f46df6ce9da0185c17d89a9c73aa5fcb2c43 \
  -f vendors=nvidia \
  -f ops=gather,spmv_csr \
  -f upload_log=skip \
  -f send_feishu=skip
```

The workflow has no quick-mode input; this command runs the full accuracy grids
for two IDs. Workers are capped by selected operator count, so two operators
use at most two GPUs even if GPU detection returns more. A separately approved
runner-local quick check can use the existing scheduler's `--quick`, but none
was run here.

The coordinator's runner-list API request returned HTTP 403, so runner access
and availability remain unverified; Actions logs can be read when a run exists.
This is distinct from proving actual GPU support.

**Evidence limitation:** central `actions/upload-artifact` is commented out
(`ops-test.yaml:1230`), while `upload_log=skip` disables op-monitor upload.
Packaging archives results on the runner and removes the unpacked directory.
Logs show the archive path, per-op statuses and final accuracy/performance
counts, but do not deliver raw JSON/latencies. Before advancing, arrange approved
read-only retrieval of the runner archive, or a separately reviewed artifact
step. Do not enable monitor publication merely to obtain evidence.

Do not advance merely because Actions is green: the scheduler returns normally
after summarizing per-op failures (`run_tests.py:2285`), and report generation
can succeed with failed operators. Retrieve and inspect:

1. `summary.json`: exactly the two requested IDs, both accuracy/performance
   passed, zero errors/timeouts, nonempty case counts, and truthful environment
   provenance. Distinguish inherited FlagGems context from FlagSparse metadata.
2. Both operators' `accuracy_result.json` and `performance_result.json`: real
   selected cases, no silent empty outputs, positive finite measured latencies,
   baseline source, honest skips and consistent units.
3. Generated CSV/HTML and labeled summary: schema parses successfully, parent
   IDs and labels agree, and failures/skips are preserved.

## Full suite, then additional hardware

After the two-operator H800 evidence passes, fix/verify the 27 missing plain
benchmark selections and all parent accuracy selections upstream, inspect and
pin the resulting new target SHA, then run H800 with `-f ops=all`. Preserve both
skip controls and the archive-retrieval gate. At the inspected SHA the default
manifest would select 30 parents; a delivery run's 105 variants is a separate
scope and cannot substitute for that gate.

Only after the full H800 run passes should another existing hardware backend be
registered and tested, one at a time. Verify its FlagSparse runtime probe and
normalized vendor mapping, real extension/device availability, target extras,
shared image torch/Triton compatibility, baseline behavior, and metadata. The
wrapper maps CUDA, ROCm, MACA, MUSA, Ascend, XPU, GCU and Iluvatar runtime names;
that mapping alone is not proof for any particular runner. Do not infer support
for Cambricon, THead or TsingMicro from optest's wider backend inventory. All
non-H800 backends remain unregistered in this change.

## Permission handoff

The user authorized upstream branches and runs, but automatic approval blocked
the remote action involving target-code GPU CI execution. After that block,
the coordinator restricted this work to local preparation. This branch finishes
the registration, tests and reviewable plan; the denial has not been bypassed.
To resume the already requested upstream work, resolve the automatic approval
restriction for publishing the reviewed branch and dispatching the pinned smoke
command above. Arrange approved raw-result retrieval before accepting that gate.
If the restriction remains, the user/operator can apply the local commit to
their upstream branch and run the command in their own authorized environment.
No remote run URL, GPU measurement or hardware-success claim exists for this
onboarding.

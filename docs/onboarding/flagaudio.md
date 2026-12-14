# FlagAudio onboarding record

Status: registration complete locally. Remote validation (push, ops-test
dispatch) NOT RUN: pending the approval boundary set by the coordinator.

## Target

- Repository: `flagos-ai/FlagAudio`, default branch `main`.
- Inspected commit (shallow clone, read-only): `01e634468aab530fa2af8dd9c043efdd533e15b6`.
- optest base: upstream main `5190f74`.
- Distribution `flag_audio`, import name `flag_audio` (exports `device`, `vendor_name`).

## Compatibility evidence (static, from the inspected commit)

- `conf/operators.yaml`: 16 ops, all `stages: [{alpha: '0.1.0'}]`. The CI runs
  `--stages all`, which includes alpha.
- `tests/conftest.py`, `benchmark/conftest.py` provide `--ref`, `--record json`,
  `--output`, `--level`. Markers equal op ids; none start with `_`.
- Accuracy and benchmark markers exist for 15 of 16 ops. `contrast` has a
  benchmark test but NO accuracy test. `spectrogram` uses its own files
  (`tests/test_spectrogram.py`, `benchmark/test_spectrogram.py`); the rest share
  `tests/test_torchaudio.py` and `benchmark/test_torchaudio_perf.py`.
- `inverse_spectrogram` has accuracy and benchmark tests but is missing from
  `conf/operators.yaml`, so the scheduler never selects it.
- `flag_audio` imports `flag_gems` at module import time (`flag_gems.runtime`,
  `flag_gems.ops.fft`, `flag_gems.ops.randn`). The inherited central `flag-gems`
  wheel is therefore kept (no `deps` override).
- Extras: `test`, `nvidia`, `ascend`, `mthreads`, `iluvatar`. There is no extra
  for metax, hygon, thead, kunlunxin, enflame, cambricon. A missing vendor extra
  is not a hard failure (the workflow falls back to `test` only), but the
  vendor dependencies FlagAudio needs must be verified as present in the image
  before each backend is enabled. Only H800 is enabled for now.
- `--quick` and `--base-data` are optional optest capabilities. FlagAudio's
  conftests register `--mode` instead, which only matters if `--quick` or
  `base_data` is configured. Neither is set, so this is not an onboarding defect.


## Local validation

Environment: `python3 -m venv --without-pip` plus PyPA `pip.pyz` (no `uv` and no
`ensurepip` on this host), then
`pip install -e . "pytest>=9.0,<10" "pytest-cov>=7.0,<8" pyyaml`.

`python -m pytest -q` in the worktree: 391 passed, 100 subtests passed, total
coverage 100.00% (statement and branch).

## Planned dispatch (NOT RUN)

The `vendors` input is matched against `backend.vendor.lower()`, not the
hardware name, so H800 is selected with `vendors=nvidia`.

The `ref` input pins the target to the inspected FlagAudio commit. It is
different from `--ref support-flagaudio`, which selects the optest workflow.
The H800 job uses the shared backend image, whose compatibility with FlagAudio
is not yet validated; the first run is that validation.

```
gh workflow run ops-test --repo flagos-ai/optest --ref support-flagaudio \
  -f repo=FlagAudio -f ref=01e634468aab530fa2af8dd9c043efdd533e15b6 \
  -f vendors=nvidia -f ops=gain,convolve \
  -f upload_log=skip -f send_feishu=skip
```

Evidence retention: the `upload-artifact` step is commented out in
`ops-test.yaml`, and `upload_log=skip` closes op-monitor, so no downloadable
`summary.json` exists. Judge the run from the job log and step summary only.
The scheduler returns normally after printing `accuracy_counts` and
`performance_counts` even when individual ops fail, so a green workflow is not
enough. Read the per-op states and aggregate counts in the log; raw JSON and
latency values need an artifact or other retrieval and are unavailable now. No
exit-code change is made here. GPU workers are capped by the op count, so two
ops use at most two workers.
Stage 2 (all 16 ops, empty `ops`) only after stage 1 passes both ops for
accuracy and performance.


## Compatibility risks for the first run (unconfirmed until image versions are known)

- `torchaudio` (nvidia and test extras) may resolve a torch different from the
  image's. Check the install log for torch changes.
- `flagtree>=0.6.0` in the `nvidia` extra may install a second FlagTree into the
  active env, while the central one is under `/opt/flagtree` on `PYTHONPATH`.
  Which one is imported needs confirming.
- `cupy-cuda12x` in `test` is only a problem if the image's CUDA runtime is
  incompatible. Installing it and importing or using it are different steps;
  FlagAudio's tests may only use it on some paths.

## FlagAudio-side items to raise upstream

1. `contrast` has no accuracy test; add `tests/` coverage with `@pytest.mark.contrast`.
2. `inverse_spectrogram` is tested but not listed in `conf/operators.yaml`.
3. Dependency declarations (`cupy-cuda12x`, `torchaudio`, `flag_gems`, `flagtree`)
   should be reviewed against the images once the first run shows what is
   installed; options include moving cupy to the `nvidia` extra or
   `[tool.uv].exclude-dependencies`.
4. Add vendor extras (or document image-provided dependencies) for metax,
   hygon, thead, kunlunxin and enflame before those backends are enabled.

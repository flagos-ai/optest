# Repository Agent Guide

This is the canonical agent guide for the repository. The repository contains
the shared FlagOS operator-test scheduler and report tools. Read `README.md`
for the user-facing package and migration overview.

## Layout

- `src/flagos_optest/` is the Python package and contains the scheduler,
  report commands, HTML assets, and vendor GPU-check scripts.
- `.github/configs/repos.yaml` selects target repositories and their backends.
- `.github/configs/backends/` contains shared hardware settings.
- `.github/workflows/ops-test.yaml` runs the centralized matrix workflow.
- `pyproject.toml` defines the package, report/label commands, and vendor GPU
  check console scripts.

## Commands

Build and inspect artifacts with an isolated environment:

```bash
python -m build
python -m pip install dist/flagos_optest-*.whl
flagos-optest --help
flagos-add-labels --help
flagos-psum-text --help
flagos-psum-html --help
flagos-psum-web --help
```

For source-tree smoke tests, use `python src/flagos_optest/<script>`.
Full scheduler runs require the target repository's runtime stack and pytest
plugins; do not add those heavyweight target dependencies to this wheel.

## Incremental PR Process

Keep the packaging migration in small, independently reviewable PRs:

1. Migrate `tools/` to `src/flagos_optest/` and update package/config paths.
2. Install the optest checkout in the workflow and use installed console
   scripts for scheduling, labels, reports, and GPU checks.
3. Make the scheduler accept an optional target directory, default to the
   current directory, and update workflow working-directory handling.

Use PR #2 as the history for project-agnostic command behavior and PR #4 as
the history for wheel packaging. Do not mix a broad source-layout migration,
workflow behavior change, and CLI semantic change in one PR.

## Repository Onboarding

When adding a repository to `.github/configs/repos.yaml`, also add its Python
import name and repository display name to `_KNOWN_LIBS` in
`src/flagos_optest/run_tests.py`. The runtime probe uses this list to import the
library and record its name, version, vendor, and device metadata under `env`
in `summary.json`. Keep the repository configuration and probe list in sync so
new libraries are represented in test results.

## Vendor and Backend Onboarding

First determine whether the change adds hardware for an already-supported
vendor or introduces a genuinely new vendor. A new hardware backend for an
existing vendor normally reuses the vendor key, GPU probe, and metadata parser;
do not duplicate those entries. It may still have a distinct FlagTree
distribution when its backend or toolchain differs.

For every new hardware backend:

1. Add `.github/configs/backends/<hardware>.yaml` with the normalized `vendor`,
   runner label, container configuration, device access, `test_env`,
   `output_base_dir`, and any exceptional hardware-level dependencies. When
   FlagTree publishes a compatible backend wheel, add it under `deps` using the
   exact distribution name as the key, with its full default `version`,
   `index_url`, `priority: 100`, `no_deps: true`, and
   `target: /opt/flagtree`. Omit that package when no
   compatible distribution exists; the workflow then retains the
   image-provided `/opt/flagtree` tree.
2. Add the backend under `backends` for each applicable repository in
   `.github/configs/repos.yaml`, plus repository-specific image overrides only
   when the shared backend image is unsuitable.
3. Ensure the target repository exposes an optional-dependency group whose name
   matches the lowercase vendor key reported by `flagos-gpu-check`. The workflow
   selects that group automatically.
4. Check FlagTree's `packaging/flagtree/backends.yaml` for a backend-specific
   wheel distribution. If it introduces a distribution name not already
   present, add that exact name to `_FLAGTREE_DISTRIBUTIONS` in
   `src/flagos_optest/run_tests.py`; backend names, vendor keys, and Python
   import names are not interchangeable here. The probe reports the wheel
   version and, when `Project-URL` contains a valid `Source-Commit` URL, appends
   the first eight commit characters as `<version>_<sha8>`. Release wheels named
   `flagtree`, or daily wheels without that metadata, retain the plain
   distribution version. Update `tests/test_run_tests_coverage.py` whenever the
   distribution list or metadata behavior changes. Confirm that the exact
   default version configured in the backend YAML exists in its configured
   index.
5. Update the backend inventory in `README.md` and `README.zh-CN.md`. If the
   hardware participates in NVIDIA baseline comparisons, also update
   `src/nv_baseline/hardware_specs.json` and its focused tests.

For a genuinely new vendor, also update all vendor registries and probes:

1. In `src/flagos_optest/gpu_check.py`, add the vendor-specific environment,
   detect and memory-sampling implementations, the `VENDORS` entry, a verified
   `/dev`-node rule in `_device_present`, and the correct position in
   `VENDOR_ORDER`. Check command and device-node collisions before choosing the
   order; several vendor stacks provide NVIDIA- or ROCm-compatible shims.
2. In `src/flagos_optest/gpu_metadata.py`, add the normalized display name,
   management command, runtime roots/environment variables, model pattern, and
   any vendor-specific driver or runtime-version parsing.
3. Add or update unit coverage in `tests/test_gpu_check.py`,
   `tests/test_gpu_check_coverage.py`, `tests/test_run_tests_coverage.py`, and
   metadata-focused tests as applicable. Capture sanitized output from real
   hardware in `tests/fixtures/gpu_check/<vendor>.json`, register it in the
   fixture README, and let `tests/test_gpu_check_live.py` replay it. If hardware
   access is not yet available, document that limitation and keep synthetic
   parser coverage until a live capture can be added.
4. Update the supported-vendor, runtime, metadata, and backend tables in both
   READMEs, plus any maintained vendor inventory comments in
   `.github/workflows/ops-test.yaml`.

The FlagGems runner-local operator-list paths and persistent package-cache paths
are derived from the normalized vendor key, so they normally require no code
branch for a new vendor. Verify that the runner supplies
`/data/flaggems/<vendor>/ops_include.txt` and/or `ops_exclude.txt` when those
lists are desired, and that its backend `output_base_dir` is durable. Run the
full test suite after onboarding; this repository requires 100% statement and
branch coverage.

## Container Dockerfile dependency and ABI policy

Treat dependency metadata as the default source of the Python closure for every
Dockerfile below `container/`, including new files and any later modification to
an existing file. Do not use `--no-deps` on an application, vendor adapter,
FlagGems, vendor kernel wheel, or test extra merely to preserve the base
environment. Install with dependencies enabled and pass a reviewed `--excludes`
file containing only packages that the image deliberately owns elsewhere. These
rules also apply when the Dockerfile change is made as part of related workflow,
backend configuration, or documentation work.

Apply these checks whenever a `container/` Dockerfile is added or changed. The
torch and FlagTree-specific checks apply to every image that uses those stacks,
not only vLLM:

1. Inspect `Requires-Dist` for both vLLM and its vendor adapter before selecting
   torch. The adapter's exact torch build and local ABI tag take precedence over
   an unrelated runtime image or upstream vLLM default. Pin torchvision,
   torchaudio, torchcodec, flash-attn, and every compiled extension to builds
   made for that same torch major/minor and vendor ABI. Import them on the target
   runner; version-name similarity alone is not an ABI check.
   A FlagOS requirement with a `+flagos` local version (for example
   `vllm==0.32.0+flagos`) is the FlagOS empty wheel: it supplies the vLLM Python
   package and generic dependency metadata while the vendor adapter supplies the
   hardware implementation. Keep dependency resolution enabled for that empty
   wheel so its generic runtime closure is installed. A vLLM wheel from a public
   mirror without `+flagos` must not be assumed empty. Inspect its metadata and
   wheel contents, perform a clean resolver dry run, and confirm that it neither
   embeds nor pulls an incompatible CUDA or vendor stack before using it.
2. FlagTree replaces Triton. Install FlagTree into `/opt/flagtree`, prepend that
   directory to `PYTHONPATH`, exclude the `triton` distribution from dependency
   resolution, and verify that `import triton` resolves below `/opt/flagtree`. A
   metadata checker may report Triton missing because the providing distribution
   is named FlagTree; record that as the intentional exception.
3. Keep excludes minimal and auditable. Every excluded package must be installed
   explicitly elsewhere in the Dockerfile, supplied by a documented base path,
   or rejected for a stated incompatibility. Never exclude an absent package:
   `uv` skips it silently and the image then loses its transitive closure.
   Group the excludes in the Dockerfile or PR description by ownership: (a) the
   torch ABI family (`torch`, torchvision, torchaudio, torchcodec, NumPy, and
   compiled torch extensions), (b) the FlagTree overlay (`triton`, `flagtree`,
   and the exact backend distribution such as `flagtree-metax`), (c) explicit
   vendor kernels and communication libraries, (d) known incompatible metadata
   requirements for which no usable wheel exists, and (e) foreign-vendor wheels
   that must never enter the image (for example NVIDIA NCCL in a MACA image).
   Record the installed version or the stated exception for every name.
4. A Python-free base supplies no Python closure. Enable dependency resolution
   for exact vendor pins so packages such as networkx, z3-solver, pybind11,
   msgpack, storage clients, and FlagGems' PyYAML/SQLAlchemy requirements are
   reconstructed from package metadata. `--no-deps` is reserved for the
   `/opt/flagtree` staging exception and another explicitly documented leaf-wheel
   exception whose complete closure is already verified. When any other
   `--no-deps` exception is unavoidable, explain next to the install why it is
   required, identify exactly where every dependency comes from, and repeat the
   exception plus its import/metadata validation in the PR description.
5. Keep runtime verification out of standalone Dockerfile build layers. Do not
   add `RUN python ...` import, package-version, custom-op, platform, or device
   probes to `container/<app>/*.Dockerfile`; `docker build` has no vendor device
   and those checks duplicate the hardware-aware verification path. Add or update
   the matching `app/vendor` case in `.github/workflows/container-build.yaml`'s
   `Verify image (import-only)` step instead. That workflow supplies the
   backend's device options and host mounts, runs under the image's login-shell
   environment, and gates an optional push when `verify=true`.
6. Verify the final image on vendor hardware through that workflow step. Assert
   the torch version, exact FlagTree and FlagGems pins, vendor platform or custom-op
   registration, compiled-extension imports, and device availability. Do not merely
   print `torch.cuda.is_available()` (or the vendor equivalent); assert that it is
   true.
7. For every Dockerfile addition or update, export `importlib.metadata` package/version
   snapshots from the old and new images, generate the complete added/removed/
   changed package diff, and include it in the PR description. Call out intentional
   metadata exceptions, dependency-policy changes, and the exact runner validation
   performed so reviewers can distinguish explicit pins from resolver changes.
   The PR description must also list the complete protected ABI/excludes matrix,
   including packages whose versions did not change, and identify which FlagTree
   distribution provides the `triton` import. Reviewers must be able to map every
   exclude to an explicit package/version or documented exception without reading
   resolver logs.

## FlagTree Install Convention (`/opt/flagtree`)

FlagTree is the Triton fork the FlagOS runtime base images ship and activate from
`/opt/flagtree` on `PYTHONPATH`. **Every** install of a FlagTree distribution
(`flagtree` or any `flagtree-*` backend wheel), in a Dockerfile or a workflow,
MUST replace that `/opt/flagtree` tree through the staging-and-swap pattern below
— never a plain `pip`/`uv pip install` into the active site-packages. A
site-packages install is silently shadowed by the base tree already first on
`PYTHONPATH`, so the pin never takes effect. This rule applies to every image
built `FROM` a FlagOS base, unless that image explicitly documents that it does
not use `/opt/flagtree`. It is the same mechanism the ops-test
`Upgrade configured packages (FlagTree, FlagGems)` step uses from the backend
YAML's `target: /opt/flagtree`; see `## Configured Package Upgrades`.

Stage into `/opt/flagtree.new` and replace the live tree only after every install
succeeds, so a failed install leaves the old `/opt/flagtree` intact. Stack
multiple vendors by installing each into the **same** `.new` directory before the
single swap:

```bash
# Portable (pip) form — the reusable recipe. Two different-vendor FlagTree wheels
# staged into one tree, then swapped in atomically.
rm -fr /opt/flagtree.new
pip install --no-deps --no-cache-dir --index-url=https://resource.flagos.net/repository/flagos-pypi-hosted/simple --target /opt/flagtree.new flagtree==0.7.1a1+xpu3.6
pip install --no-deps --no-cache-dir --index-url=https://resource.flagos.net/repository/flagos-pypi-hosted/simple --target /opt/flagtree.new flagtree==0.7.1a1+iluvatar3.6
rm -fr /opt/flagtree && mv /opt/flagtree.new /opt/flagtree
```

The in-CI / Dockerfile equivalent uses `uv` with the same flags (ops-test.yaml
and the standalone container Dockerfiles do this):

```bash
rm -fr /opt/flagtree.new
uv pip install --python "$(command -v python3 || command -v python)" \
    --no-cache --no-deps \
    --index-url "<INDEX_URL>" --allow-insecure-host resource.flagos.net \
    --target /opt/flagtree.new "<flagtree-dist>==<version>"
rm -fr /opt/flagtree && mv /opt/flagtree.new /opt/flagtree
```

Then make `/opt/flagtree` win over any base tree by putting it first on
`PYTHONPATH`: a Dockerfile adds `ENV PYTHONPATH=/opt/flagtree:${PYTHONPATH}`; a
workflow prepends it and writes the result to `GITHUB_ENV`.

Notes:

- `resource.flagos.net` is a `.net` host reached directly (no overseas proxy).
  Carry `--trusted-host resource.flagos.net` (pip) or
  `--allow-insecure-host resource.flagos.net` (uv) on any step that reaches it.
- The distribution name is backend-specific — `flagtree-hcu-dtk2610` (Hygon
  dtk2610 vLLM), `flagtree-hcu` (Hygon dtk2604 sglang / megatron), `flagtree-ppu`
  (T-Head), `flagtree-mthreads-musa5-3-0` (MThreads), `flagtree-ascend-cann9-2-1`
  (Ascend cann9.2.1), `flagtree-enflame` (Enflame tops1.9.29), other
  `flagtree-<vendor>` daily wheels, or a bare `flagtree` hosted release —
  but all provide the same `flagtree`/`triton` import. Always install `--no-deps`:
  the base already supplies FlagTree's runtime requirements.
- In a Dockerfile, do NOT name the pin ARG `FLAGTREE_VERSION`. The FlagOS bases
  ship a pip hook that, when a `FLAGTREE_VERSION` env var is set, tries to install
  bare `flagtree==<ver>` from the base's vendor/hosted index and aborts the build
  when it is absent there. Docker leaks every ARG into later `RUN` steps as an env
  var, so that name fires the hook on the first `pip install`. Use `FLAGTREE_PIN`.

## FlagGems overlay

FlagGems (`flag-gems`, import `flag_gems`) is the companion re-pin to FlagTree: a
container image built `FROM` a FlagOS base can replace the base image's bundled
`flag_gems` with a pinned FlagOS daily build, installed the same way the ops-test
`Upgrade configured packages (FlagTree, FlagGems)` step installs `flag-gems`
(`priority: 200`, `no_deps: true`).

Unlike FlagTree, `flag_gems` is NOT a `/opt/flagtree` tree. It is an ordinary
`py3-none-any` site-packages distribution, so it installs directly into the
active environment with no `PYTHONPATH` juggling. Any standalone Dockerfile
that installs FlagGems must enable dependency resolution and exclude only its
image-owned ABI stack:

```dockerfile
ARG FLAGGEMS_PIN=5.6.0.dev20261216
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-url "${FLAGOS_DAILY_INDEX_URL}" \
        --extra-index-url "${EXTRA_PYPI}" \
        --allow-insecure-host resource.flagos.net \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-abi-excludes.txt \
        "flag-gems==${FLAGGEMS_PIN}"
```

- Keep torch, NumPy, Triton/FlagTree, and vendor compiled wheels in the reviewed
  excludes file. Let FlagGems metadata install generic dependencies such as
  packaging, PyYAML, and SQLAlchemy. This is required on Python-free bases and
  also prevents a runtime image from hiding undeclared Dockerfile assumptions.
- The central configured-package overlay may retain `no_deps: true` only when it
  overlays a complete runtime image whose FlagGems closure has already been
  verified. That workflow exception does not apply to a standalone image being
  reconstructed from a lower-level or Python-free base.
- `flag-gems` is a FlagOS package, so it comes from `flagos-pypi-daily` on
  `resource.flagos.net` (`FLAGOS_DAILY_INDEX_URL`), reached directly with
  `--allow-insecure-host resource.flagos.net`. Bump `FLAGGEMS_PIN` for a newer
  daily wheel; keep it in step with the FlagTree pin for the same runtime.
- Apply it on the vLLM images (which also pin FlagTree) and on SGLang images
  that explicitly inherit the matching vLLM overlay pins. The Hygon DTK 26.10
  SGLang image and the new MetaX, MThreads, Ascend, Enflame, and T-Head SGLang
  images pin FlagGems. The older Hygon DTK 26.04 SGLang and Enflame / Hygon
  Megatron images keep the base FlagGems unless their Dockerfile says otherwise.

## Mirror conventions

Container builds split package fetches into two lanes by **who owns the package**,
so FlagOS artifacts stay authoritative while everything else comes from fast China
mirrors:

- **FlagOS packages** — `flagtree` / `flagtree-<vendor>`, `flag-gems`, and the
  `*+flagos` repacked wheels (`vllm==…+flagos`, `sglang==…+flagos`,
  `compressed-tensors==…+flagos`) — always install from `resource.flagos.net`
  (`FLAGOS_DAILY_INDEX_URL`, `FLAGOS_HOSTED_INDEX_URL`, or a per-vendor
  `FLAGOS_<VENDOR>_INDEX_URL`; see "Vendor package indexes" in
  `container/README.md`). It is a `.net` host reached directly, so carry
  `--allow-insecure-host resource.flagos.net` (uv) / `--trusted-host` (pip) on
  those steps.
- **Everything else** — generic pure-Python deps, the uv bootstrap, apt system
  packages — comes from a China mirror, never an overseas proxy.

Three shared build-args carry the mirror choice; override any with `--build-arg`:

- `EXTRA_PYPI` — the China PyPI mirror used as the uv/pip `--index-url` for generic
  deps and as the `--extra-index-url` alongside a FlagOS/vendor index. vLLM images
  default to `https://mirrors.aliyun.com/pypi/simple`; the hygon / enflame sglang /
  megatron images default to `https://mirrors.cloud.tencent.com/pypi/simple`.
- `FLAGOS_<VENDOR>_INDEX_URL` / `FLAGOS_DAILY_INDEX_URL` / `FLAGOS_HOSTED_INDEX_URL`
  — the `resource.flagos.net` PEP 503 indexes for FlagOS packages.
- `APT_MIRROR` — the apt hostname swapped in for `archive.ubuntu.com` /
  `security.ubuntu.com` / `ports.ubuntu.com`, defaulting to
  `mirrors.tuna.tsinghua.edu.cn` (tencent/aliyun apt mirrors work too). The rewrite
  is a best-effort, non-fatal `sed` over the image's apt sources that swaps only the
  host and so preserves the `/ubuntu` and `/ubuntu-ports` suffixes — it works on
  both x86 and aarch64 bases and falls back to the image's own sources if their
  layout is unexpected:

  ```dockerfile
  ARG APT_MIRROR=mirrors.tuna.tsinghua.edu.cn
  RUN set -eux; \
      for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do \
          [ -f "$f" ] || continue; \
          sed -i -E "s#(archive|security|ports)\.ubuntu\.com#${APT_MIRROR}#g" "$f" || true; \
      done; \
      apt-get update; apt-get install -y --no-install-recommends <pkgs>; rm -rf /var/lib/apt/lists/*
  ```

A non-`resource.flagos.net` vendor index (e.g. hygon's DTK nightly on
`pypi.sourcefind.cn`, or the Huawei Ascend variant index on `huaweicloud.com`)
keeps its own host and ARG; being a `.cn` host it is likewise reached directly.
Keep these consistent with `container/README.md` ("Vendor package indexes" and
"Keeping base torch/numpy/triton").

## uv download timeout for container builds

Every standalone container Dockerfile (`container/<app>/*.Dockerfile`) sets
`ENV UV_HTTP_TIMEOUT=600` near the top so all its `uv pip install` steps inherit
it. uv's 30s default per-request timeout is too short for the large vendor /
FlagOS wheels these images download from loaded vendor indexes, which otherwise
fail with `network timeout (current value: 30s)`. Keep this ENV when adding a new
container Dockerfile. It does not cure a mid-transfer connection reset (uv still
reports that as a timeout, now at 600s) — that is a transient runner-network
failure, so re-dispatch the build rather than raising the number. See
`container/README.md` ("uv per-request download timeout").

## Build-time proxy for container builds

The `container-build.yaml` build job runs on a vendor's self-hosted runner, and
those runners reach the outside network through a configured egress proxy. GitHub
Actions does not load that proxy into the job environment, so `docker build`
previously ran with an empty proxy and every apt / uv / pip step that needed an
external host could fail (the MetaX torch rollback wheel timed out from
`repos.metax-tech.com` this way). The build step therefore sources the
runner-local file `/etc/actions-runner-proxy.env` -- present on every runner,
holding `http_proxy` / `https_proxy` / `no_proxy`, with credentials in the proxy
URL -- and relays those values into the build.

Rules to preserve when changing this:

- Relay the proxy as **name-only** `--build-arg http_proxy` (no `=value`), for the
  lowercase and uppercase trio, under `set +x`. Name-only makes `docker build`
  read each value from the environment, so the credential-bearing URL never
  reaches the log or the command line. The proxy vars are Docker predefined ARGs,
  scrubbed from the image and `docker history`; the Dockerfiles still declare the
  lowercase trio with empty defaults to document them. Never bake the proxy as
  `ENV`, and never COPY the env file into the image.
- Keep every China-reachable host off the proxy regardless of the file's own
  `no_proxy`: the internal BAAI / FlagOS hosts (`harbor.baai.ac.cn`,
  `resource.flagos.net`, `.baai.ac.cn`, `.flagos.net`, localhost) and the China
  vendor / mirror indexes the Dockerfiles pull from -- any `.cn` host plus the
  `.com` vendor mirrors (`.metax-tech.com`, `.mthreads.com`, `.tencent.com`,
  `.aliyun.com`). An active proxy is the runner's OVERSEAS egress, so routing a
  China wheel through it is slow and failure-prone; metax / hygon / mthreads pull
  every wheel from China and build fully direct, and only the FL path's public
  PyPI uses the proxy.
- This does not change the mirror-lane policy above (which index each package uses,
  and the direct `.cn` / `.net` indexes); it only lets the build inherit the
  runner's own egress so overseas indexes are reachable. A missing or unreadable
  env file falls back to no proxy (direct): the file can be root-owned and
  unreadable by the runner user (seen on the metax C550 runner), so that build
  runs direct -- correct there, since metax has no overseas download.

Keep this in sync with the "Build-only workflow" section of `container/README.md`
and the shared proxy comment every standalone Dockerfile carries.

## Configured Package Upgrades

The `Upgrade configured packages (FlagTree, FlagGems)` step runs after optest
installation and before GPU detection. Its generic `deps` configuration is
resolved independently for each exact package key, in this order from lowest
to highest precedence:

1. `defaults.deps` in `.github/configs/repos.yaml`, for all repositories and
   enabled backends.
2. `deps` in `.github/configs/backends/<backend>.yaml`, for that hardware
   backend in every repository where it is enabled.
3. `repos.<repo>.deps.default`, for every enabled backend of one repository.
4. `repos.<repo>.deps.<backend>`, for one repository/backend combination.

Merge the same package field-by-field; do not replace the whole package map.
A field omitted by a later layer retains its inherited value. The final
`enabled` value controls inclusion and has these exact rules:

- When no layer sets `enabled`, it defaults to `true`.
- A later explicit `enabled: false` disables an inherited package.
- An inherited `false` remains false through later layers that omit the field.
- Only a later explicit `enabled: true` re-enables an inherited disabled
  package. Therefore, the last explicit `enabled` value wins.

Package enablement is separate from `repos.<repo>.backends.<name>.enabled`.
The workflow removes a disabled backend from the matrix before resolving
packages, and a package-level `enabled: true` cannot re-enable that backend.
After disabled packages are removed, install order is ascending `priority`
(default `1000`) and then package name for equal priorities. Installation order
does not affect configuration precedence.

The package name is the mapping key. `version` produces `package==version`; an
omitted version installs the bare package. `display_name`, `enabled`,
`priority`, and `version` are workflow control fields. Every other field maps
from snake_case to a `uv pip install --kebab-case` option:
booleans add the flag only when true, scalar values add an option/value pair,
and lists repeat the option. An omitted `index_url` keeps the workflow-selected
package index; an explicit index remains command-local.

Use the exact same package key in every layer that overrides it. The workflow
does not normalize hyphens and underscores while merging configuration, even
though Python package installers may treat those spellings as the same
distribution. Do not create two central entries for alternate spellings.

The control fields have narrow responsibilities:

- `display_name` is a log label only. It does not change package identity,
  imports, precedence, or install order. It defaults to the package key.
- `priority` is an integer install-order key. Lower values run first, the
  default is `1000`, and equal values sort by package key. It does not affect
  the four-layer configuration precedence.
- `enabled` defaults to true after merging and follows the last explicit value.
- `version` creates an exact `package==version` requirement. Omitting it uses
  the bare package requirement and may retain an already-satisfied install.
- `target` is both the uv `--target` value and the managed replacement path. It
  must be a normalized, specific absolute path such as `/opt/flagtree`.

A package with `target` is installed into `<target>.new`; only a successful
install may replace the existing target. Targets must be normalized, specific
absolute paths. Keep removal failures fatal, update `PYTHONPATH` after a
successful replacement, and verify a pinned version through `ACTIVE_PYTHON`.
Never remove the old target before staging succeeds.

### Dependency ownership and configuration recipes

Repository-owned dependencies normally belong in the target repository, not
in optest configuration:

- `[project].dependencies` owns requirements used on every backend.
- `[project.optional-dependencies].test` owns common test-only requirements.
- A normalized vendor extra such as `nvidia`, `ascend`, or `kunlunxin` owns
  backend/vendor-specific requirements. The workflow selects the detected
  vendor extra automatically.
- `[tool.uv].exclude-dependencies` is reserved for packages intentionally
  supplied by every applicable runtime image or by the shared configured
  environment. Exclusion prevents target resolution from changing that
  package, so verify that a compatible version is already present.

Central `deps` is for shared test-environment preparation: packages used by
multiple repositories, packages needed globally, hardware defaults shared by
repositories, and exceptional repository/backend policy that cannot live in a
target project. Do not duplicate a target repository's dependency contract in
optest merely to make CI pass; fix that repository's `pyproject.toml` instead.

Use these central locations when an exception is justified:

```yaml
# Every enabled backend of every repository.
defaults:
  deps:
    shared-helper:
      version: 1.2.3
      priority: 300

# Every repository that enables H800.
# .github/configs/backends/H800.yaml
deps:
  nvidia-shared-helper:
    version: 2.0.0

# One repository, or one repository/backend combination.
repos:
  SomeRepo:
    deps:
      default:
        repo-ci-exception:
          version: 3.0.0
        shared-helper:
          enabled: false      # exclude from every SomeRepo backend
      H800:
        h800-ci-exception:
          version: 4.0.0
        nvidia-shared-helper:
          enabled: false      # exclude only from SomeRepo/H800
```

An explicit `enabled: true` in a more specific layer can re-enable an inherited
disabled package. It cannot re-enable a backend disabled under
`repos.<repo>.backends.<name>.enabled`; backend filtering occurs first.
Use `repos.<repo>.backends.<name>.enabled: false` to remove the entire backend
job. Use `repos.<repo>.deps.<name>.<package>.enabled: false` to skip only one
package while keeping that repository/backend test job.

### Environment installation order

Keep dependency behavior aligned with the workflow's actual phases:

1. The backend container image supplies the initial environment.
2. The optest checkout is installed.
3. Merged central packages are installed in `priority`, package-key order.
4. GPU detection selects the target vendor extra.
5. The target project is installed editable with its base dependencies plus
   the `test` and detected-vendor extras. This is the last resolution phase.

For packages installed into the active Python environment, target-project
requirements have final authority but uv installs incrementally. An exact pin
or constraint replaces an earlier incompatible image/central version; a
currently installed version that already satisfies the target requirement may
be retained. If the target project itself has the same distribution name as an
installed wheel, its editable install becomes active; disable the redundant
central package, as the `FlagGems` repository does for `flag-gems`. A package
listed in `[tool.uv].exclude-dependencies` is omitted from target resolution,
so the image/central version remains active.

Do not treat `priority` as a dependency-conflict resolver. It orders central
install commands only; the target install always runs afterward. Also treat
`target` packages separately: they live outside the active environment and are
activated through a prepended `PYTHONPATH`, so a same-name active-environment
distribution can coexist and may not override the target directory. Avoid that
combination unless it is deliberate and tested.

FlagTree remains a configured-package specialization. Its backend package uses
`priority: 100` and `target: /opt/flagtree`. The backend YAML is the sole
version source: the workflow-dispatch form has no FlagTree version override and
the matrix builder does not query package indexes. When changing a pin, update
that backend's exact `version` and confirm it exists at `index_url`.

FlagGems is the global default package with `priority: 200`, so FlagTree is
installed first. The `FlagGems` repository disables its inherited `flag-gems`
package under `deps.default` because its checkout is installed editable later.
FlagGems inherits the shared 910B CANN 9.2.1, Iluvatar CoreX 5.0.1, T-Head PPU
2.2.1, and AMD ROCm 7.2.4 runtime images, together with their configured
FlagTree packages. Cambricon retains image-provided FlagTree because its
backend has no configured FlagTree package.

When changing this flow, keep the resolution rules synchronized in
`.github/configs/repos.yaml`, both READMEs, and this guide. Tests must cover all
four layers, field inheritance, default enablement, disable inheritance,
explicit re-enablement at every later layer, final disablement at every later
layer, backend-level disablement, priority ordering, and the package-name
tie-breaker, fixed FlagTree version selection, and safe target replacement.

## FlagGems Per-Vendor Operator Lists

The operator-test step in `.github/workflows/ops-test.yaml` probes runner-local
operator lists when, and only when, the target repository is `FlagGems`. The
probe is vendor-agnostic: it uses `FLAGOS_GPU_VENDOR` (the vendor reported by
`flagos-gpu-check`, already lowercase, e.g. `cambricon`) in the path, so each
vendor discovers its own files on its own runner with no hardcoded per-vendor
branch.

- Include list: `/data/flaggems/<vendor>/ops_include.txt` -> `--op-list-file`.
- Exclude list: `/data/flaggems/<vendor>/ops_exclude.txt` ->
  `--exclude-op-list-file`.
- Each file is optional; a missing file is skipped and never fails the step.
- A `ops` input other than `all` overrides the include probe, and an explicit
  `exclude_ops` input overrides the probed exclude file, matching the scheduler
  priority `--ops > --op-list-file` and `--exclude-ops > --exclude-op-list-file`.
- The step logs the probed paths, hit/miss for each, and the final operator and
  exclusion arguments for debugging.

When changing this logic, keep it FlagGems-only so other repositories keep the
default `--stages all` selection, and update the matching sections in
`README.md` and `README.zh-CN.md`.

## Persistent Package Cache

The `build-matrix` step in `.github/workflows/ops-test.yaml` derives a durable,
per-vendor package cache from each backend's `output_base_dir` and injects it
into the job `test_env`. This keeps large vendor wheels (for example `vllm`,
`flashinfer-cubin`) on the runner between runs so only version or URL changes
trigger a re-download. The cache is keyed by vendor only, not by repository:
different target repositories on the same vendor install nearly identical vendor
packages, so a single per-vendor cache lets them share one set of wheels.

- `UV_CACHE_DIR` = `<output_base_dir>/uv-cache/<vendor>`.
- `PIP_CACHE_DIR` = `<output_base_dir>/pip-cache/<vendor>`.
- `UV_LINK_MODE` defaults to `copy` so the cache and the venv can live on
  different filesystems without hardlink failures.
- The optest-install step must ensure `uv pip show --target` is supported
  (known baseline `uv 0.11.30`). For an older image-provided binary, try
  `uv self update 0.11.30` first so `UV_CACHE_DIR` is reused, then fall back to
  the existing pip index retry with `uv>=0.11.30` so `PIP_CACHE_DIR` is reused.
  After pip fallback, prepend the active Python scripts directory to `PATH` and
  persist it through `GITHUB_PATH`; do not leave an older `uv` first on `PATH`.

Notes for debugging and future changes:

- `output_base_dir` comes from the backend config under
  `.github/configs/backends/`. It is `/data/github-outputs` on every runner.
- The cache keys on package version plus wheel URL/hash. A cold (first) run
  downloads and populates the cache; warm (later) runs reuse it and skip the
  network. A version bump re-downloads only the changed package.
- The optest, FlagTree, and target-dependency install steps use normal
  `uv pip install` output. All three print a `[Cache debug]` report: the
  `UV_CACHE_DIR`/`PIP_CACHE_DIR`/
  `UV_LINK_MODE` values, the relevant `UV_`/`PIP_`/vendor env vars, and a
  COLD/WARM state with the cache size and file count before and after install.
  Grep the job log for `[Cache debug]` and `uv cache state:` to confirm a run
  hit the local cache instead of the network.
- Vendor-specific system packages and runtime preparation belong in the
  application image that needs them; do not run per-vendor install scripts or
  workarounds repo-wide from `ops-test.yaml`.
- Vendor-specific `test_env` variables in the backend config (for example
  `FLAGTREE_BACKEND`, `MACA_DIRECT_DISPATCH`, `GEMS_VENDOR`, `XPU_EVENT_KL3_ENABLE`)
  are preserved; the cache vars are merged on top without dropping them.

When changing the cache derivation, keep it keyed on `output_base_dir` and
`vendor` (not repository) so vendors share one cache across repositories, and
update the matching sections in `README.md` and `README.zh-CN.md`.

## NV Baseline Incremental Refresh

`.github/workflows/nv_baseline.yaml` refreshes a published baseline
(`data/op_<short>_perf_baseline.json`) instead of rebuilding it. Its `mode`
dispatch input selects how:

- `incremental` (default) re-collects only operators that are absent from the
  committed baseline, and carries every other published entry into the new
  output unchanged. The produced file is therefore the merged, complete
  baseline. Each entry still records the `label` (the framework version it was
  collected against) for provenance, but `plan_refresh` does not compare it:
  presence in the baseline is the whole decision. A framework upgrade
  therefore re-collects nothing on its own - force it with `full` mode, or by
  deleting the entries to redo.
- `full` ignores the committed baseline and re-collects every selected
  operator, the behavior before the modes existed.

The `max_ops` dispatch input (`--limit` on both collectors) caps how many
operators one run collects and defers the rest, for a library too large for a
single job: FlagGems has 1193 operators, and at 200 per run six runs cover it.
Deferred operators stay absent from the baseline, which is exactly what makes
the next run with the same inputs continue where the previous one stopped; a
re-run after a crash resumes rather than repeating. The split is deterministic
(candidates are sorted), so successive runs neither overlap nor skip. It
requires `incremental` mode and `auto_update` - the batch has to be committed
for the next run to see it done - and `plan_refresh` rejects a limit in `full`
mode, which ignores the baseline and would re-collect the same first `limit`
operators every run. The plan records `limit` and `deferred` in
`status.json`, and the workflow summary says how many operators and runs are
left.

The decision lives in one place, `src/nv_baseline/baseline_refresh.py`
(`plan_refresh`), which both the single-card collector and the multi-GPU
scheduler call; neither re-implements the comparison. It also owns
`detect_label`, the probe for the framework version (`vllm`, `sglang`,
`deepspeed`) that each operator entry is labeled with. Add a framework to
`LABEL_FRAMEWORKS` there, not in the collectors.

`IGNORE_LOCAL_VERSION` is **not currently implemented**: label comparison was
removed from `plan_refresh` in #76 along with `IGNORE_LOCAL_VERSION` itself and
the `local_version_ignored` reporting, so the paragraph below describes a
mechanism the code no longer has, and nothing re-collects on a version change.
Decide whether label comparison should come back before relying on any of it.
The description is kept because the DeepSpeed problem it solved is real and
will return with the comparison.

`IGNORE_LOCAL_VERSION` in that module was a **temporary workaround**, holding
`deepspeed`: its entries are compared on the public version only, with
the PEP 440 local segment dropped (`0.20.1+b5e0ba6` -> `0.20.1`). FlagTrain
installs DeepSpeed from an unpinned `git clone` of main (both the workflow step
and FlagTrain's `baseline/README.md` prescribe that), and DeepSpeed appends the
checkout's commit hash to its version, so without this every FlagTrain refresh
re-collected all 32 operators. The cost is that a DeepSpeed main commit which
does change a baseline kernel no longer triggers a refresh. Each affected run
prints a `[refresh] WARNING` line, the workflow summary raises a `::warning::`
annotation, and the published `_incremental.local_version_ignored` names the
operators and both builds. Pin the install to a fixed ref or a PyPI release
(DeepSpeed publishes plain versions) and then drop `deepspeed` from the set;
no other code changes.

Behavior worth preserving when changing this flow:

- An operator queued for re-collection whose collection produces nothing
  (failed, skipped, timed out) keeps its previously published entry and its old
  label, so a refresh never deletes a known-good operator and the next run
  retries it. `restored_after_failure` in the output's `_incremental` block
  records that.
- An incremental run that finds nothing stale collects nothing and runs no
  operator subprocess. The classify step grades that as a pass (it tells it
  apart from a crash by the recorded plan).
- `_environment` and `_scaling_factors` describe the machine a run measured on,
  so only a collecting child produces them. When no child reports them -- an
  incremental run with nothing stale, or one whose every queued operator died
  before flushing its own metadata -- `carry_over_metadata` takes them from the
  previous baseline and names the keys in `status.json`'s
  `incremental.carried_over_metadata`; a value a child did report always wins.
  Without that, a run that still republishes operators (retained or restored)
  would publish them with no provenance at all. The single-card collector is
  not affected: it writes both keys in the parent before collecting.
- Every write of the baseline goes through `publishable()`, which puts
  `_environment` and `_scaling_factors` at the top of the file in that order
  (identically in both modes) and keeps run-time bookkeeping out of the
  published data. Add a new provenance key to `PUBLISHED_FIRST` and a new
  run-time key to `DROPPED_FROM_PUBLISHED`, rather than ordering at a call
  site.
- The `data/` update step refuses to commit an incremental result that holds
  fewer operators than the file it replaces. Full mode stays exempt, since
  there a failed operator is intentionally absent and the commit is marked
  forced.
- The refresh plan (mode, label, collected, retained, per-operator decisions,
  `local_version_ignored`, `carried_over_metadata`) is recorded in the sidecar
  `${OUTPUT}.work/status.json` under `incremental`, which the workflow grades
  and summarizes from and uploads as an artifact. It is deliberately NOT in the
  published baseline, which carries measurements and provenance only. Keep any
  new bookkeeping key `_`-prefixed AND add it to `BOOKKEEPING_KEYS` in
  `baseline_refresh.py`. The prefix alone does not identify bookkeeping: a
  FlagGems operator is named after its aten overload and 31 of those start with
  `_` (`_conj`, `_aminmax`, `_linalg_svd`, ...), so `operator_entries` selects
  operators structurally - a dict carrying a `shapes` map, which every
  collected entry has - and excludes the named bookkeeping keys. Do not
  re-introduce a prefix test: while one was in place those operators were
  classified absent and re-collected on every incremental run, and the
  published-baseline label contract skipped them.

`tests/test_baseline_refresh.py` covers the planner, the scheduler path with a
stubbed collector subprocess, and the workflow's classify/update steps. The
published baselines are asserted to be fully labeled: an unlabeled operator
would make every refresh a full one.

## Conventions

- Preserve UTF-8 without BOM and Unix line endings.
- Write code comments in English.
- Prefer `rg` for repository searches and `apply_patch` for focused edits.
- Keep network proxy variables scoped to the command that needs GitHub or
  package-index access.
- Never use destructive Git commands to discard unrelated user changes.
- Include focused build/smoke validation in every migration PR.

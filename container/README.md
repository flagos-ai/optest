# Container Images

This directory contains optest-managed application container images for
vLLM, Megatron, and sglang across all supported vendor stacks.

Two build systems coexist here. Most of this document describes the **shared
system**: one ARG-driven `Dockerfile` per app, assembled from the central
`configs.yaml` by `gen_matrix.py` and driven by `app-image.yaml` (build +
serve/op verify + push). A newer **standalone per-vendor** system builds one
self-contained Dockerfile per vendor/backend/runtime with a build-only workflow
and import-only verification; see
[Standalone per-vendor Dockerfiles](#standalone-per-vendor-dockerfiles) at the
end. The two are independent — neither reads the other's config.

## Directory layout

```
container/
├── configs.yaml             Central config: platforms (vendor → backend → runtime); apps overlay
├── vllm/
│   ├── Dockerfile           Single Dockerfile for all vllm stacks
│   └── vllm-serve           Launcher script (sources vendor env, execs vllm)
├── megatron/
│   └── Dockerfile           Single Dockerfile for all megatron stacks
├── sglang/
│   ├── Dockerfile           Single Dockerfile for all sglang stacks
│   └── sglang-serve         Launcher script (execs sglang.launch.server)
├── scripts/
│   ├── gen_matrix.py        Generate GitHub Actions matrix from configs.yaml
│   └── verify_image.py      Op gate: per-operator check against verify/<repo>/<stack>.json
└── verify/
    ├── verify-vllm-backend.sh     Serve test + dependency matrix check for vllm
    ├── verify-sglang-backend.sh   Serve test + dependency matrix check for sglang
    └── <repo>/
        └── <stack>.json           Per-operator passing ops list
```

`<repo>` is the target repository name (e.g. `flaggems`).
`<stack>` is the stack key (e.g. `ascend-910b-cann9.0.0`, `nvidia-h800-cuda13.0`).
Example: `container/verify/flaggems/ascend-910b-cann9.0.0.json`.

## Workflow

`.github/workflows/app-image.yaml` builds, verifies, and optionally pushes
images. Trigger via workflow_dispatch with:

| Input | Description |
| --- | --- |
| `app` | `vllm`, `megatron`, `sglang`, or `all` |
| `stack` | Comma-separated stack keys (empty = all stacks for the app) |
| `push` | `true` to push to Harbor after the verify gate passes |

`image_version` is auto-computed as `YYYYMMDD-sha8` from the optest checkout;
it is not a manual input so every build is distinct and traceable.

## Stack key convention

Pattern: `{vendor}-{backend}-{runtime}{version}`, synced to the three fields
`flagos-gpu-check` reports: vendor, device (hardware model = backend), and
runtime + runtime_version. The backend segment is lowercased (Docker repo
paths must be lowercase); `matrix.backend` keeps its original case for the
backend-YAML lookup.

Embedding the backend keeps two hardware models that share one runtime
distinct — e.g. ascend 910B and a future 910C both on `cann9.0.0`, or enflame
S60 now and L600 later. Add a sibling backend under the same vendor.

Examples: `ascend-910b-cann9.0.0`, `metax-c550-maca3.10.1.11`,
`nvidia-h800-cuda13.0`

## Platform hierarchy in configs.yaml

The config is **platform-first**: a single `platforms` tree describes each
hardware runtime image once, and each app is an overlay admitted at a leaf.

```yaml
platforms:
  ascend:                              # L1 vendor = gpu-check vendor key
    910B:                              # L2 backend = gpu-check device
      cann9.0.0:                       #              = backends/910B.yaml stem
        base_image: harbor.baai.ac.cn/flagos-runtime/...   # L3 runtime+version
        flagtree_package: flagtree-ascend-cann9.0.0
        # optional platform-wide: env, apt, pip, flagtree_version,
        #                         flaggems_version, skip_build, existing_image
        apps:                          # key presence admits (app, platform)
          vllm:
            plugin_fl_version: "0.5.0.dev0_g814b6d3.d20261117"
          megatron: {}
          sglang: {}
```

The L2 backend key **must** equal the `.github/configs/backends/<backend>.yaml`
stem exactly — `gen_matrix.py` reads that file for the job's `runner_labels`
and `output_base_dir`, so each build reuses the backend's own runner.

App admission is by key presence: an app listed under a leaf's `apps:` map is
built for that platform; omit it to skip (e.g. thead builds `megatron` only).
`gen_matrix.py` merges leaf + per-app overlay field-by-field (overlay wins);
`env` is newline-joined (leaf then app), and `apt`/`uv` maps are merged with
overlay keys winning.

Field placement:

| Field | Level | Notes |
| --- | --- | --- |
| `base_image`, `flagtree_package` | leaf | identical across apps on that platform |
| `flagtree_version`, `flaggems_version` | leaf | override the global `components` defaults |
| `env` | leaf and/or `apps.<app>` | leaf = all apps; app = app-specific |
| `apt`, `uv` | leaf and/or `apps.<app>` | leaf = shared; app = app additions |
| `plugin_fl_version` | `apps.<app>` | vllm/sglang only |
| `flagcx_version` | `apps.vllm` | vllm only |
| `sgl_kernel_shim_version` | `apps.sglang` | sglang only |

Adding a second backend for the same vendor (e.g. a 910C leaf alongside 910B)
only requires a new entry under that vendor with its own `apps:` map.

## apt / uv escape hatch

`apt` and `uv` are **additive** escape hatches — they install on top of the
specialized FlagTree/FlagGems/app steps without reordering them. Both accept a
map (name → `null` for latest, or `{...}`) or a plain list of bare names. Every
Python install runs through `uv pip install`.

```yaml
        apt:                      # system packages via apt-get
          libgomp1:               # latest
          libopenblas-dev: {version: "0.3.21+ds-4"}
        uv:                       # extra Python packages via uv pip install
          some-helper:            # no index_url -> public pip mirrors
          extra-pkg: {version: "1.2.3", index_url: "https://..."}  # that index
```

apt packages install before the `uv` step; the Dockerfiles try Chinese mirrors
in order (tsinghua → aliyun → tencent → 163) and fall back to the image default
sources if all fail (mirrors are hardcoded in the Dockerfile, not configured
here). uv packages install after every specialized step, with
`-c /tmp/protect.txt` so the torch/runtime matrix stays pinned. Index routing
follows `index_url`:

- **No `index_url`** → installed from the public pip mirrors (same
  tsinghua → aliyun → tencent → 163 fallback order); the first mirror that
  resolves the package wins.
- **With `index_url`** → installed directly from that index (tencent as a
  dependency fallback). Use this for wheels not on the public mirrors — a
  vendor index (`flagos-pypi-<vendor>`) or the daily index.

Put `apt`/`uv` at the leaf for all apps on a platform, or under `apps.<app>`
for one app. Omit both when no extras are needed.

## Two-layer version model

- **Baked**: FlagTree / FlagGems / plugin-fl versions in `configs.yaml`
  are installed at docker build time. Update by rebuilding the image.
- **Hot-patch**: `ops-test.yaml`'s "Upgrade configured packages" step
  reinstalls a newer daily version at test time without a full rebuild.
  Use for minor bumps; bake a new image for breaking changes.

## Torch / runtime protection

The Dockerfiles generate `/tmp/protect.txt` from
`/etc/flagos/flaggems-constraints.txt` (written by the runtime base image)
plus a live `uv pip freeze` snapshot. Every `uv pip install` passes
`-c /tmp/protect.txt` so torch, triton, and other pinned runtime packages
are never replaced.

## BuildKit cache

Each `RUN --mount=type=cache` block is keyed by vendor package name and
points to `/root/.cache/uv` inside the container. Docker manages this
cache under the BuildKit storage on the runner host, and because the
self-hosted runners are long-lived it persists between runs.

The build uses the default buildx `docker` driver, which supports
`--mount=type=cache` but cannot export a `--cache-to/--cache-from
type=local` layer cache — that is only supported by the `docker-container`
driver, which needs the `moby/buildkit` image the runners cannot pull, and
which would also keep the built image out of the local store the verify
step runs `docker run` against. The `type=local` export is therefore not
used; dockerd's own layer cache plus the `--mount=type=cache` mounts
provide cross-run caching on these persistent runners.

## Verify process

The verify step runs in two stages:

**Stage 1 — Serve test + dependency matrix check** (vllm and sglang only):
`container/verify/verify-<app>-backend.sh` starts the app container, waits
for the server readiness signal, sends a sample inference request, and
checks that the dependency matrix (torch, triton, flagtree, flag_gems,
numpy) is byte-identical between the runtime base and the app image. Megatron
has no serve launcher so this stage is skipped.

**Stage 2 — Op gate**:
`container/scripts/verify_image.py` runs a temporary container from the
just-built image, installs flagos-optest, and runs FlagGems tests. Results
are parsed **per individual operator** from `summary.json` — the overall
flagos-optest exit code is not used. All operators listed in
`container/verify/<repo>/<stack>.json` must have `result == "passed"` for
the image to be pushed.

If no `.json` file exists for a stack, the gate is skipped and the image is
pushed unconditionally (useful when onboarding a new stack before a baseline
has been confirmed).

## Updating passing_ops lists

After a successful run on known-good hardware:

```bash
python - <<'EOF'
import json, sys
with open("output/FlagGems/summary.json") as f:
    s = json.load(f)
passed = [op for op, d in s.get("ops", {}).items() if d.get("result") == "passed"]
print(json.dumps({"ops": sorted(passed)}, indent=2))
EOF
```

Write the output to `container/verify/<repo>/<stack>.json` and commit it.
Example: `container/verify/flaggems/ascend-910b-cann9.0.0.json`.

## Published image location

`harbor.baai.ac.cn/flaggems/<app><app_version>-<stack>:<image_version>`

Example: `harbor.baai.ac.cn/flaggems/vllm0.32.0-ascend-910b-cann9.0.0:20261127-c0f9bdc8`

## Updating backend container_image references

After publishing a new image, update the `container_image` field in the
relevant backend YAML:

```yaml
# .github/configs/backends/910B.yaml
container_image: harbor.baai.ac.cn/flaggems/vllm0.32.0-ascend-910b-cann9.0.0:20261127-c0f9bdc8
```

For repos that override per-backend images in `repos.yaml`
(FlagGems-sglang, FlagTrain), update their `container_images:` block.

## Standalone per-vendor Dockerfiles

An alternative, simpler build that coexists with the shared system above. Instead
of threading every vendor through one ARG-driven `Dockerfile` + `configs.yaml`,
each vendor/backend/runtime gets **one self-contained Dockerfile** that `FROM`s
its `flagos-runtime` base and then installs the few packages the base lacks,
one step at a time — mirroring each vendor's own official Dockerfile. There is no
central config file; the Dockerfiles are self-describing and discovered by glob.

The goal of the workflow is narrow: **prove each image builds.** It does not push
by default and does not run a serve/fastapi stack. Functional checking is
import-only and opt-in (see below).

### Layout and naming

```
container/
  vllm/
    metax-c550-maca3.10.1.11.Dockerfile       # vendor adapter: vllm_metax
    hygon-bw1000-dtk26.10.Dockerfile          # vendor adapter: vllm-hcu (DAS)
    mthreads-mtt-s5000-musa5.2.0.Dockerfile   # vendor adapter: vllm_musa
    nvidia-h800-cuda13.0.3.Dockerfile         # FlagOS plugin-FL (real CUDA vllm)
    iluvatar-bi-v150-corex5.0.1.Dockerfile    # FlagOS plugin-FL
    thead-ppu-zw810e-ppu2.2.1.Dockerfile      # FlagOS plugin-FL
  sglang/
    hygon-bw1000-dtk26.04.Dockerfile          # vendor adapter: sglang-das
  megatron/
    hygon-bw1000-dtk26.10.Dockerfile          # vendor adapter: Megatron-LM-das
  scripts/
    discover_images.py                         # glob + header -> build matrix
```

File name: `<vendor>-<backend-lowercased>-<runtime><version>.Dockerfile`, where
`<backend>` is the exact `.github/configs/backends/` stem. The shared app
`Dockerfile`s (no `.Dockerfile` suffix) are untouched and never match the glob.

### Header contract

Every standalone Dockerfile begins with two greppable header lines before its
`FROM`, then defaults its own base image:

```dockerfile
# image-tag: vllm0.29.0-metax-c550-maca3.10.1.11
# runner-backend: C550
ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-metax-maca3.10.1.11:2.3.0
FROM ${BASE_IMAGE}
```

- `# image-tag:` — the repository/tag stem; the workflow publishes
  `harbor.baai.ac.cn/flaggems/<image-tag>:<YYYYMMDD>-<sha8>`.
- `# runner-backend:` — the backend-YAML stem; the workflow resolves
  `runner_labels`, `output_base_dir`, and `container_options` from
  `.github/configs/backends/<backend>.yaml` (the single source of truth for
  runners — no runner identity is duplicated here).
- `ARG BASE_IMAGE=... / FROM ${BASE_IMAGE}` — a hardcoded default base, still
  overridable with `--build-arg`.

`discover_images.py` reads these headers, reuses `gen_matrix.py`'s backend-YAML
helpers, and prints the GitHub Actions `{"include": [...]}` matrix. A missing
header key or an unknown backend stem is a hard error, so a typo cannot silently
drop an image or produce a runner-less job.

```bash
# All images (8), or filter by app / stem substring.
python container/scripts/discover_images.py --app all
python container/scripts/discover_images.py --app vllm --target metax
```

### Build-only workflow

`.github/workflows/container-build.yaml` (workflow_dispatch):

| Input | Default | Description |
| --- | --- | --- |
| `app` | `all` | `vllm`, `sglang`, `megatron`, or `all` |
| `target` | `''` | substring filter on the Dockerfile stem (e.g. `metax`, `nvidia`) |
| `push` | `false` | push to Harbor after build (and verify, when enabled) passes |
| `verify` | `false` | run the opt-in import-only verify step |

`set-matrix` (GitHub-hosted) runs `discover_images.py`; `build` runs on each
backend's self-hosted runner (`runner_labels`). The one mandatory step is
**Build image** (`docker build`); proxy is relayed via `--build-arg` without
echoing values. **Push stays off unless `push=true` is set explicitly.**

### Import-only verify (opt-in)

With `verify=true`, a single `docker run <container_options> <image> python3 -c`
imports what each family provides — no server, no fastapi. For example metax
asserts `import vllm, vllm_metax, flagcx` and vLLM `0.29.0`; the FlagOS plugin-FL
images assert `import torch, flag_gems, vllm`. Device/privilege flags come from
the backend YAML's `container_options`.

### The two vLLM families

- **Vendor-official adapter** — the vendor's own vLLM plugin
  (`vllm_metax` / `vllm-hcu` / `vllm_musa`), used for metax, hygon, mthreads.
- **FlagOS plugin-FL** — upstream vLLM + `flaggems-vllm` (the FL plugin path),
  used for nvidia, iluvatar, thead.

### Status and coexistence

metax vLLM (0.29.0) mirrors the validated optest recipe and is the
highest-confidence build; nvidia and thead follow their `vllm-plugin-FL`
references. iluvatar, the hygon trio, and mthreads are honest **seeds** built
`FROM` the runtime — their header lists the exact versions/kernels to pin on the
first green run on each vendor runner. Nothing in the shared system
(`*/Dockerfile`, `configs.yaml`, `gen_matrix.py`, `verify/`, `app-image.yaml`)
is modified; retiring the shared system is a separate follow-up once every
platform builds green here.

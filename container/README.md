# Container Images

This directory holds optest-managed application container images for vLLM,
Megatron, and sglang across the supported vendor stacks. Each
vendor/backend/runtime gets **one self-contained Dockerfile** that `FROM`s its
`flagos-runtime` base and then installs the few packages the base lacks, one
step at a time — mirroring each vendor's own official Dockerfile. There is no
central config file; the Dockerfiles are self-describing and discovered by glob.

The build workflow's goal is narrow: **prove each image builds.** It does not
push by default and does not run a serve/fastapi stack. Functional checking is
import-only and opt-in (see below).

## Layout and naming

```
container/
  vllm/
    metax-c550-maca3.10.1.11.Dockerfile       # vLLM 0.32 empty + vllm_metax 0.32
    hygon-bw1000-dtk26.10.Dockerfile          # vendor adapter: vllm-hcu (DAS)
    mthreads-mtt-s5000-musa5.3.0.Dockerfile   # vendor adapter: vllm_musa
    thead-ppu-zw810e-ppu2.2.1.Dockerfile      # FlagOS plugin-FL (upstream vllm + flaggems-vllm)
    ascend-910b-cann9.2.1.Dockerfile          # empty FlagOS vllm + vendor vllm-ascend
    enflame-s60-tops1.9.29.Dockerfile         # empty FlagOS vllm (+flagos wheel)
  sglang/
    hygon-bw1000-dtk26.04.Dockerfile          # FlagOS wheels: sglang 0.5.18+flagos
    enflame-s60-tops1.9.29.Dockerfile         # seed: blocked on flagos-pypi-enflame sglang wheels
  megatron/
    hygon-bw1000-dtk26.04.Dockerfile          # FlagOS wheel: megatron-core[rl] 0.18.2
    enflame-s60-tops1.9.29.Dockerfile         # FlagOS wheel: megatron-core[rl] 0.18.2
  scripts/
    discover_images.py                         # glob + header -> build matrix
    image_manifest.py                          # record pushed images -> IMAGES.md
```

File name: `<vendor>-<backend-lowercased>-<runtime><version>.Dockerfile`, where
`<backend>` is the exact `.github/configs/backends/` stem. `discover_images.py`
globs `container/<app>/*.Dockerfile`, so the file must carry the `.Dockerfile`
suffix to be discovered.

## Header contract

Every standalone Dockerfile begins with two greppable header lines before its
`FROM`, then defaults its own base image:

```dockerfile
# image-tag: vllm0.32.0-metax-c550-maca3.10.1.11
# runner-backend: C550
ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-base/flagos-base-metax-maca3.10.1.11:2.3.0
FROM ${BASE_IMAGE}
```

- `# image-tag:` — the repository/tag stem; the workflow publishes
  `harbor.baai.ac.cn/flaggems/<image-tag>:<YYYYMMDD>-<sha8>`.
- `# runner-backend:` — the backend-YAML stem; the workflow resolves
  `runner_labels`, `output_base_dir`, `container_options`, and
  `container_volumes` from `.github/configs/backends/<backend>.yaml` (the single
  source of truth for runners — no runner identity is duplicated here).
- `ARG BASE_IMAGE=... / FROM ${BASE_IMAGE}` — a hardcoded default base, still
  overridable with `--build-arg`.

`discover_images.py` reads these headers, resolves the runner labels and output
base dir from the backend YAML, and prints the GitHub Actions
`{"include": [...]}` matrix. A missing header key or an unknown backend stem is a
hard error, so a typo cannot silently drop an image or produce a runner-less job.

```bash
# All images (10), or filter by app / stem substring.
python container/scripts/discover_images.py --app all
python container/scripts/discover_images.py --app vllm --target metax
```

## Build-only workflow

`.github/workflows/container-build.yaml` (workflow_dispatch):

| Input | Default | Description |
| --- | --- | --- |
| `app` | `all` | `vllm`, `sglang`, `megatron`, or `all` |
| `target` | `''` | substring filter on the Dockerfile stem (e.g. `metax`, `nvidia`) |
| `push` | `false` | push to Harbor after build (and verify, when enabled) passes |
| `verify` | `false` | run the opt-in import-only verify step |

`set-matrix` (GitHub-hosted) runs `discover_images.py`; `build` runs on each
backend's self-hosted runner (`runner_labels`). The one mandatory step is
**Build image** (`docker build`). **Push stays off unless `push=true` is set
explicitly.**

The build step sources the runner's `/etc/actions-runner-proxy.env` and relays
its `http_proxy` / `https_proxy` / `no_proxy` into `docker build` as **name-only**
`--build-args`, so apt / uv / pip inside the build reach the network through the
runner's own egress. The proxy URL carries credentials, so it is never echoed
(`set +x`) and never placed on the command line — passing the build-args by name
means `docker build` reads each value from the (non-logged) environment. They are
Docker predefined proxy ARGs, excluded from the image and from `docker history`.
Every China-reachable host is kept off the proxy regardless of the file's own
`no_proxy`: the internal BAAI / FlagOS hosts (`harbor.baai.ac.cn`,
`resource.flagos.net`) and the China vendor / mirror indexes the Dockerfiles pull
from — any `.cn` host plus the `.com` vendor mirrors (`.metax-tech.com`,
`.mthreads.com`, `.tencent.com`, `.aliyun.com`). The proxy is the runner's
overseas egress, so only genuinely overseas hosts (public PyPI on the FL path)
use it; metax / hygon / mthreads pull every wheel from China and build fully
direct. A missing or unreadable env file falls back to no proxy (direct) — the
file can be root-owned and unreadable by the runner user, which just means that
build runs direct. Every
standalone Dockerfile declares the matching `http_proxy` / `https_proxy` /
`no_proxy` ARGs (empty defaults) to document them.

The build step auto-detects `docker buildx` (`docker buildx version`) and
selects `DOCKER_BUILDKIT=1`, falling back to the legacy `DOCKER_BUILDKIT=0`
builder when buildx is absent. To upgrade a runner that lacks it to the BuildKit
path, see [`buildx-install.md`](buildx-install.md) for the per-vendor install
commands and download sources.

## Import-only verify (opt-in)

With `verify=true`, a single `docker run` imports what each family provides — no
server, no fastapi. For example metax asserts the vLLM 0.32 empty wheel,
`vllm_metax`, FlagTree, FlagGems, the torch-2.10 compiled extensions, and `flagcx`; the FlagOS plugin-FL images assert `import torch, flag_gems,
vllm`; the hygon sglang/megatron images assert `import torch, sglang` and
`import megatron.core`.

The step runs the image the same way `ops-test.yaml` does: it applies the
backend's `container_options` (device/privilege flags) **and** its
`container_volumes` (host bind-mounts), and runs the check under a login shell
(`bash -lc`). This matters on hygon — the host `/opt/hyhal` mount supplies driver
libraries (e.g. `libamd_smi.so`, which torch's ROCm build loads) that the image
does not ship, and the base image exports the matching `LD_LIBRARY_PATH` only to
login shells. A non-login run without the mounts would fail to load those libs
even though the image itself is correct.

## The vLLM image families

The MetaX image installs `vllm==0.32.0+flagos` and the vendor
`vllm-metax==0.32.0` with dependencies enabled. Its `--excludes` file protects
the explicitly pinned torch-2.10/MetaX ABI wheels and the `/opt/flagtree`
overlay, while allowing the plugin's pure-Python closure to resolve normally.
The plugin metadata names a few 3.10.1.2 or torch-2.10 artifacts that are not
published in the current public index; those known ABI-owned names are excluded
and supplied by the image's published compatible wheel pins. The
`torch-c-dlpack-ext` metadata requirement is excluded because its available
wheel has no torch-2.10 binary. `torchcodec` is retained and the image installs
the system `ffmpeg` runtime required when `torchcodec` is imported.

The MThreads vLLM image keeps TVM FFI compatible with the runtime's NumPy 1.26
ABI by excluding `ml-dtypes` from every dependency-resolving install (so none of
them pulls the NumPy-2 `ml_dtypes` 0.7.0) and pinning `ml-dtypes==0.5.4` in the
MUSA `apache-tvm-ffi` force-reinstall step. Its opt-in verification also imports
`ml_dtypes`, MATE, TileLang and TVM FFI and checks that the vendor FFI's
`_find_musa_home()` resolves an existing directory. This catches a missing
NumPy-ABI dependency and a generic CUDA-only FFI build; it does not establish
native-kernel accuracy or performance.

- **Vendor-official adapter** — the vendor's own vLLM plugin
  (`vllm_metax` / `vllm-hcu` / `vllm_musa`), used for metax, hygon, mthreads.
- **FlagOS plugin-FL** — upstream vLLM + `flaggems-vllm` (the FL plugin path),
  used for nvidia, iluvatar, thead.
- **Empty FlagOS vLLM** — the device-agnostic `vllm==<ver>+flagos` wheel from the
  vendor index, with the FL plugin intentionally omitted, used for ascend and
  enflame. Ascend additionally installs the vendor `vllm-ascend` plugin from
  Huawei's public mirror (`repo.huaweicloud.com`); a matching Enflame platform
  plugin is added once its package is confirmed.

## Keeping base torch/numpy/triton with `uv pip install --excludes`

The `flagos-runtime` bases ship vendor `torch` and `numpy` in the environment and
FlagTree's `triton` in a **separate tree**, `/opt/flagtree`, activated through
`PYTHONPATH` (see "Pinned FlagTree overlay" below). A dependency-resolving
(`deps-on`) install must leave all three alone and add only the pure-Python
packages a vendor wheel needs (`regex`, `transformers`, `fastapi`, ...). Two
failure modes appear otherwise: the installer pulls a generic `triton` into
site-packages alongside the FlagTree build, and a transitive dep swaps the base
numpy — for example `opencv-python-headless` requires `numpy>=2`, which breaks
the base torch's NumPy-1.26 ABI.

**Convention — every install is `uv pip install` carrying `--excludes`.** The
packages to protect are a build-arg list, written to a file once and passed to
every install. uv drops them from resolution with no error even when a wheel
requires them, so the base / side-dir versions always stay:

```dockerfile
ARG UV_EXCLUDE_PKGS="numpy torch triton"

# Bootstrap a uv new enough for --excludes and materialize the exclude list.
RUN pip install --no-cache-dir -U --index-url "${EXTRA_PYPI}" uv \
    && printf '%s\n' ${UV_EXCLUDE_PKGS} > /etc/flagos-uv-excludes.txt

RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${INDEX_URL}" --extra-index-url "${EXTRA_PYPI}" \
        "${VENDOR_WHEEL}"
```

This **replaces** the earlier per-install `PYTHONPATH` triton workaround on every
vendor's deps-on install (vllm, sglang, megatron alike): excluding `triton` keeps
the FlagTree build, excluding `torch`/`numpy` keeps the base ABI, and nothing is
re-downloaded or clobbered. A pure `--no-deps` install still carries `--excludes`
for uniformity; it simply has nothing to drop. Because numpy can no longer be
pulled, an earlier explicit `numpy<2` pin is unnecessary — but a `scipy<1.18`-type
pin stays where a newer build of *another* package would itself need the NumPy-2
ABI against the retained numpy 1.26.

`pip` → `uv` flag mapping used here:

| pip | uv | note |
|---|---|---|
| `--no-cache-dir` | `--no-cache` (`-n`) | uv has no `--no-cache-dir` spelling |
| `--trusted-host H` | `--allow-insecure-host H` | same effect |
| (implicit all-index match) | `--index-strategy unsafe-best-match` | reproduce pip's cross-index resolution so a dep served only by the extra mirror still resolves |
| (installs into active env) | `--python "$(command -v python3 \|\| command -v python)"` | bind to the image's interpreter; `--break-system-packages` is harmless insurance if that env is PEP-668 marked |

Bootstrap `uv` from an index the file already uses (the China `EXTRA_PYPI`
mirror, or `INDEX_URL` where that is public PyPI) so reachability and proxy
behavior match the vendor installs. `UV_EXCLUDE_PKGS` is overridable per build
(`--build-arg UV_EXCLUDE_PKGS="numpy torch triton flashinfer"`) and the one
exclude file is reused by every `uv pip install` in the Dockerfile.

## uv per-request download timeout

Every standalone Dockerfile sets `ENV UV_HTTP_TIMEOUT=600` near the top, right
after its `FROM` / `SHELL` preamble, so every `uv pip install` below inherits it.
uv's default per-request timeout is 30s — fine for small pure-Python deps, too
short for the multi-hundred-MB vendor and FlagOS wheels these images pull (the
MetaX torch rollback wheel, the DAS vLLM / `aiter` ROCm builds, `vllm_musa`, the
FlagTree daily trees, ...). A slow body read from a loaded vendor index gets cut
off mid-stream and the build fails with `network timeout (current value: 30s)`;
600s gives a slow-but-healthy download room to finish.

It is an `ENV` (not a per-`RUN` `export`) on purpose: one line covers every
install step in the file and it is harmless in the final image. It does **not**
rescue a connection that is actually dropped or reset mid-transfer — uv still
reports that as a timeout, now `current value: 600s`. That is a transient
runner-network failure, and the remedy is to re-dispatch the build, not a larger
number here. The convention is restated for agents in `AGENTS.md` ("uv download
timeout for container builds").

## Vendor package indexes

FlagOS publishes each vendor's wheels in a Nexus PyPI repo on
`resource.flagos.net` — a `.net` host, reached **directly** and never through an
overseas proxy. Name its PEP 503 `/simple` URL with a `FLAGOS_<VENDOR>_INDEX_URL`
ARG, for example:

```dockerfile
ARG FLAGOS_THEAD_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-thead/simple
```

Always carry `--allow-insecure-host resource.flagos.net` on any step that reaches
that host. How you wire the index depends on **what the repo returns for a
package it does not host**, which differs per repo:

- **Proxying repo** (serves its own wheels and falls through to public PyPI) —
  `flagos-pypi-hygon`. Use it as `--index-url`, add a China public mirror as
  `--extra-index-url`, and `--index-strategy unsafe-best-match`, so a `+flagos`
  wheel resolves from the vendor repo by name while generic deps resolve from
  either index. The hygon sglang / megatron images do this under the name
  `FLAGOS_PYPI`. The ascend vLLM image does the same against the confirmed proxying
  `flagos-pypi-ascend` (`vllm==0.32.0+flagos`); the enflame vLLM image assumes the
  same for `flagos-pypi-enflame` and carries a header TODO to switch to the
  hosted-only direct-URL pin below if that turns out to be its actual behavior.
- **Hosted-only repo** (serves its own wheels, HTTP 500 for anything else) —
  `flagos-pypi-thead`. A resolve that queries it for a generic transitive dep
  (`packaging`) gets a 500 and aborts, so do **not** make it an `--index-url`.
  Instead pin each vendor wheel as an exact **direct wheel URL** `*_WHEEL` ARG
  (`.../packages/<pkg>/<ver>/<pkg>-<ver>-…whl`; `%2B` is the URL-encoded `+` in a
  local version) and resolve their generic pure-Python deps from a China public
  mirror as the single `--index-url`. The `FLAGOS_<VENDOR>_INDEX_URL` ARG stays
  defined as the documented name-based index for overrides. thead and mthreads
  install their vendor vllm / plugin wheels this way.

  (uv searches `--extra-index-url` entries *before* the `--index-url` default and
  stops at the first index that has a package, so a hosted-only repo cannot be
  demoted to a safe "fallback-only" extra index — keep it out of the resolve.)

A vendor index that is not on `resource.flagos.net` keeps its own host and ARG —
for example hygon vLLM's DTK nightly `DTK_INDEX_URL` on `pypi.sourcefind.cn`, or
the Huawei Ascend variant index `ASCEND_VARIANT_INDEX_URL` on
`repo.huaweicloud.com` that serves `vllm-ascend` (both China hosts, reached
directly).

The uv/pip China mirror (`EXTRA_PYPI`) and apt mirror (`APT_MIRROR`) shared across
these images, and the FlagOS-vs-China routing rule, are documented once in
`AGENTS.md` ("Mirror conventions").

### Pinned FlagTree overlay (`flagos-pypi-daily`)

An image can pin FlagTree (the triton fork the base ships and activates from
`/opt/flagtree`) to a specific daily build rather than whatever the runtime base
carries. The vLLM, sglang, and megatron images all apply this overlay. The repo-wide rule is to **replace the `/opt/flagtree` tree** through the
staging-and-swap convention documented in `AGENTS.md` ("FlagTree Install
Convention") — the same mechanism as the ops-test `Upgrade configured packages`
step — never a plain install into site-packages, which the base tree already on
`PYTHONPATH` silently shadows (that shadowing is exactly why an earlier
site-packages pin did not take effect).

`flagos-pypi-daily` is a **proxying** Nexus repo on `resource.flagos.net` named
with `FLAGOS_DAILY_INDEX_URL`. Install the backend-specific distribution
`--no-deps` pinned by `FLAGTREE_PIN` — `flagtree-hcu-dtk2610` (hygon dtk2610 vLLM),
`flagtree-hcu` (hygon dtk2604 sglang / megatron), `flagtree-ppu` (thead),
`flagtree-mthreads-musa5-3-0` (mthreads), `flagtree-enflame` (enflame tops1.9.29),
`flagtree-ascend-cann9-2-1` (ascend cann9.2.1) — into `/opt/flagtree.new`, then
swap it over `/opt/flagtree` only after the install succeeds, so a failed install
leaves the old tree intact:

```dockerfile
RUN set -eux; \
    rm -fr /opt/flagtree.new; \
    uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --no-deps \
        --index-url "${FLAGOS_DAILY_INDEX_URL}" \
        --allow-insecure-host resource.flagos.net \
        --target /opt/flagtree.new \
        "flagtree-hcu-dtk2610==${FLAGTREE_PIN}"; \
    rm -fr /opt/flagtree; \
    mv /opt/flagtree.new /opt/flagtree

# Prepend /opt/flagtree so the pinned tree wins over any base FlagTree.
ENV PYTHONPATH=/opt/flagtree:${PYTHONPATH}
```

FlagTree is a self-contained triton fork whose runtime deps the base already
provides, so `--no-deps` resolves nothing and no `--excludes` is needed on this
step. Its distribution name is not `triton`, and because `/opt/flagtree` is first
on `PYTHONPATH` it wins over any generic triton in site-packages.

**Why the pin ARG is not named `FLAGTREE_VERSION`.** The `flagos-runtime` bases
ship a pip hook that honors a `FLAGTREE_VERSION` env var: when it is set, the hook
tries to install bare `flagtree==<ver>` from the base's `flagos-pypi-<vendor>` /
`flagos-pypi-hosted` indexes and aborts the build (`cannot install the requested
version — stopping`) when that version is absent there. Docker exposes every
`ARG` to later `RUN` steps as an environment variable, so an ARG literally named
`FLAGTREE_VERSION` triggers that hook on the first `pip install` (the uv
bootstrap) — and it fails, because the daily wheels are published under the
backend-specific names above, never as bare `flagtree`. The pin ARG is therefore
named `FLAGTREE_PIN`, which leaves the base hook dormant (so the base keeps its
baked-in FlagTree) and makes the explicit `--no-deps` install the only override.

Each pin matches its runtime — ascend's `flagtree-ascend-cann9-2-1` to CANN 9.2.1,
enflame's `flagtree-enflame` to tops1.9.29 — and all are daily-named distributions
(never bare `flagtree`) from `flagos-pypi-daily`, so the base `FLAGTREE_VERSION`
hook stays dormant as described above.

### Pinned FlagGems overlay (`flagos-pypi-daily`)

The vLLM images also re-pin **FlagGems** (`flag-gems`) to a FlagOS daily build on
top of the base — the same `flag-gems==<pin>` the ops-test `Upgrade configured
packages` step installs. Unlike FlagTree, `flag_gems` is an ordinary
`py3-none-any` site-packages distribution, not a `/opt/flagtree` tree, so a plain
`--no-deps` install lands directly over the base copy with no `PYTHONPATH`
juggling (`--no-deps` keeps its torch/triton requirements satisfied by the base
stack and the pinned FlagTree). It comes from `FLAGOS_DAILY_INDEX_URL` with
`--allow-insecure-host resource.flagos.net`, pinned by `FLAGGEMS_PIN`:

```dockerfile
ARG FLAGGEMS_PIN=5.5.0.dev20261206
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages --no-deps \
        --index-url "${FLAGOS_DAILY_INDEX_URL}" \
        --allow-insecure-host resource.flagos.net \
        "flag-gems==${FLAGGEMS_PIN}"
```

Applied on the vLLM images only (hygon, mthreads, thead, ascend, enflame). The
hygon and enflame sglang / megatron images carry the FlagTree overlay above
(`flagtree-hcu` / `flagtree-enflame`) but keep the base FlagGems — only the vLLM
images re-pin `flag-gems`. See `AGENTS.md` ("FlagGems overlay").

## Published image location

`harbor.baai.ac.cn/flaggems/<image-tag>:<YYYYMMDD>-<sha8>`

Example:
`harbor.baai.ac.cn/flaggems/vllm0.32.0-metax-c550-maca3.10.1.11:<YYYYMMDD>-<sha8>`

After publishing a new image, point the relevant backend YAML's
`container_image` at it:

```yaml
# .github/configs/backends/C550.yaml
container_image: harbor.baai.ac.cn/flaggems/vllm0.32.0-metax-c550-maca3.10.1.11:<YYYYMMDD>-<sha8>
```

For repos that override per-backend images in `repos.yaml`
(FlagGems-sglang, FlagTrain), update their `container_images:` block.

## Latest published images (live manifest)

After every `push=true` run of `container-build.yaml`, the workflow records each
image it actually pushed and auto-commits a per-app view to the dedicated
**`container-images`** branch (main stays PR-only, so it never churns). Use it to
find the current Harbor image for each app/vendor and its full provenance —
source Dockerfile, base image, build time, commit, the run that published it, and
the registry digest (`image@sha256:...`) to pull that exact, immutable image.

- **[Latest images — `container/IMAGES.md`](https://github.com/flagos-ai/optest/blob/container-images/container/IMAGES.md)**
  — rendered tables grouped by app (vllm / sglang / megatron).
- **Change history** — the
  [`container-images` commit log](https://github.com/flagos-ai/optest/commits/container-images)
  (each push is one commit) and the append-only
  [`container/images-history.jsonl`](https://github.com/flagos-ai/optest/blob/container-images/container/images-history.jsonl).
- **Machine-readable source of truth** —
  [`container/images.json`](https://github.com/flagos-ai/optest/blob/container-images/container/images.json)
  (the latest image per `image-tag` stem).

Only images that actually pushed are recorded, so the manifest matches what is on
Harbor; a build that failed or was blocked simply contributes no entry. The view
is generated by `container/scripts/image_manifest.py` and is never hand-edited. To
regenerate `IMAGES.md` from `images.json` locally:

```bash
python container/scripts/image_manifest.py render \
  --manifest container/images.json --out container/IMAGES.md
```

## Status

- **metax** vLLM 0.32 is built directly from the Python-free C550 base and
  installs the complete torch-2.10 vendor ABI stack. The vendor metadata names
  3.10.1.2 wheels; the public index currently exposes the matching cp312
  wheels on its 3.10.3.3 line, so the C550 import verify is required before
  publishing. **nvidia** and **thead** follow their `vllm-plugin-FL` references.
- **hygon sglang** (`sglang 0.5.18+flagos` + `sgl-kernel-shim 0.5.18`, FlagOS
  wheels on the `flagos-runtime-hygon-dtk26.04` cp310 base) builds, passes the
  ops-test-faithful import verify, and is published to Harbor.
- **hygon megatron** (`megatron-core[rl] 0.18.2`) is **blocked on a
  `flagos-pypi-hygon` transformer_engine index regression**, not a Dockerfile
  defect. `megatron-core 0.18.2+0.3.0` hard-imports the TE extension (via
  `tensor_parallel.inference_layers`), which subclasses
  `te.pytorch.distributed.CudaRNGStatesTracker` at import time, so
  `import megatron.core` needs a `transformer_engine` whose `pytorch.distributed`
  loads on this runtime. All three TE wheels on the index fail: `2.14.1+...g5d6bbd`
  dropped that API; the pure-Python `2.17.0+fl.0.3.0` (TE-FL) ships
  `distributed.py` but it imports a C-ext the wheel omits; `2.10.0+...torch290` is
  ABI-mismatched with the runtime's torch 2.10.0. build-infra's validated
  `2.14.1+...g4b8b86` provides the API but has been pruned. The image builds,
  verifies, and can be pushed with no further change once that wheel (or a newer
  torch2100 2.14.x cp310 build) is restored; until then the TE install step fails.
- **iluvatar**, **hygon vLLM**, and **mthreads** are honest **seeds** built
  `FROM` the runtime — their headers list the exact versions/kernels to pin on
  the first green run on each vendor runner.
- **ascend** vLLM and the **enflame** vLLM / sglang / megatron images are the
  newest seeds, generated `FROM` the `cann9.2.1` and `tops1.9.29` runtimes. Ascend
  vLLM installs the empty `vllm==0.32.0+flagos` wheel from the proxying
  `flagos-pypi-ascend` index plus `vllm-ascend==0.32.0rc1` from Huawei's public
  mirror, and sources CANN + NNAL through an entrypoint; enflame mirrors the hygon
  sglang / megatron recipes with the vendor index swapped to the enflame suffix.
  Build run 48015525174 (2026-12-08) built **enflame vLLM and megatron green**,
  confirming the enflame megatron `transformer_engine` wheel resolves and that
  `flagos-pypi-enflame` is a benign 404-style hosted-only index (safe as
  `--index-url`). Two seeds failed in that run: **ascend vLLM** on a build-only
  `set -u` vs. vendor-`set_env.sh` bug (fixed — the CANN env is now sourced with
  nounset off), and **enflame sglang**, which is **blocked on missing vendor
  wheels**: `flagos-pypi-enflame` returns HTTP 404 for `sglang` and
  `sgl-kernel-shim`, so it builds only once FlagOS publishes them. The enflame
  sglang image is kept as a ready seed; see its Dockerfile header for the exact
  blocker and the pins to confirm.
- The vLLM images (hygon, mthreads, thead, ascend, enflame) also re-pin FlagGems
  to `flag-gems==5.5.0.dev20261206` on top of the base (see "Pinned FlagGems
  overlay"); the hygon and enflame sglang / megatron images carry the FlagTree
  overlay (hygon `flagtree-hcu`, enflame `flagtree-enflame`) but keep the base
  FlagGems. The overlays track the latest FlagOS daily builds on
  `resource.flagos.net`: FlagTree `0.7.1.dev20261207` (ascend's
  `flagtree-ascend-cann9-2-1` is `0.7.0.dev20261207`) and FlagGems
  `5.5.0.dev20261206`.

This standalone system supersedes the earlier shared build-infra app-image
approach (one ARG-driven `Dockerfile` per app assembled from `configs.yaml` by
`gen_matrix.py`, with a serve/op verify); the import-only verify removes that
serve/fastapi stack entirely.

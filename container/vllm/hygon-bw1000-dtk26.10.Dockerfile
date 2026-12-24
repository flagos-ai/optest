# image-tag: vllm0.33.0-hygon-bw1000-dtk26.10
# runner-backend: BW1000
# SPDX-License-Identifier: Apache-2.0
#
# Standalone Hygon BW1000 vLLM image (vendor-official DAS stack).
#
# Built FROM the FlagOS Hygon dtk26.10 runtime (Python 3.12, torch 2.13.0), which
# already provides DTK, the AICC toolchain, torch, triton (FlagTree) and
# flag_gems. The DAS vLLM for dtk26.10 is a single ROCm/HIP-built wheel whose
# local version encodes the build matrix (vllm 0.33.0 +dtk2610.torch2130...),
# paired with the `aiter` kernel library (AMD AI Tensor Engine Resource) that the
# ROCm vLLM backend dispatches to. On top of those sits the HYGON DAS plugin
# stack: `hcu-vllm-das-plugin` (the DAS model / quantization extensions) pulls in
# `hcu-adapter` -- the actual vLLM platform plugin, which owns the
# `vllm.platform_plugins` entry point and loads the extensions through its own
# `hcu_adapter.extensions` group -- and the co-versioned `sgl-kernel` HIP wheel it
# requires. All three are dtk2610/torch2130 builds from the same nightly index.
#
# Both wheels come from the public sourcefind nightly `dtk` index; a public China
# mirror is the extra index for vLLM's pure-Python dependencies (transformers,
# fastapi, pydantic, ...). torch / flag_gems come from the base and are NOT
# reinstalled: the dtk-tagged vllm is built against torch 2.13.0, which the base's
# vendor torch satisfies, so a plain (deps-on) install keeps that matrix.
#
# FlagTree (the triton fork) is pinned on top of the base: the HYGON dtk2610 daily
# build flagtree-hcu-dtk2610==0.7.1.dev20261207 REPLACES the base's /opt/flagtree
# tree via the repo-wide staging-and-swap convention (see AGENTS.md "FlagTree
# Install Convention"): install --no-deps into /opt/flagtree.new from the FlagOS
# daily index (resource.flagos.net, a proxying Nexus repo, hence
# --allow-insecure-host), then swap it over the old /opt/flagtree only on success.
# /opt/flagtree is prepended to PYTHONPATH so the pin wins over any base tree; a
# direct site-packages install would be shadowed by /opt/flagtree and never apply.
#
# Image preparation stays in this vendor image: apt-install kmod /
# libgflags-dev / libgoogle-glog-dev / libnuma-dev (the Hygon torch wheel
# forces C10_USE_GFLAGS / C10_USE_GLOG, so anything including torch/extension.h
# needs them, lightop needs lsmod via rocminfo, and libnuma-dev supplies the
# unversioned libnuma.so that rocSHMEM dlopens), and set the persistent
# AITER_CODE_OBJECT_VERSION=5 required because the DTK runtime rejects aicc's
# default v4 code objects.
#
# Verify goal: `import torch`, `import vllm` and `import flag_gems` with no error.
#
# See container/README.md "Standalone per-vendor Dockerfiles".

ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-hygon-dtk26.10:2.3.0
FROM ${BASE_IMAGE}

# Build-time proxy, sourced by the container-build workflow from the runner's
# /etc/actions-runner-proxy.env and relayed as name-only --build-args (kept out
# of the log). ARG (not ENV) keeps the proxy and its credentials out of the image.
ARG http_proxy=
ARG https_proxy=
ARG no_proxy=

SHELL ["/bin/bash", "-c"]

# The DAS vLLM / aiter / plugin wheels are very large ROCm/HIP builds served from
# the sourcefind nightly index; raise uv's 30s default per-request timeout so a
# slow download is not cut off. This build failed downloading the vllm DAS wheel
# with "network timeout (current value: 30s)".
ENV UV_HTTP_TIMEOUT=600

# No explicit DTK env is baked here: the base image's /opt/dtk/env.sh is sourced
# by the login shell (`bash -lc`) that ops-test and the import-verify run under,
# which sets ROCM_PATH / HIP_PATH / LD_LIBRARY_PATH for torch. Re-add an explicit
# ENV block (ROCM_PATH, DTKROOT, HIP_PATH, HYHAL_PATH, PATH, LD_LIBRARY_PATH) only
# if a non-login `sh` context is found to need it.

# System libraries the base image lacks. The Hygon torch wheel forces
# C10_USE_GFLAGS / C10_USE_GLOG in its CMake macros, so anything that includes
# torch/extension.h needs the gflags/glog headers; neither ships in the image
# nor exists on PyPI. lightop also needs lsmod (kmod) via rocminfo to detect
# the CU count during plugin initialization. rocSHMEM's NUMAWrapper dlopens
# bare libnuma.so; libnuma1 only installs libnuma.so.1, so libnuma-dev is
# required to provide the unversioned symlink. DEBIAN_FRONTEND is scoped to
# this RUN so it does not leak into the final image environment.
#
# Point apt at a China mirror (Tsinghua) first, matching the ascend image: the
# base ships the official archive/security.ubuntu.com sources, slow and flaky
# from CN runners. The rewrite is best-effort and non-fatal (|| true), so an
# unexpected sources layout just falls back to the image's own apt sources.
ARG APT_MIRROR=mirrors.tuna.tsinghua.edu.cn
RUN set -eux; \
    export DEBIAN_FRONTEND=noninteractive; \
    for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do \
        [ -f "$f" ] || continue; \
        sed -i -E "s#(archive|security|ports)\.ubuntu\.com#${APT_MIRROR}#g" "$f" || true; \
    done; \
    apt-get update; \
    apt-get install -y --no-install-recommends kmod libgflags-dev libgoogle-glog-dev libnuma-dev; \
    rm -rf /var/lib/apt/lists/*

# The earlier 2612041232 build of the same revision only targets gfx938.
# The 2612042108 build also ships gfx936 kernels for BW1000.
ARG VLLM_VERSION=0.33.0+dtk2610.torch2130.2612042108.g6d95a5
ARG AITER_VERSION=0.1.9+dtk2610.torch2130.2612041227.g4c011b
# Pulled by aiter's optional triton extra; pinned through the resolver
# constraints file created below.
ARG BOLTOPS_VERSION=0.1.0+dtk2610.torch2130.2611181527.g5cf3ec
ARG DEEP_EP_VERSION=1.1.1+dtk2610.torch2130.2612171740.ga047e1
ARG HCU_VLLM_DAS_PLUGIN_VERSION=0.33.0+hcu.2612091032.g3be495
ARG DTK_INDEX_URL=https://pypi.sourcefind.cn/nightly/dtk/
ARG EXTRA_PYPI=https://mirrors.aliyun.com/pypi/simple

# FlagTree (triton fork) for this runtime, pinned to the latest FlagOS daily
# build. The daily repo is a proxying Nexus index on resource.flagos.net (a .net
# host, reached directly). Bump FLAGTREE_PIN to move to a newer daily wheel.
#
# The pin ARG is deliberately NOT named FLAGTREE_VERSION. The runtime base ships
# a pip hook that, when a FLAGTREE_VERSION env var is set, tries to install bare
# `flagtree==<ver>` from flagos-pypi-hygon/hosted and aborts the build when that
# version is absent there. ARG values leak into every later RUN as env vars, so
# an ARG named FLAGTREE_VERSION fires that hook on the first `pip install` (the uv
# bootstrap below) and fails -- the daily wheel is published as
# `flagtree-hcu-dtk2610` on flagos-pypi-daily, never as bare `flagtree`. A
# distinct name keeps the base hook dormant so the explicit install below is the
# only FlagTree override.
ARG FLAGOS_DAILY_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-daily/simple
ARG FLAGTREE_PIN=0.7.1.dev20261207

# Packages the runtime base / side-dir already provide and that must never be
# reinstalled or clobbered: the base torch and numpy, and the FlagTree triton in
# the /opt/flagtree tree (activated via PYTHONPATH, not on the build-time
# sys.path). The list is written to a file and passed to every
# `uv pip install --excludes` below, which drops the named packages from
# resolution with no error even when a wheel requires them, so the base versions
# stay. Override the build-arg to tune the set.
ARG UV_EXCLUDE_PKGS="numpy torch triton"

# Bootstrap a uv new enough for --excludes (a cached no-op when the base image
# already ships one), write the exclude list, and pin BoltOPs for the resolver
# when aiter's optional triton extra pulls it.
RUN pip install --no-cache-dir -U --index-url "${EXTRA_PYPI}" uv \
    && printf '%s\n' ${UV_EXCLUDE_PKGS} > /etc/flagos-uv-excludes.txt \
    && printf 'boltops==%s\n' "${BOLTOPS_VERSION}" > /etc/flagos-uv-constraints.txt \
    && cat /etc/flagos-uv-excludes.txt \
    && cat /etc/flagos-uv-constraints.txt

# FlagTree (triton) for dtk2610: REPLACE the base's /opt/flagtree tree with the
# pinned daily wheel, via the repo-wide staging-and-swap convention (AGENTS.md
# "FlagTree Install Convention", the same mechanism as the ops-test "Upgrade
# configured packages" step). Install --no-deps into /opt/flagtree.new -- FlagTree
# is a self-contained triton fork whose runtime deps the base already provides --
# then swap it over /opt/flagtree only after the install succeeds, so a failure
# leaves the old tree intact. --no-deps resolves nothing, so no --excludes /
# --index-strategy is needed here.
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

# Activate the pinned FlagTree: prepend /opt/flagtree to PYTHONPATH so the staged
# tree wins over any base-image FlagTree, matching the ops-test upgrade step.
ENV PYTHONPATH=/opt/flagtree:${PYTHONPATH}

# FlagGems upgrade: replace the base image's flag_gems with the pinned FlagOS
# daily build (repos.yaml defaults.deps.flag-gems, priority 200, no_deps).
# flag_gems is a normal site-packages package (py3-none-any), not the
# /opt/flagtree tree, so a plain --no-deps install takes effect directly over
# the base copy; --no-deps keeps its torch/triton requirements satisfied by the
# base stack and the pinned /opt/flagtree FlagTree. Bump FLAGGEMS_PIN for a
# newer daily wheel. See AGENTS.md "FlagGems overlay".
ARG FLAGGEMS_PIN=5.5.0.dev20261206
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages --no-deps \
        --index-url "${FLAGOS_DAILY_INDEX_URL}" \
        --allow-insecure-host resource.flagos.net \
        "flag-gems==${FLAGGEMS_PIN}"

# flagos-optest test-harness deps (pytest + the distro runtime requirement),
# installed BEFORE the vendor DAS vLLM / aiter / plugin stack below. Once that
# stack is installed, the interpreter imports a torch/amdsmi path at startup that
# needs the host-mounted libamd_smi.so (/opt/hyhal), which is absent during
# `docker build`, so uv's `--python` probe can no longer start it ("Failed to
# inspect Python interpreter ... Unable to find libamd_smi.so"). These two are
# pure-Python and independent of that stack, so installing them here -- while the
# interpreter is still probe-able -- sidesteps that build-time failure. --excludes
# keeps the base numpy/torch and the /opt/flagtree FlagTree out of resolution;
# generic packages resolve from the public China mirror.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${EXTRA_PYPI}" \
        "pytest>=7.1.0" \
        "distro>=1.9.0"

# HYGON native benchmark reference kernels, moved from the FlagGems-vllm `hygon`
# extra (so the image alone carries them and the extra no longer re-pins them at
# target install). Installed BEFORE the vendor DAS vLLM / aiter / plugin stack
# below, in the same probe-able window as the pytest/distro step above: once that
# stack is installed the interpreter needs the host-mounted libamd_smi.so that is
# absent during `docker build`, so uv's `--python` probe can no longer start it.
# Keep the prebuilt flash_attn and lightop wheels on the base torch ABI.
ARG FLASH_ATTN_VERSION=2.8.4+dtk2610.torch2130.2610211904.g0f1a5a
ARG LIGHTOP_VERSION=0.6.0+dtk2610.torch2130.2611272129.g183d21
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages --no-deps \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${DTK_INDEX_URL}" --allow-insecure-host pypi.sourcefind.cn \
        --extra-index-url "${EXTRA_PYPI}" \
        "flash-attn==${FLASH_ATTN_VERSION}" \
        "lightop==${LIGHTOP_VERSION}"

# The g07ceff nightly imports but fails at kernel launch on BW1000 (V6).
# Build the former FlagGems-vllm pin with -mcode-object-version=5, targeting
# gfx936 only (setup.py hardcodes three architectures, ignoring
# PYTORCH_ROCM_ARCH). The 2.3.0 runtime's AICC (Clang 22) compiles the
# gfx938 FP8 header unmodified, so no source sed is needed. Shadow the base
# image's amdsmi only for this build subprocess so `import torch` in
# setup.py does not fail on the runtime-only host libamd_smi.so mount.
# setup.py declares only `torch` in install_requires (owned by the base
# image and excluded via /etc/flagos-uv-excludes.txt).
ARG FLASH_MLA_REV=1cea260008b3f71cd0ec0a1f1cb9265f9e26b317
RUN set -eu; \
    src=$(mktemp -d); \
    stub=$(mktemp -d); \
    trap 'rm -rf "${src}" "${stub}"' EXIT; \
    printf 'raise ModuleNotFoundError("amdsmi disabled during docker build")\n' > "${stub}/amdsmi.py"; \
    git init -q "${src}"; \
    git -C "${src}" fetch --depth=1 https://github.com/HYGON-AI/FlashMLA-das.git "${FLASH_MLA_REV}"; \
    git -C "${src}" checkout -q --detach FETCH_HEAD; \
    git -C "${src}" submodule update --init --recursive; \
    sed -i 's/--offload-arch=gfx938,gfx936,gfx928/--offload-arch=gfx936/' "${src}/setup.py"; \
    PYTHONPATH="${stub}${PYTHONPATH:+:${PYTHONPATH}}" \
    FLASH_MLA_OPT=1 FLASH_MLA_CODE_OBJECT_VERSION=5 MAX_JOBS=16 \
    uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages --no-deps --no-build-isolation \
        --excludes /etc/flagos-uv-excludes.txt \
        "${src}"

# pandas, deps-on so its pure-Python closure (python-dateutil, pytz, tzdata) comes
# too. aiter imports pandas at run time but does not declare it. numpy is in the
# exclude list, so --excludes keeps the base NumPy 1.26 and pandas<3 (its newest
# numpy-1.26-compatible line) cannot pull the NumPy 2 ABI. Moved from the
# FlagGems-vllm `hygon` extra (installed here, before the DAS stack, for the same
# probe reason as the kernels above).
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${EXTRA_PYPI}" \
        "pandas<3"

# DeepEP, the expert-parallel communication library used by the HCU operator
# runtime and an optional hcu-adapter runtime-kernel component. Pin the
# dtk2610/torch2130 build from the sourcefind nightly index. Its bundled
# rocSHMEM dlopens bare libnuma.so, provided by libnuma-dev installed above.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages --no-deps \
        --index-url "${DTK_INDEX_URL}" --allow-insecure-host pypi.sourcefind.cn \
        "deep_ep==${DEEP_EP_VERSION}"

# Vendor DAS vLLM (ROCm/HIP build). Deps-on so vLLM's pure-Python requirements
# resolve from the extra mirror; the base's vendor torch 2.13.0 already satisfies
# the wheel's torch line, so uv keeps it and the baked matrix stands. --excludes
# drops numpy/torch/triton from resolution, so the pinned FlagTree triton in
# /opt/flagtree is kept instead of a fresh generic triton in site-packages.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${DTK_INDEX_URL}" --allow-insecure-host pypi.sourcefind.cn \
        --extra-index-url "${EXTRA_PYPI}" \
        "vllm==${VLLM_VERSION}"

# aiter kernel library for the ROCm vLLM backend, pinned to the matching
# dtk2610/torch2130 build from the same nightly index. Its optional triton extra
# pulls BoltOPs (the HCU Triton/TileLang operator library); the constraint file
# keeps the pinned BoltOPs build. FlagTree remains the Triton provider.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --constraints /etc/flagos-uv-constraints.txt \
        --index-url "${DTK_INDEX_URL}" --allow-insecure-host pypi.sourcefind.cn \
        --extra-index-url "${EXTRA_PYPI}" \
        "aiter[triton]==${AITER_VERSION}"

# HYGON DAS vLLM plugin: the DAS model / quantization extensions (module
# hcu_vllm_das) that the serving and operator paths dispatch to on top of the
# dtk-tagged vLLM. Deps-on pulls its two companion vendor wheels from the same
# dtk nightly index -- hcu-adapter (the actual vLLM platform plugin; it owns the
# vllm.platform_plugins entry point and loads these extensions via its own
# hcu_adapter.extensions group) and the co-versioned sgl-kernel HIP wheel it
# requires. --excludes drops the torch==2.13.0 / triton==3.7.0 pins those wheels
# carry so the base vendor torch 2.13.0 and the pinned /opt/flagtree FlagTree are
# kept (same contract as the vLLM and aiter steps); packaging resolves from the
# extra mirror. Bump the pin via HCU_VLLM_DAS_PLUGIN_VERSION.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${DTK_INDEX_URL}" --allow-insecure-host pypi.sourcefind.cn \
        --extra-index-url "${EXTRA_PYPI}" \
        "hcu-vllm-das-plugin==${HCU_VLLM_DAS_PLUGIN_VERSION}"

# aiter code-object version: the DTK runtime only executes code objects older
# than v4, while aicc emits v4 by default, which fails silently as a kernel that
# writes nothing. The standalone image carries this as a persistent ENV.
ENV AITER_CODE_OBJECT_VERSION=5

# Use the Python bindings shipped with the host-mounted libamd_smi.so.
# Include both share/smi and share/amd_smi so host bindings override the
# base image's site-packages amdsmi across Hygon driver/hyhal layouts.
ENV PYTHONPATH=${PYTHONPATH}:/opt/hyhal/share/smi:/opt/hyhal/share/amd_smi

WORKDIR /workspace

# image-tag: sglang0.5.18-hygon-bw1000-dtk26.04
# runner-backend: BW1000
# SPDX-License-Identifier: Apache-2.0
#
# Standalone Hygon BW1000 SGLang image (FlagOS repacked wheels).
#
# Mirrors build-infra app/sglang/Containerfile for hygon: install the FlagOS
# repacked srt_empty wheel `sglang==0.5.18+flagos` from flagos-pypi-hygon. That
# wheel is audited torch-free and sgl-kernel-free, so it leaves the runtime's
# vendor torch / triton (FlagTree) / flag_gems matrix untouched. On top of it go
# the backend-agnostic sgl_kernel import-face shim (`sgl-kernel-shim==0.5.18`,
# the module sglang imports unconditionally) and the vendor `compressed-tensors`
# dep (build-infra deps_app.sglang0.5.18 for hygon). torch / flag_gems / flagcx come
# from the dtk26.04 runtime base and are NOT reinstalled; FlagGems is left at the
# base version (only the vLLM images re-pin flag_gems). The sglang-fl plugin is
# intentionally omitted for now (per request).
#
# FlagTree (the triton fork) IS re-pinned on top of the base: the HYGON dtk2604
# daily build flagtree-hcu==0.7.1.dev20261207 is staged into /opt/flagtree and
# prepended to PYTHONPATH so it wins over the base FlagTree tree, via the repo-wide
# staging-and-swap convention (see AGENTS.md "FlagTree Install Convention"): install
# --no-deps into /opt/flagtree.new from the FlagOS daily index (resource.flagos.net,
# a proxying Nexus repo, hence --allow-insecure-host), then swap it over
# /opt/flagtree only on success.
#
# The `+flagos` pin is mandatory: a bare `sglang==0.5.18` would fall through to
# the official wheel on the public fallback and pull a generic torch over the
# vendor torch. `scipy<1.18` rides the sglang install so scipy stays on the
# numpy-1.26 ABI the runtime ships: scipy 1.18+ needs the NumPy 2 ABI, and numpy
# is excluded from resolution (kept at the base 1.26.4), so an unpinned scipy
# would install a build that cannot load against it. `uv pip install --excludes`
# drops numpy/torch/triton from resolution, so the pinned FlagTree triton in
# /opt/flagtree is kept instead of a fresh generic triton (this replaces the earlier
# per-install PYTHONPATH=/opt/triton workaround).
#
# Runtime base: flagos-runtime-hygon-dtk26.04 (Python 3.10) — the sglang wheel is
# published cp310, the shim and compressed-tensors are py3-none-any, and
# build-infra ships this image on dtk26.04 (published sglang0.5.18-hygon-dtk26.04).
#
# Verify goal: `import torch` and `import sglang` with no error.
#
# See container/README.md "Standalone per-vendor Dockerfiles".

ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-hygon-dtk26.04:2.3.0
FROM ${BASE_IMAGE}

# Build-time proxy, sourced by the container-build workflow from the runner's
# /etc/actions-runner-proxy.env and relayed as name-only --build-args (kept out
# of the log). ARG (not ENV) keeps the proxy and its credentials out of the image.
ARG http_proxy=
ARG https_proxy=
ARG no_proxy=

SHELL ["/bin/bash", "-c"]

# Large vendor / FlagOS wheels download from slow or occasionally flaky vendor
# indexes; raise uv's 30s default per-request timeout (ENV, so every uv pip
# install below inherits it) so a slow body read is not cut off mid-stream.
ENV UV_HTTP_TIMEOUT=600

# DTK environment. ROCM_PATH/HIP_PATH/PATH are baked as ENV so a non-login
# `docker run ... python3` (the import-only verify) sees them without a login
# shell. LD_LIBRARY_PATH is NOT baked here: the base image sets it only for login
# shells, so instead we register the DTK runtime libraries with ldconfig below,
# which puts them on the loader path for every process.
ENV ROCM_PATH=/opt/dtk \
    DTKROOT=/opt/dtk \
    HIP_PATH=/opt/dtk/hip \
    HYHAL_PATH=/opt/hyhal
ENV PATH=/opt/dtk/bin:/opt/dtk/hip/bin:/opt/dtk/llvm/bin:/opt/hyhal/bin:${PATH}

# Put the DTK runtime SMI libraries on the loader path for the non-login
# import-only verify. torch's ROCm build dlopens librocm_smi64.so.2 at
# `import torch`, and on the HIP path torch also imports the amdsmi Python
# package, whose C extension dlopens libamd_smi.so; neither is on the default
# loader path in a non-login `docker run`. Register the directories of both
# (from the base image's own login-shell LD_LIBRARY_PATH plus a direct lookup),
# and, if libamd_smi.so lives outside /opt/dtk/lib (amdsmi's absolute fallback),
# symlink it there too. Diagnostics are printed to the build log. The build
# still fails loudly if librocm_smi64.so.2 stays unresolved. Re-check after a
# DTK package bump.
RUN set -eux; \
    { bash -lc 'printf "%s\n" "${LD_LIBRARY_PATH:-}"' | tr ':' '\n'; \
      find / -xdev \( -name 'librocm_smi64.so*' -o -name 'libamd_smi.so*' \) \
        -printf '%h\n' 2>/dev/null; } \
      | grep -vE '^[[:space:]]*$' | sort -u > /etc/ld.so.conf.d/zz-dtk-runtime.conf; \
    cat /etc/ld.so.conf.d/zz-dtk-runtime.conf; \
    ldconfig; \
    real_amd="$(find / -xdev -name 'libamd_smi.so' 2>/dev/null | head -n1 || true)"; \
    if [ -n "${real_amd}" ] && [ ! -e /opt/dtk/lib/libamd_smi.so ]; then \
      mkdir -p /opt/dtk/lib; ln -s "${real_amd}" /opt/dtk/lib/libamd_smi.so; ldconfig; fi; \
    echo "=== diag libamd_smi.so ==="; find / -xdev -name 'libamd_smi.so*' 2>/dev/null || true; \
    echo "=== diag ldconfig smi ==="; ldconfig -p | grep -iE 'amd_smi|rocm_smi' || true; \
    echo "=== diag torch amdsmi import ==="; grep -rn 'import amdsmi' /flagos/lib/python3.*/site-packages/torch/ 2>/dev/null | head || true; \
    ldconfig -p | grep -q 'librocm_smi64\.so\.2'

ARG SGLANG_VERSION=0.5.18
ARG FLAGOS_PYPI=https://resource.flagos.net/repository/flagos-pypi-hygon/simple
ARG EXTRA_PYPI=https://mirrors.cloud.tencent.com/pypi/simple

# FlagTree (triton fork) for this runtime, pinned to the latest FlagOS daily build.
# The daily repo is a proxying Nexus index on resource.flagos.net (a .net host,
# reached directly). Bump FLAGTREE_PIN to move to a newer daily wheel.
#
# The pin ARG is deliberately NOT named FLAGTREE_VERSION. The runtime base ships a
# pip hook that, when a FLAGTREE_VERSION env var is set, tries to install bare
# `flagtree==<ver>` from flagos-pypi-hygon/hosted and aborts the build when that
# version is absent there. ARG values leak into every later RUN as env vars, so an
# ARG named FLAGTREE_VERSION fires that hook on the first `pip install` (the uv
# bootstrap below) and fails -- the daily wheel is published as `flagtree-hcu` on
# flagos-pypi-daily, never as bare `flagtree`. A distinct name keeps the base hook
# dormant so the explicit install below is the only FlagTree override.
ARG FLAGOS_DAILY_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-daily/simple
ARG FLAGTREE_PIN=0.7.1.dev20261207

# Packages the runtime base / side-dir already provide and that must never be
# reinstalled or clobbered: the base torch and numpy, and the pinned FlagTree triton
# in the /opt/flagtree tree (activated via PYTHONPATH, not on the build-time
# sys.path). The list is written
# to a file and passed to every `uv pip install --excludes` below, which drops
# the named packages from resolution with no error even when a wheel requires
# them, so the base versions stay. Override the build-arg to tune the set.
ARG UV_EXCLUDE_PKGS="numpy torch triton"

# Bootstrap a uv new enough for --excludes (a cached no-op when the base image
# already ships one) and write the exclude list, one bare name per line.
RUN pip install --no-cache-dir -U --index-url "${EXTRA_PYPI}" uv \
    && printf '%s\n' ${UV_EXCLUDE_PKGS} > /etc/flagos-uv-excludes.txt \
    && cat /etc/flagos-uv-excludes.txt

# FlagTree (triton) for dtk2604: stage the pinned daily wheel into /opt/flagtree and
# prepend it to PYTHONPATH so it wins over the base FlagTree, via the repo-wide
# staging-and-swap convention (AGENTS.md "FlagTree Install Convention", the same
# mechanism as the ops-test "Upgrade configured packages" step). Install --no-deps
# into /opt/flagtree.new -- FlagTree is a self-contained triton fork whose runtime
# deps the base already provides -- then swap it over /opt/flagtree only after the
# install succeeds, so a failure leaves the old tree intact. --no-deps resolves
# nothing, so no --excludes / --index-strategy is needed here.
RUN set -eux; \
    rm -fr /opt/flagtree.new; \
    uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --no-deps \
        --index-url "${FLAGOS_DAILY_INDEX_URL}" \
        --allow-insecure-host resource.flagos.net \
        --target /opt/flagtree.new \
        "flagtree-hcu==${FLAGTREE_PIN}"; \
    rm -fr /opt/flagtree; \
    mv /opt/flagtree.new /opt/flagtree

# Activate the pinned FlagTree: prepend /opt/flagtree to PYTHONPATH so the staged
# tree wins over any base-image FlagTree, matching the ops-test upgrade step.
ENV PYTHONPATH=/opt/flagtree:${PYTHONPATH}

# SGLang: the FlagOS repacked srt_empty wheel (+flagos), with scipy pinned below
# the numpy-2 boundary.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${FLAGOS_PYPI}" --extra-index-url "${EXTRA_PYPI}" \
        "sglang==${SGLANG_VERSION}+flagos" \
        "scipy<1.18"

# sgl_kernel import-face shim (distribution sgl-kernel-shim, module sgl_kernel).
# Its version matches sglang 0.5.18, so no SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK
# is required. Zero deps.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${FLAGOS_PYPI}" --extra-index-url "${EXTRA_PYPI}" \
        "sgl-kernel-shim==${SGLANG_VERSION}"

# Vendor-conditional app dep (build-infra deps_app.sglang0.5.18 for hygon).
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${FLAGOS_PYPI}" --extra-index-url "${EXTRA_PYPI}" \
        "compressed-tensors==0.17.0+flagos"

# flagos-optest test-harness deps (installed last): the optest operator tests
# run under pytest, and distro is an optest runtime requirement. Both are
# pure-Python; --excludes keeps the base numpy/torch and the /opt/flagtree
# FlagTree triton out of resolution. Generic packages, so they resolve from the
# public China mirror rather than flagos-pypi-hygon.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${EXTRA_PYPI}" \
        "pytest>=7.1.0" \
        "distro>=1.9.0"

WORKDIR /workspace

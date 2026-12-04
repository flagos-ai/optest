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
# dep (build-infra deps_app.sglang0.5.18 for hygon). torch/triton/flag_gems/
# flagcx come from the dtk26.04 runtime base and are NOT reinstalled. The
# sglang-fl plugin is intentionally omitted for now (per request).
#
# The `+flagos` pin is mandatory: a bare `sglang==0.5.18` would fall through to
# the official wheel on the public fallback and pull a generic torch over the
# vendor torch. `scipy<1.18` rides the sglang install so scipy stays on the
# numpy-1.26 ABI the runtime ships: scipy 1.18+ needs the NumPy 2 ABI, and numpy
# is excluded from resolution (kept at the base 1.26.4), so an unpinned scipy
# would install a build that cannot load against it. `uv pip install --excludes`
# drops numpy/torch/triton from resolution, so the vendor triton in /opt/triton
# is kept instead of a fresh generic triton (this replaces PYTHONPATH=/opt/triton).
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

# Proxy relayed from CI as --build-arg. ARG (not ENV) keeps it out of the image.
ARG http_proxy=
ARG https_proxy=
ARG no_proxy=

SHELL ["/bin/bash", "-c"]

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

# Packages the runtime base / side-dir already provide and that must never be
# reinstalled or clobbered: the base torch and numpy, and the FlagTree triton in
# the /opt/triton side-dir (not on the build-time sys.path). The list is written
# to a file and passed to every `uv pip install --excludes` below, which drops
# the named packages from resolution with no error even when a wheel requires
# them, so the base versions stay. Override the build-arg to tune the set.
ARG UV_EXCLUDE_PKGS="numpy torch triton"

# Bootstrap a uv new enough for --excludes (a cached no-op when the base image
# already ships one) and write the exclude list, one bare name per line.
RUN pip install --no-cache-dir -U --index-url "${EXTRA_PYPI}" uv \
    && printf '%s\n' ${UV_EXCLUDE_PKGS} > /etc/flagos-uv-excludes.txt \
    && cat /etc/flagos-uv-excludes.txt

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
# pure-Python; --excludes keeps the base numpy/torch and the /opt/triton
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

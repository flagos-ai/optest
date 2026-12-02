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
# vendor torch. `scipy<1.18` rides the sglang install because the wheel's
# unconstrained scipy dep otherwise resolves 1.18+ and drags numpy>=2 over the
# runtime's numpy==1.26.4. PYTHONPATH=/opt/triton keeps the side-dir vendor
# triton dist-info visible so pip does not install a fresh generic triton.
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

# DTK environment, baked as ENV so a non-login `docker run ... python3` (the
# import-only verify) sees it without sourcing /etc/profile.d. Re-sync with the
# base image's /opt/dtk/env.sh when the DTK package changes.
ENV ROCM_PATH=/opt/dtk \
    DTKROOT=/opt/dtk \
    HIP_PATH=/opt/dtk/hip \
    HYHAL_PATH=/opt/hyhal
ENV PATH=/opt/dtk/bin:/opt/dtk/hip/bin:/opt/dtk/llvm/bin:/opt/hyhal/bin:${PATH}
ENV LD_LIBRARY_PATH=/opt/dtk/lib:/opt/dtk/lib64:/opt/dtk/hip/lib:/opt/dtk/llvm/lib:/opt/hyhal/lib:/opt/hyhal/lib64:${LD_LIBRARY_PATH}

ARG SGLANG_VERSION=0.5.18
ARG FLAGOS_PYPI=https://resource.flagos.net/repository/flagos-pypi-hygon/simple
ARG EXTRA_PYPI=https://mirrors.cloud.tencent.com/pypi/simple

# SGLang: the FlagOS repacked srt_empty wheel (+flagos), with scipy pinned below
# the numpy-2 boundary.
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir \
        --index-url "${FLAGOS_PYPI}" --extra-index-url "${EXTRA_PYPI}" \
        "sglang==${SGLANG_VERSION}+flagos" \
        "scipy<1.18"

# sgl_kernel import-face shim (distribution sgl-kernel-shim, module sgl_kernel).
# Its version matches sglang 0.5.18, so no SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK
# is required. Zero deps.
RUN pip install --no-cache-dir \
        --index-url "${FLAGOS_PYPI}" --extra-index-url "${EXTRA_PYPI}" \
        "sgl-kernel-shim==${SGLANG_VERSION}"

# Vendor-conditional app dep (build-infra deps_app.sglang0.5.18 for hygon).
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir \
        --index-url "${FLAGOS_PYPI}" --extra-index-url "${EXTRA_PYPI}" \
        "compressed-tensors==0.17.0+flagos"

WORKDIR /workspace

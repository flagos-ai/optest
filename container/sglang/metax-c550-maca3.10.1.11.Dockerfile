# image-tag: sglang0.5.18-metax-c550-maca3.10.1.11
# runner-backend: C550
# SPDX-License-Identifier: Apache-2.0
#
# Standalone metax SGLang image.
#
# The runtime version, FlagTree distribution/version, and FlagGems pin match the existing
# vLLM image for this backend. SGLang follows build-infra's 0.5.18 srt_empty
# route: the torch-free +flagos wheel, the import-face sgl-kernel shim, and
# compressed-tensors==0.17.0+flagos. The target runtime does not yet carry a
# deps_app.sglang0.5.18 key, so compressed-tensors is inherited from the admitted
# SGLang 0.5.18 runtime entries in build-infra/configs.yaml.
#
ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-metax-maca3.10.1.11:2.3.0
FROM ${BASE_IMAGE}

ARG http_proxy=
ARG https_proxy=
ARG no_proxy=

SHELL ["/bin/bash", "-c"]
ENV UV_HTTP_TIMEOUT=600

ARG SGLANG_VERSION=0.5.18
ARG FLAGOS_VENDOR_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-metax/simple
ARG FLAGOS_DAILY_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-daily/simple
ARG EXTRA_PYPI=https://mirrors.aliyun.com/pypi/simple
ARG FLAGTREE_PIN=0.7.1.dev20261222
ARG FLAGGEMS_PIN=5.6.0.dev20261216
ARG UV_EXCLUDE_PKGS="numpy torch triton flagtree flagtree-metax"

RUN pip install --no-cache-dir -U --index-url "${EXTRA_PYPI}" uv \
    && printf '%s\n' ${UV_EXCLUDE_PKGS} > /etc/flagos-uv-excludes.txt \
    && cat /etc/flagos-uv-excludes.txt

# FlagTree is the sole Triton provider. Stage outside site-packages and replace
# /opt/flagtree only after installation succeeds.
RUN set -eux; \
    rm -fr /opt/flagtree.new; \
    uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --no-deps \
        --index-url "${FLAGOS_DAILY_INDEX_URL}" \
        --allow-insecure-host resource.flagos.net \
        --target /opt/flagtree.new \
        "flagtree-metax==${FLAGTREE_PIN}"; \
    rm -fr /opt/flagtree; \
    mv /opt/flagtree.new /opt/flagtree

ENV PYTHONPATH=/opt/flagtree:${PYTHONPATH}

# FlagGems uses the shared repos.yaml pin. Resolve its generic dependency closure
# while excluding only the runtime-owned ABI and FlagTree distributions.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${FLAGOS_DAILY_INDEX_URL}" \
        --extra-index-url "${EXTRA_PYPI}" \
        --allow-insecure-host resource.flagos.net \
        "flag-gems==${FLAGGEMS_PIN}"

# The FlagOS srt_empty wheel owns the complete generic SGLang closure. scipy is
# capped at the NumPy-1.26-compatible line retained from the runtime.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${FLAGOS_VENDOR_INDEX_URL}" \
        --extra-index-url "${EXTRA_PYPI}" \
        --allow-insecure-host resource.flagos.net \
        "sglang==${SGLANG_VERSION}+flagos" \
        "scipy<1.18"

RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${FLAGOS_VENDOR_INDEX_URL}" \
        --extra-index-url "${EXTRA_PYPI}" \
        --allow-insecure-host resource.flagos.net \
        "sgl-kernel-shim==${SGLANG_VERSION}" \
        "compressed-tensors==0.17.0+flagos"

RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${EXTRA_PYPI}" \
        "pytest>=7.1.0" \
        "distro>=1.9.0"

# The MACA runtime ships Hugging Face kernels for its newer Transformers.
# SGLang resolves its own Transformers version and does not need this optional
# integration. Remove the inherited package so importing SGLang does not
# initialize the incompatible hub-kernels API.
RUN uv pip uninstall \
        --python "$(command -v python3 || command -v python)" \
        --break-system-packages kernels

WORKDIR /workspace

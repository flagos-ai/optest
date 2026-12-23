# image-tag: megatron_rl0.18.2-hygon-bw1000-dtk26.10
# runner-backend: BW1000
# SPDX-License-Identifier: Apache-2.0
#
# Standalone hygon Megatron-RL image.
#
# Runtime, FlagTree, and FlagGems follow the same application-image pattern as
# the vendor vLLM Dockerfile. The Megatron package install follows
# build-infra/app/megatron/Containerfile.rl: megatron-core[rl] supplies the
# public RL dependency group, while configs.yaml supplies vendor-conditional
# packages. The target runtime has no megatron_rl0.18.2 deps_app entry, so no
# extra vendor package is added here.
#
# KNOWN BLOCKER: The Hygon vendor index currently has no cp312 megatron-core 0.18.2+0.3.0 wheel; this is a blocked seed until build-infra publishes the DTK 26.10 artifact.
#
ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-hygon-dtk26.10:2.3.0
FROM ${BASE_IMAGE}

ARG http_proxy=
ARG https_proxy=
ARG no_proxy=

SHELL ["/bin/bash", "-c"]
ENV UV_HTTP_TIMEOUT=600

ARG MEGATRON_VERSION=0.18.2+0.3.0
ARG FLAGOS_VENDOR_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-hygon/simple
ARG FLAGOS_DAILY_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-daily/simple
ARG FLAGTREE_PIN=0.7.1.dev20261222
ARG FLAGGEMS_PIN=5.6.0.dev20261216
ARG EXTRA_PYPI=https://mirrors.cloud.tencent.com/pypi/simple
ARG UV_EXCLUDE_PKGS="numpy torch triton flagtree flagtree-hcu-dtk2610"

RUN pip install --no-cache-dir -U --index-url "${EXTRA_PYPI}" uv \
    && printf '%s\n' ${UV_EXCLUDE_PKGS} > /etc/flagos-uv-excludes.txt \
    && cat /etc/flagos-uv-excludes.txt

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

ENV PYTHONPATH=/opt/flagtree:${PYTHONPATH}

# FlagGems uses the shared repos.yaml pin. Keep dependency resolution enabled
# for its generic closure while protecting the runtime ABI and FlagTree overlay.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${FLAGOS_DAILY_INDEX_URL}" \
        --extra-index-url "${EXTRA_PYPI}" \
        --allow-insecure-host resource.flagos.net \
        "flag-gems==${FLAGGEMS_PIN}"

# This is the only Megatron-specific dependency step. Keep dependency
# resolution enabled so the [rl] extra reconstructs the public RL closure.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${FLAGOS_VENDOR_INDEX_URL}" \
        --extra-index-url "${EXTRA_PYPI}" \
        --allow-insecure-host resource.flagos.net \
        "megatron-core[rl]==${MEGATRON_VERSION}"

# flagos-optest runtime tools.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${EXTRA_PYPI}" \
        "pytest>=7.1.0" \
        "distro>=1.9.0"

WORKDIR /workspace


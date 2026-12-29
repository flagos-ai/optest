# image-tag: megatron_rl0.18.2-enflame-s60-tops1.9.29
# runner-backend: S60
# SPDX-License-Identifier: Apache-2.0
#
# Standalone Enflame S60 Megatron-RL image (FlagOS megatron-core wheel).
#
# Adapted from container/megatron/hygon-bw1000-dtk26.04.Dockerfile per direction
# ("reference hygon's sglang/megatron, point the runtime at enflame-tops1.9.29 and
# swap the vendor pypi to the enflame suffix"). Install the FlagOS megatron-core[rl]
# wheel from the Enflame vendor index; the [rl] extra pulls its public RL group from
# the China mirror. torch / triton / flag_gems come from the enflame runtime base.
# FlagTree IS re-pinned on top of the base: the tops1.9.29 daily build
# flagtree-enflame==0.7.1.dev20261222 REPLACES the base's /opt/flagtree tree via the
# repo-wide staging-and-swap convention (see AGENTS.md "FlagTree Install
# Convention"). FlagGems is intentionally left at the base version -- only the vLLM
# images re-pin flag_gems. `uv pip install --excludes` drops numpy/torch/triton so
# the base stack and the pinned /opt/flagtree FlagTree are kept. Like hygon megatron,
# the FlagOS vendor index is used as a plain --index-url without --allow-insecure-host.
#
# TODO(resource.flagos.net offline), confirm against flagos-pypi-enflame once online:
#   1. MEGATRON_VERSION (hygon reference 0.18.2+0.3.0) and that a wheel exists for the
#      enflame tops1.9.29 runtime's Python version. megatron-core 0.18.2+0.3.0 is
#      published cp310 only; if the enflame runtime is not cp310 this needs an
#      enflame-tagged wheel or a source install.
#   2. transformer_engine: megatron-core hard-imports the TE extension
#      (megatron.core.extensions.transformer_engine) at `import megatron.core`, so a
#      tops1.9.29/torch-matched transformer_engine must be installed first. Hygon's TE
#      pin (a dtk2604.torch2100 rebuild) is hardware-specific and does NOT apply here;
#      the enflame TE wheel is unknown while the index is offline. Add it below once
#      known, mirroring the hygon TE block.
#
# Verify goal: `import torch` and `import megatron.core` with no error.
#
# See container/README.md "Standalone per-vendor Dockerfiles".

ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-enflame-tops1.9.29:2.3.0
FROM ${BASE_IMAGE}

# Build-time proxy, sourced by the container-build workflow from the runner's
# /etc/actions-runner-proxy.env and relayed as name-only --build-args (kept out
# of the log). ARG (not ENV) keeps the proxy and its credentials out of the image.
ARG http_proxy=
ARG https_proxy=
ARG no_proxy=

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

# Large vendor / FlagOS wheels download from slow or occasionally flaky vendor
# indexes; raise uv's 30s default per-request timeout (ENV, so every uv pip
# install below inherits it) so a slow body read is not cut off mid-stream.
ENV UV_HTTP_TIMEOUT=600

ARG MEGATRON_VERSION=0.18.2+0.3.0
ARG FLAGOS_PYPI=https://resource.flagos.net/repository/flagos-pypi-enflame/simple
ARG EXTRA_PYPI=https://mirrors.cloud.tencent.com/pypi/simple

# FlagTree (triton fork) for this runtime, pinned to the latest FlagOS daily build.
# The daily repo is a proxying Nexus index on resource.flagos.net (a .net host,
# reached directly). Bump FLAGTREE_PIN to move to a newer daily wheel.
#
# The pin ARG is deliberately NOT named FLAGTREE_VERSION. The runtime base ships a
# pip hook that, when a FLAGTREE_VERSION env var is set, tries to install bare
# `flagtree==<ver>` from the base's flagos-pypi index and aborts the build when that
# version is absent there. ARG values leak into every later RUN as env vars, so an
# ARG named FLAGTREE_VERSION fires that hook on the first `pip install` (the uv
# bootstrap below) and fails -- the daily wheel is published as `flagtree-enflame`
# on flagos-pypi-daily, never as bare `flagtree`. A distinct name keeps the base
# hook dormant so the explicit install below is the only FlagTree override.
ARG FLAGOS_DAILY_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-daily/simple
ARG FLAGTREE_PIN=0.7.1.dev20261222
ARG FLAGGEMS_PIN=5.6.0.dev20261216

# Packages the runtime base already provides and that must never be reinstalled or
# clobbered: base torch/numpy and the FlagTree triton in /opt/flagtree. Written
# one-per-line and passed to every `uv pip install --excludes`.
ARG UV_EXCLUDE_PKGS="numpy torch triton"

# Bootstrap a uv new enough for --excludes and write the exclude list.
RUN pip install --no-cache-dir -U --index-url "${EXTRA_PYPI}" uv \
    && printf '%s\n' ${UV_EXCLUDE_PKGS} > /etc/flagos-uv-excludes.txt \
    && cat /etc/flagos-uv-excludes.txt

# FlagTree (triton) for tops1.9.29: REPLACE the base's /opt/flagtree tree with the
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
        "flagtree-enflame==${FLAGTREE_PIN}"; \
    rm -fr /opt/flagtree; \
    mv /opt/flagtree.new /opt/flagtree

# Activate the pinned FlagTree: prepend /opt/flagtree to PYTHONPATH so the staged
# tree wins over any base-image FlagTree, matching the ops-test upgrade step.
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

# TODO(enflame TE): megatron-core hard-imports the transformer_engine extension at
# `import megatron.core`, so a tops1.9.29/torch-matched transformer_engine wheel must
# be installed here first (hygon does this with a dtk-specific TE pin that does not
# apply to enflame). Add the enflame TE install once its wheel is known.

# megatron-core with the [rl] extra. No --no-deps: the extra must pull its public RL
# group (pydantic / tensorboard / wandb / fastapi / uvicorn / ...), while the runtime
# vendor torch satisfies the wheel's torch>=2.6 so the baked matrix is left intact.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${FLAGOS_PYPI}" --extra-index-url "${EXTRA_PYPI}" \
        "megatron-core[rl]==${MEGATRON_VERSION}"

# flagos-optest test-harness deps (installed last): pytest for the operator tests,
# distro as an optest runtime requirement. Both pure-Python; --excludes keeps the
# base stack and /opt/flagtree out of resolution. Generic packages, so they resolve
# from the public China mirror rather than the FlagOS vendor index.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${EXTRA_PYPI}" \
        "pytest>=7.1.0" \
        "distro>=1.9.0"

WORKDIR /workspace

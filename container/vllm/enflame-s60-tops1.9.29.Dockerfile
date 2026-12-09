# image-tag: vllm0.32.0-enflame-s60-tops1.9.29
# runner-backend: S60
# SPDX-License-Identifier: Apache-2.0
#
# Standalone Enflame S60 vLLM image (empty FlagOS vLLM).
#
# Built FROM the FlagOS Enflame tops1.9.29 runtime, which already provides the TOPS
# stack, torch, triton (FlagTree) and flag_gems. vLLM is the device-agnostic empty
# FlagOS build (vllm==0.32.0+flagos, the same wheel the Ascend image uses) from the
# FlagOS Enflame vendor index; its generic deps resolve from a China mirror.
#
# The FlagOS vllm-plugin-FL layer (flaggems-vllm + VLLM_PLUGINS=fl) is intentionally
# NOT installed here, per direction: this image ships the empty +flagos vLLM only.
# An Enflame platform plugin would be added later once its package is confirmed.
#
# FlagTree (the triton fork) is pinned on top of the base to the tops1.9.29-matched
# daily build flagtree-enflame==0.7.1.dev20261207, REPLACING the base's /opt/flagtree
# tree via the repo-wide staging-and-swap convention (AGENTS.md "FlagTree Install
# Convention"). FlagGems is pinned to the FlagOS daily build on top (AGENTS.md
# "FlagGems overlay").
#
# Verify goal: `import torch`, `import vllm` and `import flag_gems` with no error.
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

# No extra system packages are known to be needed on top of the Enflame runtime.
# If a native build needs system libs, add an apt step here using the shared
# APT_MIRROR convention (AGENTS.md "Mirror conventions"):
#   ARG APT_MIRROR=mirrors.tuna.tsinghua.edu.cn
#   RUN set -eux; \
#       for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do \
#           [ -f "$f" ] || continue; \
#           sed -i -E "s#(archive|security|ports)\.ubuntu\.com#${APT_MIRROR}#g" "$f" || true; \
#       done; \
#       apt-get update; apt-get install -y --no-install-recommends <pkgs>; rm -rf /var/lib/apt/lists/*

ARG VLLM_VERSION=0.32.0+flagos
# FlagOS Enflame vendor index for the +flagos vLLM wheel. Treated as a PROXYING
# index (like flagos-pypi-hygon): --index-url here + EXTRA_PYPI as --extra-index-url.
# TODO(resource.flagos.net offline): confirm the enflame vendor repo name/kind. If
# it is hosted-only (HTTP 500, like flagos-pypi-thead), pin the +flagos wheel by
# exact direct URL and resolve generic deps from EXTRA_PYPI as the sole index.
ARG FLAGOS_VENDOR_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-enflame/simple
ARG EXTRA_PYPI=https://mirrors.aliyun.com/pypi/simple

# FlagTree (triton fork) for tops1.9.29, pinned to the matched FlagOS daily build.
# The pin ARG is deliberately NOT named FLAGTREE_VERSION (the base pip hook fires on
# that env var). The daily wheel is published as flagtree-enflame on
# flagos-pypi-daily, never as bare flagtree.
# flagtree-enflame==0.7.1.dev20261207 is the tops1.9.29-matched daily pin (from
# .github/configs/backends/S60.yaml). Bump FLAGTREE_PIN to move to a newer daily.
ARG FLAGOS_DAILY_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-daily/simple
ARG FLAGTREE_PIN=0.7.1.dev20261207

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
# "FlagTree Install Convention"). Install --no-deps into /opt/flagtree.new, then
# swap it over /opt/flagtree only after success so a failure leaves the old tree
# intact. --no-deps resolves nothing, so no --excludes / --index-strategy is needed.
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

# FlagGems upgrade: replace the base image's flag_gems with the pinned FlagOS daily
# build (repos.yaml defaults.deps.flag-gems, priority 200, no_deps). flag_gems is a
# normal site-packages package (py3-none-any), not the /opt/flagtree tree, so a
# plain --no-deps install takes effect directly over the base copy; --no-deps keeps
# its torch/triton requirements satisfied by the base stack and the pinned
# /opt/flagtree FlagTree. See AGENTS.md "FlagGems overlay".
ARG FLAGGEMS_PIN=5.5.0.dev20261206
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages --no-deps \
        --index-url "${FLAGOS_DAILY_INDEX_URL}" \
        --allow-insecure-host resource.flagos.net \
        "flag-gems==${FLAGGEMS_PIN}"

# Empty FlagOS vLLM (device-agnostic). Deps-on so vLLM's pure-Python requirements
# resolve from the China mirror; --excludes keeps the base torch/numpy and the
# /opt/flagtree FlagTree out of resolution. The +flagos wheel comes from the FlagOS
# Enflame vendor index. No FL plugin / VLLM_PLUGINS, per direction.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${FLAGOS_VENDOR_INDEX_URL}" \
        --extra-index-url "${EXTRA_PYPI}" \
        --allow-insecure-host resource.flagos.net \
        "vllm==${VLLM_VERSION}"

# flagos-optest test-harness deps (installed last): pytest for the operator tests,
# distro as an optest runtime requirement. Both pure-Python; --excludes keeps the
# base stack and /opt/flagtree out of resolution.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${EXTRA_PYPI}" \
        "pytest>=7.1.0" \
        "distro>=1.9.0"

WORKDIR /workspace

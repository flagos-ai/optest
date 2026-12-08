# image-tag: vllm0.32.0-mthreads-mtt-s5000-musa5.3.0
# runner-backend: MTT-S5000
# SPDX-License-Identifier: Apache-2.0
#
# Standalone MooreThreads MTT-S5000 vLLM image (vendor-official vllm_musa stack).
#
# Built FROM the FlagOS MThreads musa5.3.0 runtime (Python 3.12), which already
# provides the MUSA torch stack (torch + torch_musa), triton and flag_gems.
# MThreads ships vLLM as a MUSA-built wheel (vllm 0.32.0+musa) paired with the
# vllm_musa platform plugin (0.1.32) that auto-registers the MUSA backend;
# VLLM_PLUGINS is therefore left unset. Both are prebuilt cp312 wheels from the
# FlagOS flagos-pypi-mthreads repo, installed by direct URL; that repo is also
# the package index, with a China public mirror as the extra index for vLLM's
# pure-Python dependencies (transformers, fastapi, ...). The +musa wheel is built
# against the base's MUSA torch, which already satisfies its torch pin, so a
# deps-on install keeps the base torch / torch_musa stack intact.
#
# FlagTree (the triton fork) is pinned on top of the base: the MUSA 5.3.0 daily
# build flagtree-mthreads-musa5-3-0==0.7.1.dev20261207 REPLACES the base's
# /opt/flagtree tree via the repo-wide staging-and-swap convention (see AGENTS.md
# "FlagTree Install Convention"): install --no-deps into /opt/flagtree.new from
# the FlagOS daily index (resource.flagos.net, a proxying Nexus repo, hence
# --allow-insecure-host), then swap it over the old /opt/flagtree only on success.
# /opt/flagtree is prepended to PYTHONPATH so the pin wins over any base tree; a
# direct site-packages install would be shadowed by /opt/flagtree and never apply.
#
# One image-prep step mirrors .github/scripts/install/mthreads.sh: apt-install
# g++-12 / libstdc++-12-dev / intel-mkl (the MUSA toolchain and the MKL the
# vendor torch links against), then register the MUSA runtime libraries in the
# loader cache so torch resolves them without a login shell. That script's
# apache-tvm-ffi pin and torchada box patch are intentionally deferred.
#
# Verify goal: `import torch_musa, torch, vllm, vllm_musa, flag_gems` and
# `torch.musa.is_available()` with no error.
#
# See container/README.md "Standalone per-vendor Dockerfiles".

ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-mthreads-musa5.3.0:2.3.0
FROM ${BASE_IMAGE}

# Proxy relayed from CI as --build-arg. ARG (not ENV) keeps it out of the image.
ARG http_proxy=
ARG https_proxy=
ARG no_proxy=

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

# System libraries the base image lacks, for the MUSA vendor stack: the C++
# toolchain target extensions compile with and the MKL the vendor torch was
# linked against. Mirrors .github/scripts/install/mthreads.sh (its apache-tvm-ffi
# pin and torchada box patch are intentionally deferred).
RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends g++-12 libstdc++-12-dev intel-mkl; \
    rm -rf /var/lib/apt/lists/*

# Register the MUSA runtime libraries in the dynamic loader cache so torch /
# torch_musa resolve them without a login shell (the ld.so.conf.d step in
# .github/scripts/install/mthreads.sh). Discover the lib dir from the MUSA env
# vars, the mcc location, or the common install prefixes. Best-effort and
# non-fatal: the base image already resolves these libraries (the import verify
# passes) and MUSA_* may be unset in a non-login build shell, so a miss warns and
# relies on the base rather than failing the build.
RUN set -eux; \
    musa=""; \
    for c in "${MUSA_HOME:+${MUSA_HOME}/lib}" "${MUSA_PATH:+${MUSA_PATH}/lib}" \
             "${MUSA_ROOT:+${MUSA_ROOT}/lib}" \
             "$(dirname "$(dirname "$(command -v mcc 2>/dev/null || echo /nonexistent/bin/mcc)")")/lib" \
             /usr/local/musa/lib /opt/musa/lib; do \
        if [ -n "$c" ] && ls "$c"/libmufft.so* >/dev/null 2>&1; then musa="$c"; break; fi; \
    done; \
    if [ -n "$musa" ]; then \
        echo "$musa" > /etc/ld.so.conf.d/flagos-musa.conf; \
        ldconfig; \
        echo "[flagos] MUSA runtime libraries registered from $musa"; \
    else \
        echo "[flagos] WARNING: MUSA lib dir not found at build time; relying on base image resolution"; \
    fi

ARG VLLM_WHEEL=https://resource.flagos.net/repository/flagos-pypi-mthreads/packages/vllm/0.32.0%2Bmusa/vllm-0.32.0%2Bmusa-cp312-cp312-linux_x86_64.whl
ARG VLLM_MUSA_WHEEL=https://resource.flagos.net/repository/flagos-pypi-mthreads/packages/vllm-musa/0.1.32/vllm_musa-0.1.32-cp312-cp312-linux_x86_64.whl
ARG MATE_WHEEL=https://dl.mthreads.com/repo/api/pypi/pypi/mate/0.2.8.post2/mate-0.2.8.post2-py3-none-any.whl#sha256=3ecf328a7e64218b722f4149a6dde8fafda86ef7f3734976ce89bef2dfb05989
ARG TILELANG_MUSA_WHEEL=https://dl.mthreads.com/repo/api/pypi/pypi/tilelang-musa/0.1.12%2Bmusa.5/tilelang_musa-0.1.12%2Bmusa.5-cp38-abi3-linux_x86_64.whl#sha256=dcab436758a669be227beee0af41f0fad63a9e87be964bdc7a04fe7d5d427374
ARG MTHREADS_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-mthreads/simple
ARG EXTRA_PYPI=https://mirrors.aliyun.com/pypi/simple

# FlagTree (triton fork) for this runtime, pinned to the latest FlagOS daily
# build. The daily repo is a proxying Nexus index on resource.flagos.net (a .net
# host, reached directly). Bump FLAGTREE_PIN to move to a newer daily wheel.
#
# The pin ARG is deliberately NOT named FLAGTREE_VERSION. The runtime base ships
# a pip hook that, when a FLAGTREE_VERSION env var is set, tries to install bare
# `flagtree==<ver>` from flagos-pypi-mthreads/hosted and aborts the build when
# that version is absent there. ARG values leak into every later RUN as env vars,
# so an ARG named FLAGTREE_VERSION fires that hook on the first `pip install` (the
# uv bootstrap below) and fails -- the daily wheel is published as
# `flagtree-mthreads-musa5-3-0` on flagos-pypi-daily, never as bare `flagtree`. A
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
# already ships one) and write the exclude list, one bare name per line.
RUN pip install --no-cache-dir -U --index-url "${EXTRA_PYPI}" uv \
    && printf '%s\n' ${UV_EXCLUDE_PKGS} > /etc/flagos-uv-excludes.txt \
    && cat /etc/flagos-uv-excludes.txt

# FlagTree (triton) for musa5.3.0: REPLACE the base's /opt/flagtree tree with the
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
        "flagtree-mthreads-musa5-3-0==${FLAGTREE_PIN}"; \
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

# Vendor MUSA vLLM + the vllm_musa platform plugin, by direct wheel URL. Deps-on
# so vLLM's pure-Python requirements resolve from the flagos-pypi-mthreads index
# (extra China mirror for the rest); the base's MUSA torch already satisfies the
# wheel's torch line, so uv keeps it. --excludes drops numpy/torch/triton from
# resolution so the pinned FlagTree triton in /opt/flagtree is kept instead of a
# fresh generic triton in site-packages. vllm_musa auto-registers the MUSA
# platform (VLLM_PLUGINS unset).
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${MTHREADS_INDEX_URL}" \
        --extra-index-url "${EXTRA_PYPI}" \
        --allow-insecure-host resource.flagos.net \
        "${VLLM_WHEEL}" \
        "${VLLM_MUSA_WHEEL}"

# Native MATE kernels the operator tests rely on; mate pulls in tilelang-musa
# and the apache-tvm-ffi build it needs.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${MTHREADS_INDEX_URL}" \
        --extra-index-url "${EXTRA_PYPI}" \
        --allow-insecure-host resource.flagos.net \
        "${MATE_WHEEL}" \
        "${TILELANG_MUSA_WHEEL}"

# flagos-optest test-harness deps (installed last): the optest operator tests
# run under pytest, and distro is an optest runtime requirement. Both are
# pure-Python; --excludes keeps the base numpy/torch and the /opt/flagtree
# FlagTree triton out of resolution. Generic packages, so they resolve from the
# public China mirror rather than the MUSA index.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${EXTRA_PYPI}" \
        "pytest>=7.1.0" \
        "distro>=1.9.0"

WORKDIR /workspace

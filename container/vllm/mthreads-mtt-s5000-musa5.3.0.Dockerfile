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
# vendor torch links against). The loader-cache setup and torchada header patch
# remain in the OPTest vendor preparation script. The MUSA-specific TVM FFI is
# installed explicitly below.
#
# Verify goal: import the MUSA torch/vLLM and MATE/TileLang/TVM FFI stacks,
# confirm a visible GPU and resolve the vendor FFI's MUSA toolkit directory.
#
# See container/README.md "Standalone per-vendor Dockerfiles".

ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-mthreads-musa5.3.0:2.3.0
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

# System libraries the base image lacks, for the MUSA vendor stack: the C++
# toolchain target extensions compile with and the MKL the vendor torch was
# linked against. Mirrors the system packages in
# .github/scripts/install/mthreads.sh; its torchada box patch remains there.
#
# Point apt at a China mirror (Tsinghua) first, matching the ascend image: the
# base ships the official archive/security.ubuntu.com sources, slow and flaky
# from CN runners. The rewrite is best-effort and non-fatal (|| true), so an
# unexpected sources layout just falls back to the image's own apt sources.
ARG APT_MIRROR=mirrors.tuna.tsinghua.edu.cn
RUN set -eux; \
    for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do \
        [ -f "$f" ] || continue; \
        sed -i -E "s#(archive|security|ports)\.ubuntu\.com#${APT_MIRROR}#g" "$f" || true; \
    done; \
    apt-get update; \
    apt-get install -y --no-install-recommends g++-12 libstdc++-12-dev intel-mkl; \
    rm -rf /var/lib/apt/lists/*

ARG VLLM_WHEEL=https://resource.flagos.net/repository/flagos-pypi-mthreads/packages/vllm/0.32.0%2Bmusa/vllm-0.32.0%2Bmusa-cp312-cp312-linux_x86_64.whl
ARG VLLM_MUSA_WHEEL=https://resource.flagos.net/repository/flagos-pypi-mthreads/packages/vllm-musa/0.1.32/vllm_musa-0.1.32-cp312-cp312-linux_x86_64.whl
ARG MATE_WHEEL=https://dl.mthreads.com/repo/api/pypi/pypi/mate/0.2.8.post2/mate-0.2.8.post2-py3-none-any.whl#sha256=3ecf328a7e64218b722f4149a6dde8fafda86ef7f3734976ce89bef2dfb05989
ARG TILELANG_MUSA_WHEEL=https://dl.mthreads.com/repo/api/pypi/pypi/tilelang-musa/0.1.12%2Bmusa.5/tilelang_musa-0.1.12%2Bmusa.5-cp38-abi3-linux_x86_64.whl#sha256=dcab436758a669be227beee0af41f0fad63a9e87be964bdc7a04fe7d5d427374
ARG MTHREADS_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-mthreads/simple
ARG EXTRA_PYPI=https://mirrors.aliyun.com/pypi/simple

# TVM FFI imports ml_dtypes without declaring it. Keep the verified NumPy-1.26
# compatible build in every deps-on resolution; excluding numpy alone does not
# prevent a newer ml_dtypes wheel from requiring the NumPy-2 C API.
ARG ML_DTYPES_PIN=0.5.4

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

# Packages dropped from every MATE / vLLM resolution below. The list is written
# to a file and passed to each `uv pip install --excludes`, which omits the named
# packages from resolution with no error even when a wheel requires them:
#   - numpy, torch, triton: provided by the runtime base and the /opt/flagtree
#     tree (activated via PYTHONPATH, not the build-time sys.path), and must never
#     be reinstalled or clobbered, so the base versions stay.
#   - apache-tvm-ffi: MATE's deps-on install would otherwise resolve the generic
#     PyPI build, which only exposes _find_cuda_home and breaks the MUSA JIT paths
#     (grouped_topk / qsa_select_paged_decode fail for a missing _find_musa_home).
#     It is excluded from resolution here and the MUSA-specific build is
#     force-installed explicitly after MATE (see below).
# Override the build-arg to tune the set.
ARG UV_EXCLUDE_PKGS="numpy torch triton apache-tvm-ffi"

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
        "${VLLM_MUSA_WHEEL}" \
        "ml_dtypes==${ML_DTYPES_PIN}"

# Native MATE kernels the operator tests rely on, plus the tilelang-musa wheel.
# apache-tvm-ffi is excluded from this resolution (see UV_EXCLUDE_PKGS) so MATE's
# deps-on step cannot pull the generic PyPI build; the MUSA apache-tvm-ffi is
# force-installed in the dedicated step below.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${MTHREADS_INDEX_URL}" \
        --extra-index-url "${EXTRA_PYPI}" \
        --allow-insecure-host resource.flagos.net \
        "${MATE_WHEEL}" \
        "${TILELANG_MUSA_WHEEL}" \
        "ml_dtypes==${ML_DTYPES_PIN}"

# Pin the MUSA apache-tvm-ffi (the vendor build exposing _find_musa_home). MATE's
# deps-on resolution would otherwise leave the generic PyPI apache-tvm-ffi, whose
# CUDA-only _find_cuda_home breaks the MUSA JIT paths (grouped_topk /
# qsa_select_paged_decode). Force-reinstall the MUSA build from the MThreads
# direct index so the final image always carries it; --no-deps keeps the base
# torch stack untouched.
ARG APACHE_TVM_FFI_MUSA=0.1.11.post1+musa.1
ARG MUSA_DIRECT_INDEX_URL=https://dl.mthreads.com/repo/api/pypi/pypi/simple
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages --no-deps --force-reinstall \
        --index-url "${MUSA_DIRECT_INDEX_URL}" \
        "apache-tvm-ffi==${APACHE_TVM_FFI_MUSA}"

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
        "distro>=1.9.0" \
        "ml_dtypes==${ML_DTYPES_PIN}"

WORKDIR /workspace

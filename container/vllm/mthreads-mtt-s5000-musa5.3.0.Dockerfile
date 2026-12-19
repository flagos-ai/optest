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
# Image preparation is kept in this vendor image: install g++-12 /
# libstdc++-12-dev / intel-mkl (the MUSA toolchain and the MKL the vendor torch
# links against) and pin the MUSA apache-tvm-ffi build below. The base image
# already resolves MUSA runtime libraries (the import verify passes), so no
# extra loader-cache registration is needed.
#
# Verify goal: `import torch_musa, torch, vllm, vllm_musa, flag_gems` and
# `torch.musa.is_available()` with no error.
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
# linked against.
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
# Full vllm_musa [musa] extras. All come from the MThreads index (direct URLs),
# including MThreads' own DeepGEMM build (not the public deep-gemm package).
ARG MATE_MUBIN_WHEEL=https://dl.mthreads.com/repo/api/pypi/pypi/mate-mubin/0.2.8.post2/mate_mubin-0.2.8.post2-py3-none-any.whl#sha256=ecb7de46a76ee1196045a7fba67186b3ba21dfb55fb3768ecf9c92bf07c6aad0
ARG FLASH_ATTN_3_WHEEL=https://dl.mthreads.com/repo/api/pypi/pypi/flash-attn-3/0.2.8.post2+musa/flash_attn_3-0.2.8.post2+musa-py3-none-any.whl#sha256=415a8df2c1e183aa8858721db2a26799b565a1db897008ead045ab33882abc75
ARG FLASH_MLA_WHEEL=https://dl.mthreads.com/repo/api/pypi/pypi/flash-mla/0.2.8.post2+musa/flash_mla-0.2.8.post2+musa-py3-none-any.whl#sha256=8d0e2b3ae4dbfc30921d2480517981bc1a3089d348287fc620589ac5f334a780
ARG DEEP_GEMM_WHEEL=https://dl.mthreads.com/repo/api/pypi/pypi/deep-gemm/0.2.8.post2+musa/deep_gemm-0.2.8.post2+musa-py3-none-any.whl#sha256=14e3618398bea80848b9f9d819c0a9a969e6d16ab09e39d4a261a89d2b3e38b6
ARG FLASHINFER_PYTHON_WHEEL=https://dl.mthreads.com/repo/api/pypi/pypi/flashinfer-python/0.2.8.post2+musa/flashinfer_python-0.2.8.post2+musa-py3-none-any.whl#sha256=0a60ecbfa84f299a67b18a30f9010ea3fd9459e6001d6839f674d1c2ccd9100c
ARG SAGEATTENTION_WHEEL=https://dl.mthreads.com/repo/api/pypi/pypi/sageattention/0.2.8.post2+musa/sageattention-0.2.8.post2+musa-py3-none-any.whl#sha256=09decbed02f398e2de7922e5a400d79a17372f0c73788606da94b1b5cc672060
ARG DEEP_EP_WHEEL=https://dl.mthreads.com/repo/api/pypi/pypi/deep-ep/1.1.0+musa5.2.0torch2.13.0.post1/deep_ep-1.1.0+musa5.2.0torch2.13.0.post1-cp312-cp312-linux_x86_64.whl#sha256=3fc1554170808d8f76efcccbbf945bb8baec4d7f93fe4918609147d7c3b404f1
ARG TORCH_C_DLPACK_EXT_WHEEL=https://dl.mthreads.com/repo/api/pypi/pypi/torch-c-dlpack-ext/0.1.5/torch_c_dlpack_ext-0.1.5-cp312-cp312-manylinux_2_34_x86_64.whl#sha256=d179bea994b9f89dd2b2f9077add3d19754cde6521321bf8f033cd0f5f57d937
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
#   - ml-dtypes: MATE / tilelang deps-on would resolve ml-dtypes 0.7.0, which
#     requires numpy>=2 and drags in the NumPy 2 ABI the base numpy 1.26.4 cannot
#     load (`import tvm_ffi` then fails with a NumPy C-API mismatch). It is excluded
#     here and the numpy<2-compatible ml-dtypes 0.5.4 is pinned in the same explicit
#     step as apache-tvm-ffi below.
#   - full vllm_musa [musa] extras (mate-mubin, flash-attn-3, flash-mla, deep-gemm,
#     flashinfer-python, sageattention, deep-ep, torch-c-dlpack-ext): MATE/vLLM
#     deps-on must not resolve generic or public builds. They are installed from
#     fixed MThreads wheel URLs in the dedicated step below.
# Override the build-arg to tune the set.
ARG UV_EXCLUDE_PKGS="numpy torch triton apache-tvm-ffi ml-dtypes mate-mubin flash-attn-3 flash-mla deep-gemm flashinfer-python sageattention deep-ep torch-c-dlpack-ext"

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
        "${TILELANG_MUSA_WHEEL}"

# Pin the MUSA apache-tvm-ffi (the vendor build exposing _find_musa_home) and the
# numpy<2-compatible ml-dtypes. MATE's deps-on resolution would otherwise leave the
# generic PyPI apache-tvm-ffi, whose CUDA-only _find_cuda_home breaks the MUSA JIT
# paths (grouped_topk / qsa_select_paged_decode), and would pull ml-dtypes 0.7.0,
# which needs numpy>=2. Both are excluded from the MATE resolution above and pinned
# here: force-reinstall the MUSA apache-tvm-ffi from the MThreads direct index and
# ml-dtypes 0.5.4 from the public mirror (ml-dtypes is not on the MUSA index, hence
# the extra index + unsafe-best-match). --no-deps keeps the base torch/numpy stack
# untouched.
ARG APACHE_TVM_FFI_MUSA=0.1.11.post1+musa.1
ARG ML_DTYPES_MUSA=0.5.4
ARG MUSA_DIRECT_INDEX_URL=https://dl.mthreads.com/repo/api/pypi/pypi/simple
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages --no-deps --force-reinstall \
        --index-strategy unsafe-best-match \
        --index-url "${MUSA_DIRECT_INDEX_URL}" \
        --extra-index-url "${EXTRA_PYPI}" \
        "apache-tvm-ffi==${APACHE_TVM_FFI_MUSA}" \
        "ml-dtypes==${ML_DTYPES_MUSA}"

# Complete the vllm_musa [musa] extra. These wheels are all built for MUSA and are
# index-independent direct URLs; their only dependencies are the already-installed
# MATE 0.2.8.post2 (flash/deep-gemm extras) and base torch (torch-c-dlpack-ext), so
# dependency resolution stays enabled. deep-gemm is the MThreads-specific build
# required by the fused-MoE path (the public deep-gemm package is not equivalent).
# Installed after MATE so the MUSA extra versions win over any MATE deps-on choice.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-url "${MUSA_DIRECT_INDEX_URL}" \
        "${MATE_MUBIN_WHEEL}" \
        "${FLASH_ATTN_3_WHEEL}" \
        "${FLASH_MLA_WHEEL}" \
        "${DEEP_GEMM_WHEEL}" \
        "${FLASHINFER_PYTHON_WHEEL}" \
        "${SAGEATTENTION_WHEEL}" \
        "${DEEP_EP_WHEEL}" \
        "${TORCH_C_DLPACK_EXT_WHEEL}"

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

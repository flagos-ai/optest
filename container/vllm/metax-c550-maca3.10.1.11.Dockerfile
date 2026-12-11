# image-tag: vllm0.30.0-metax-c550-maca3.10.1.11
# runner-backend: C550
# SPDX-License-Identifier: Apache-2.0
#
# Standalone MetaX C550 vLLM image (vendor-official vllm_metax adapter).
#
# TEMPORARY 0.30 stopgap. The maca3.10.1.11:2.3.0 runtime was rebuilt (torch
# 2.13) in anticipation of the vendor's upcoming vLLM 0.32; that release slipped,
# so this image pins the latest shipping MetaX stack instead -- vllm_metax
# 0.30.0, which the vendor builds as a maca3.9.0 / torch 2.10 wheel. The base now
# carries torch 2.13, but vllm_metax 0.30.0's compiled extensions are built
# against the torch 2.10 ABI, so torch is rolled back to the matching MetaX wheel
# (torch 2.10.0+metax3.9.0.8) before the adapter is installed. Replace this with a
# native maca3.10 / torch 2.13 vllm_metax once the vendor publishes vLLM 0.32.
#
# Recipe follows the green optest recipe (flagos-ai/optest#84): upstream vLLM
# 0.30.0 base + xgrammar + the MetaX platform wheels (apache-tvm-ffi 0.1.11+maca,
# mcoplib 0.4.15) installed --no-deps, then vllm_metax 0.30.0 installed deps-on so
# the vendor adapter pulls vLLM's pure-Python runtime closure (pyzmq, cbor2,
# starlette, requests, psutil, ...). `uv pip install --excludes` keeps the base
# torch / triton (FlagTree) / numpy / flagcx matrix and the pinned MetaX vendor
# wheels from being re-pinned by that resolution. VLLM_PLUGINS is left UNSET so
# vllm_metax auto-registers as the MACA platform plugin (an empty allowlist would
# load no plugins).
#
# Verify goal (import-only): `import torch, vllm, vllm_metax`, vllm_metax is the
# registered vLLM platform, and `torch.cuda.is_available()` is reported.
#
# See container/README.md "Standalone per-vendor Dockerfiles".

ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-metax-maca3.10.1.11:2.3.0
FROM ${BASE_IMAGE}

# Build-time proxy, sourced by the container-build workflow from the runner's
# /etc/actions-runner-proxy.env and relayed as name-only --build-args (kept out
# of the log). ARG (not ENV) keeps the proxy and its credentials out of the image.
ARG http_proxy=
ARG https_proxy=
ARG no_proxy=

# Platform-wide MetaX env, required on every metax image. Baked as ENV so a
# non-login `docker run ... python` sees it without sourcing a profile.
ENV MACA_DIRECT_DISPATCH=1 \
    FLAGTREE_BACKEND=metax

# Large vendor/FlagOS wheels (the torch 2.10 rollback wheel, vllm_metax) download
# from slow MetaX / FlagOS indexes; raise uv's 30s default per-request timeout so
# a slow body read is not cut off mid-stream. The first 0.30 build failed exactly
# here -- a torch-wheel body read from repos.metax-tech.com dropped.
ENV UV_HTTP_TIMEOUT=600

# Package indexes. FlagOS daily carries FlagTree/FlagGems dev wheels; the MetaX
# vendor wheels are pinned direct URLs below. A public China mirror is the extra
# index for xgrammar and upstream vLLM. All .net/.cn indexes stay off any proxy
# (handled on the runner).
ARG FLAGOS_PYPI_DAILY=https://resource.flagos.net/repository/flagos-pypi-daily/simple
ARG FLAGOS_PYPI=https://resource.flagos.net/repository/flagos-pypi-metax/simple
ARG EXTRA_PYPI=https://mirrors.cloud.tencent.com/pypi/simple

# MetaX vendor wheels, pinned by sha256 direct URL (index-independent). vllm_metax
# 0.30.0 is a maca3.9.0 / torch 2.10 build, so the whole trio is the maca3.9 line:
#   torch        2.10.0+metax3.9.0.8   (rollback target; base ships torch 2.13)
#   mcoplib      0.4.15+...maca3.9.0.31.torch2.10
#   vllm_metax   0.30.0+gfa7ea7.d20261121.maca3.9.0.1010.torch2.10.0
# apache-tvm-ffi 0.1.11+maca is abi3 and version-agnostic here.
ARG TORCH_WHEEL=https://repos.metax-tech.com/r/maca-pypi/packages/torch/2.10.0+metax3.9.0.8/torch-2.10.0+metax3.9.0.8-cp312-cp312-linux_x86_64.whl#sha256=a33a39b84b41dfb54d28b52ba443efedf99b0a6f07ade91ebf62830099d9decd
ARG APACHE_TVM_FFI_WHEEL=https://repos.metax-tech.com/r/maca-pypi/packages/apache-tvm-ffi/0.1.11+maca/apache_tvm_ffi-0.1.11+maca-cp312-abi3-linux_x86_64.whl#sha256=266a9267ff07678c2f18b920c30c3cd0b0c5b0c52971e822714a7cc256bfe060
ARG MCOPLIB_WHEEL=https://repos.metax-tech.com/r/maca-pypi/packages/mcoplib/0.4.15+g71cf364.maca3.9.0.31.torch2.10/mcoplib-0.4.15+g71cf364.maca3.9.0.31.torch2.10-cp312-cp312-linux_x86_64.whl#sha256=829e620903e1ffaacc54b21d544cad96e075d32e2ec37c06b4a06c338557612d
ARG VLLM_METAX_WHEEL=https://repos.metax-tech.com/r/maca-pypi/packages/vllm-metax/0.30.0+gfa7ea7.d20261121.maca3.9.0.1010.torch2.10.0/vllm_metax-0.30.0+gfa7ea7.d20261121.maca3.9.0.1010.torch2.10.0-cp312-cp312-linux_x86_64.whl#sha256=c216535f8f4fe660839e7af19ca666df9f1e779c0946c9fd72746407c53d1329
# Upstream vLLM 0.30.0 wheel (public China mirror), installed --no-deps -- the
# vendor vllm_metax adapter supplies the MACA device backend and registers the
# platform. NOTE: the canonical metax pattern is an empty-mode (VLLM_TARGET_DEVICE
# =empty) vLLM base, but FlagOS publishes no prebuilt empty 0.30 wheel (only
# 0.24/0.32 +flagos). The import-verify asserts current_platform is vllm_metax,
# which confirms whether this upstream wheel suffices or an empty build is needed.
# cp38-abi3 covers the base's Python 3.12.
ARG VLLM_WHEEL=https://mirrors.cloud.tencent.com/pypi/packages/1a/25/f5087a8f382e197a73672768b389d020b9d92e38371c3b0fc6dd883bbb34/vllm-0.30.0-cp38-abi3-manylinux_2_28_x86_64.whl#sha256=ef52ee58c410ead0b8afb190838fa4cbcb52075596f67862a03859d984966ac4

# FlagTree provides `import triton` with the MACA ABI. Install into /opt/flagtree
# via a staging swap so a failed install never replaces a working tree, then
# prepend it to PYTHONPATH. Pinned to a current FlagOS daily (the older
# dev20261125 the C550 backend config names has rolled off the daily index).
RUN rm -rf /opt/flagtree.new \
    && uv pip install --python /flagos/bin/python --no-deps \
        --index-url "${FLAGOS_PYPI_DAILY}" --extra-index-url "${EXTRA_PYPI}" \
        --index-strategy unsafe-best-match \
        --target /opt/flagtree.new \
        flagtree-metax==0.7.1.dev20261207 \
    && rm -rf /opt/flagtree \
    && mv /opt/flagtree.new /opt/flagtree
ENV PYTHONPATH=/opt/flagtree:${PYTHONPATH}

# FlagGems (--no-deps: leave the pinned torch/triton/numpy untouched).
RUN uv pip install --python /flagos/bin/python --no-deps \
        --index-url "${FLAGOS_PYPI_DAILY}" --extra-index-url "${EXTRA_PYPI}" \
        --index-strategy unsafe-best-match \
        flag-gems==5.5.0.dev20261206

# Roll torch back to the vllm_metax 0.30.0 ABI (torch 2.10.0+metax3.9.0.8). The
# base image carries torch 2.13 for the not-yet-shipped vLLM 0.32; vllm_metax
# 0.30.0's native extensions are built against torch 2.10, so a 2.13 base would
# fail to import them. --no-deps swaps only the torch wheel; the base already
# satisfies torch's Python deps, and numpy is pinned <2 at the end.
RUN uv pip install --python /flagos/bin/python --no-deps \
        --index-url "${EXTRA_PYPI}" \
        "${TORCH_WHEEL}"

# Packages to keep OUT of the vllm_metax deps-on resolution below: the base MetaX
# ABI stack (numpy/torch/torchvision/torchaudio/torchcodec), the /opt/flagtree
# triton (on PYTHONPATH, not a site-packages dist), flagcx, and every pinned
# MetaX vendor + compiled wheel vllm_metax declares (apache-tvm-ffi, mcoplib, apex,
# the flash/mamba/rotary fused kernels, tilelang, deep_gemm, lmcache, mixl,
# mooncake, ...). The base image, the torch-2.10 rollback and the direct-URL wheels
# already provide these; --excludes drops them from resolution with no error even
# when vllm_metax requires them, so none is re-pinned to a +metax/+maca build
# absent from these indexes. Written one bare name per line; override via
# --build-arg UV_EXCLUDE_PKGS=... to retune. Assumes the base ships a uv new enough
# for --excludes (verified on uv 0.13.9); add `pip install -U uv` here if not.
ARG UV_EXCLUDE_PKGS="numpy torch torchvision torchaudio torchcodec triton flagtree flagtree-metax flagcx apex block_sparse_attn apache-tvm-ffi mcoplib mcpy tilelang deep_gemm lmcache mixl mooncake-transfer-engine maca-python xgrammar causal_conv1d dropout_layer_norm flash_attn flash_attn_3 flash_mla flashinfer fused_dense_lib mamba_ssm mctlassEx rotary_emb xentropy_cuda_lib deep_ep torch-c-dlpack-ext"
RUN printf '%s\n' ${UV_EXCLUDE_PKGS} > /etc/flagos-uv-excludes.txt \
    && cat /etc/flagos-uv-excludes.txt

# vLLM base + MetaX platform wheels, all --no-deps and WITHOUT any -c constraint.
# Upstream vLLM pins a non-maca apache-tvm-ffi, but the MetaX stack needs
# 0.1.11+maca, so a base-image constraint freeze must not re-pin (and block) it.
# Upstream vLLM 0.30.0 also declares the NVIDIA CUDA wheels (nvidia-cuda-nvcc /
# nvrtc / runtime, cudnn-frontend, cutlass-dsl, nvvm, ...), so it stays --no-deps
# here: a deps-on upstream vLLM drags ~14 nvidia-* packages onto this MACA image
# (confirmed by a dry-run resolve). The maca runtime closure comes from the
# vllm_metax deps-on step below instead. Direct wheel URLs are index-independent;
# xgrammar resolves from the indexes.
RUN uv pip install --python /flagos/bin/python --no-deps \
        --index-url "${FLAGOS_PYPI}" --extra-index-url "${EXTRA_PYPI}" \
        --index-strategy unsafe-best-match \
        "${VLLM_WHEEL}" \
        "xgrammar==0.2.9" \
        "${APACHE_TVM_FFI_WHEEL}" \
        "${MCOPLIB_WHEEL}"

# vllm_metax adapter, installed DEPS-ON (with --excludes) so its pure-Python
# runtime closure -- pyzmq, cbor2, requests, psutil, starlette, transformers,
# fastapi, ... -- resolves automatically instead of being hand-listed and kept in
# sync by chasing ModuleNotFoundError. The maca fork's metadata is the right source
# for a MetaX image: it carries no nvidia-* deps, unlike upstream vLLM. --excludes
# holds the base torch / triton (FlagTree) / numpy / flagcx matrix and the pinned
# MetaX vendor wheels installed above, so the deps-on resolution adds only the
# portable runtime deps. The exact vllm_metax 0.30.0 closure was dry-run resolved
# (142 packages, no nvidia-*) against FLAGOS_PYPI + EXTRA_PYPI with this exclude
# list before landing.
RUN uv pip install --python /flagos/bin/python \
        --index-url "${FLAGOS_PYPI}" --extra-index-url "${EXTRA_PYPI}" \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        "${VLLM_METAX_WHEEL}"

# Replace flagcx and torchaudio with torch-2.10 ABI builds. The base image ships
# both compiled against its torch 2.13 ABI, which the torch 2.10 rollback above
# breaks. flagcx (the FlagOS collective-comm library that FlagTree uses for
# multi-GPU) registers as a torch device-backend extension torch auto-loads on
# every `import torch`; its base _C.so references a torch 2.13 symbol
# (c10::ValueError) absent from torch 2.10, so the autoload raises "undefined
# symbol ... Failed to load the backend extension: flagcx" and every `import
# torch` in the image then fails. torchaudio has the same orphaned-ABI break.
#
# flagcx's _C.so binds to the torch VERSION, not the maca label: the MACA SDK
# sonames (mccl/mcruntime/mccompiler) are resolved from the runtime at load, not
# shipped in the wheel. So the torch-2.10 flagcx build -- published as
# flagcx-0.14.1+maca3.8.1.3 (built against torch 2.10.0+metax3.8.1.0) -- is the
# one that loads against this torch 2.10.0+metax3.9.0.8 stack, even though the
# maca label differs; no maca3.9.0 flagcx is published anywhere. torchaudio has
# an exact-stack build (metax3.9.0.8/torch2.10). Both --no-deps so neither
# re-pins torch/numpy; uninstall first so the direct-URL wheels cleanly replace
# the base's torch-2.13 builds.
ARG FLAGCX_WHEEL=https://resource.flagos.net/repository/flagos-pypi-metax/packages/flagcx/0.14.1+maca3.8.1.3/flagcx-0.14.1+maca3.8.1.3-cp312-cp312-linux_x86_64.whl#sha256=284585750cad8cc9f02d4a9f0c83e7a76e4ed635d86686a13fe55d330f91a268
ARG TORCHAUDIO_WHEEL=https://repos.metax-tech.com/r/maca-pypi/packages/torchaudio/2.4.1+metax3.9.0.8torch2.10/torchaudio-2.4.1+metax3.9.0.8torch2.10-cp312-cp312-linux_x86_64.whl#sha256=29ba10444d52633d4bdf02286292a86051ce0b0fa778af4d3b292eae5d1a8698
RUN uv pip uninstall --python /flagos/bin/python torchaudio flagcx || true \
    && uv pip install --python /flagos/bin/python --no-deps \
        --index-url "${EXTRA_PYPI}" \
        "${FLAGCX_WHEEL}" \
        "${TORCHAUDIO_WHEEL}"

# optest metax-group test extras (scikit-learn, xgboost). These are NOT in vLLM's
# or vllm_metax's own dependency closure -- the deps-on step above does not pull
# them -- so install them explicitly, with deps but pinning numpy<2 so neither
# pulls the NumPy 2 ABI that torch-metax (numpy 1.26) cannot load.
RUN uv pip install --python /flagos/bin/python \
        --index-url "${EXTRA_PYPI}" \
        --index-strategy unsafe-best-match \
        "scikit-learn>=1.4,<2.0" \
        "xgboost==3.3.0" \
        "numpy<2"

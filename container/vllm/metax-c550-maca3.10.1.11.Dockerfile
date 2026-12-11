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
# Verify goal (import-only): torch, torchvision, torchaudio, flash_attn,
# flashinfer, apex, flagcx, vllm and vllm_metax all import; vllm_metax is the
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
ARG MACA_PYPI=https://repos.metax-tech.com/r/maca-pypi/simple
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

# Packages to keep OUT of the vllm_metax deps-on resolution below. Keep this
# list limited to packages the base image actually provides, plus the MetaX
# wheels installed explicitly later in this file: the base MetaX ABI stack
# (numpy/torch/torchvision/torchaudio/torchcodec), the /opt/flagtree triton,
# flagcx, and the pinned apache-tvm-ffi/mcoplib/xgrammar/flash/apex/
# block_sparse_attn wheels. Everything else -- mctlassEx, tilelang, deep_gemm,
# lmcache, mamba_ssm, mcpy, mooncake, deep_ep, ... -- MUST stay in the deps-on
# resolution: vllm_metax declares them, and the base does not provide them.
# Excluding a package that is absent makes uv skip it silently, which is exactly
# how mctlassEx went missing and broke the bf16 fused-MoE baseline. Written one
# bare name per line; override via --build-arg UV_EXCLUDE_PKGS=... to retune.
ARG UV_EXCLUDE_PKGS="numpy torch torchvision torchaudio torchcodec triton flagtree flagtree-metax flagcx apex apache-tvm-ffi mcoplib xgrammar flash_attn flash_mla flashinfer block_sparse_attn"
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

# vllm_metax adapter, installed DEPS-ON (with --excludes) so its runtime closure
# -- pyzmq, cbor2, starlette, mctlassEx, tilelang, deep_gemm, ... -- resolves
# automatically. MACA_PYPI is required here: the MetaX-specific wheels live on
# repos.metax-tech.com, not on FLAGOS_PYPI or the Tencent mirror. Without it the
# resolver fails on the first vendor wheel (for example causal-conv1d); with the
# old, oversized exclude list it silently skipped them instead. --excludes now
# keeps only the base ABI stack and the explicitly pinned wheels.
RUN uv pip install --python /flagos/bin/python \
        --index-url "${FLAGOS_PYPI}" \
        --extra-index-url "${MACA_PYPI}" \
        --extra-index-url "${EXTRA_PYPI}" \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        "${VLLM_METAX_WHEEL}"

# Replace every base compiled wheel with a torch-2.10 ABI build. The base image
# ships torchvision, torchaudio, torchcodec, flash_attn, flashinfer, flash_mla,
# flash-linear-attention, apex and flagcx compiled against torch 2.13; the
# rollback above breaks all of them. torchvision fails at import
# (`torchvision::nms` is missing), flash_attn fails to load (`c10::ValueError`
# undefined), and the rest fail only when a kernel is first used. flagcx (the
# FlagOS collective-comm library that FlagTree uses for multi-GPU) registers as
# a torch device-backend extension torch auto-loads on every `import torch`; its
# base _C.so references a torch 2.13 symbol absent from torch 2.10, so the
# autoload raises "undefined symbol ... Failed to load the backend extension:
# flagcx" and every `import torch` in the image then fails.
#
# flagcx's _C.so binds to the torch VERSION, not the maca label: the MACA SDK
# sonames (mccl/mcruntime/mccompiler) are resolved from the runtime at load, not
# shipped in the wheel. So the torch-2.10 flagcx build -- published as
# flagcx-0.14.1+maca3.8.1.3 (built against torch 2.10.0+metax3.8.1.0) -- is the
# one that loads against this torch 2.10.0+metax3.9.0.8 stack, even though the
# maca label differs; no maca3.9.0 flagcx is published anywhere. All other
# wheels have exact metax3.9.0.8/torch2.10 builds. Install --no-deps so none
# re-pins torch/numpy; uninstall first so the direct-URL wheels cleanly replace
# the base's torch-2.13 builds.
ARG FLAGCX_WHEEL=https://resource.flagos.net/repository/flagos-pypi-metax/packages/flagcx/0.14.1+maca3.8.1.3/flagcx-0.14.1+maca3.8.1.3-cp312-cp312-linux_x86_64.whl#sha256=284585750cad8cc9f02d4a9f0c83e7a76e4ed635d86686a13fe55d330f91a268
ARG TORCHAUDIO_WHEEL=https://repos.metax-tech.com/r/maca-pypi/packages/torchaudio/2.4.1+metax3.9.0.8torch2.10/torchaudio-2.4.1+metax3.9.0.8torch2.10-cp312-cp312-linux_x86_64.whl#sha256=29ba10444d52633d4bdf02286292a86051ce0b0fa778af4d3b292eae5d1a8698
# The torch rollback leaves every base wheel built against torch 2.13 on an
# incompatible ABI. torchvision fails at import (`torchvision::nms` is missing),
# flash_attn fails to load (`c10::ValueError` undefined), and the remaining
# flash/apex/torchcodec wheels are latent failures. Pin the matching MetaX
# torch-2.10 builds here and replace the base copies below.
ARG TORCHVISION_WHEEL=https://repos.metax-tech.com/r/maca-pypi/packages/torchvision/0.25.0+metax3.9.0.8torch2.10/torchvision-0.25.0+metax3.9.0.8torch2.10-cp312-cp312-linux_x86_64.whl#sha256=d18743f570a27d5500e2e1032c086000fe94aa09d823c2db31fdb96f557d3a7c
ARG TORCHCODEC_WHEEL=https://repos.metax-tech.com/r/maca-pypi/packages/torchcodec/0.6.0+metax3.9.0.8torch2.10/torchcodec-0.6.0+metax3.9.0.8torch2.10-cp312-cp312-linux_x86_64.whl#sha256=19e889b7ab63244280c57bfe748d3362fd61d4ae893682d21c29f3b0b3ab5998
ARG FLASH_ATTN_WHEEL=https://repos.metax-tech.com/r/maca-pypi/packages/flash-attn/2.6.3+metax3.9.0.8torch2.10/flash_attn-2.6.3+metax3.9.0.8torch2.10-cp312-cp312-linux_x86_64.whl#sha256=006bedf51877c5a1b01a6790d5688c249c520065b980ef2fcd54d33ac84a32ae
ARG FLASHINFER_WHEEL=https://repos.metax-tech.com/r/maca-pypi/packages/flashinfer/0.2.6+metax3.9.0.8torch2.10/flashinfer-0.2.6+metax3.9.0.8torch2.10-cp312-cp312-linux_x86_64.whl#sha256=1a8025793de99c0ae97efa823845e00b5e89bc4826de3a04392595f3685de5af
ARG FLASH_MLA_WHEEL=https://repos.metax-tech.com/r/maca-pypi/packages/flash-mla/1.0.1+metax3.9.0.8torch2.10/flash_mla-1.0.1+metax3.9.0.8torch2.10-cp312-cp312-linux_x86_64.whl#sha256=842eb5a6940ffd1ebbae9656b896284e22f533c04f6885337538f19a93f24a80
ARG FLA_WHEEL=https://repos.metax-tech.com/r/maca-pypi/packages/flash-linear-attention/0.5.0+metax3.9.0.8torch2.10/flash_linear_attention-0.5.0+metax3.9.0.8torch2.10-cp312-cp312-linux_x86_64.whl#sha256=ccb08d5ae7bc08d592c0879055e764f41155b947b6f337605a05e46e02b1767c
ARG APEX_WHEEL=https://repos.metax-tech.com/r/maca-pypi/packages/apex/0.1+metax3.9.0.8torch2.10/apex-0.1+metax3.9.0.8torch2.10-cp312-cp312-linux_x86_64.whl#sha256=dd7549c0b72bc1e65822dbce426b44224cab1c48649771681d7567f5f4995d89
ARG BLOCK_SPARSE_ATTN_WHEEL=https://repos.metax-tech.com/r/maca-pypi/packages/block-sparse-attn/0.0.2+metax3.9.0.8torch2.10/block_sparse_attn-0.0.2+metax3.9.0.8torch2.10-cp312-cp312-linux_x86_64.whl#sha256=1ea813d792fab8c98cffae823be01b5a9b3bbdba0a29224b173d143240000284
RUN uv pip uninstall --python /flagos/bin/python \
        torchaudio torchvision torchcodec \
        flash_attn flashinfer flash_mla flash-linear-attention apex block_sparse_attn flagcx || true \
    && uv pip install --python /flagos/bin/python --no-deps \
        --index-url "${EXTRA_PYPI}" \
        "${FLAGCX_WHEEL}" \
        "${TORCHAUDIO_WHEEL}" \
        "${TORCHVISION_WHEEL}" \
        "${TORCHCODEC_WHEEL}" \
        "${FLASH_ATTN_WHEEL}" \
        "${FLASHINFER_WHEEL}" \
        "${FLASH_MLA_WHEEL}" \
        "${FLA_WHEEL}" \
        "${APEX_WHEEL}" \
        "${BLOCK_SPARSE_ATTN_WHEEL}"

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

# Guard the ABI rollback: any distribution carrying the base torch-2.13 tag
# means a compiled wheel was left behind. This catches both a newly added base
# package and a future omission from the uninstall/install block above.
RUN python3 - <<'PY'
import importlib.metadata as md

bad = []
for dist in md.distributions():
    name = dist.metadata.get("Name", "")
    version = dist.version or ""
    if "torch2.13" in version or "metax3.10" in version:
        bad.append(f"{name}=={version}")

if bad:
    raise SystemExit(
        "torch2.10 image still contains torch2.13 ABI wheels:\n" + "\n".join(bad)
    )
print("torch2.10 ABI check passed")
PY

# Import-only smoke check. Keep torchvision/flash_attn here: both used to pass
# the image build while failing at the first vLLM/test import. torchcodec is
# ABI-replaced above but additionally needs system FFmpeg, so video users must
# install it separately; it is intentionally not in this import gate.
RUN python3 - <<'PY'
import torch
import torchvision
import torchaudio
import flash_attn
import flashinfer
import apex
import flagcx
import mctlassEx
import vllm
import vllm_metax

print("torch", torch.__version__)
print("torchvision", torchvision.__version__)
print("torchaudio", torchaudio.__version__)
print("vllm", vllm.__version__)
print("vllm_metax", vllm_metax.__version__)
PY

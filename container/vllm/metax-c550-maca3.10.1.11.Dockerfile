# image-tag: vllm0.32.0-metax-c550-maca3.10.1.11
# runner-backend: C550
# SPDX-License-Identifier: Apache-2.0
#
# MetaX C550 vLLM 0.32 image.
#
# The base image is deliberately used directly.  It contains the MACA SDK and
# the managed Python runtime is created here, so no torch-2.13 runtime layer is
# inherited.  The vendor vllm-metax wheel was built against torch 2.10.  The
# public MetaX index currently publishes the matching cp312 wheels on the
# 3.10.3.3 torch-2.10 line (the wheel metadata still says 3.10.1.2); those
# concrete wheels are pinned below and the image verify step checks the ABI on a
# real C550 runner.

ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-base/flagos-base-metax-maca3.10.1.11:2.3.0
FROM ${BASE_IMAGE}

ARG http_proxy=
ARG https_proxy=
ARG no_proxy=
ARG PYTHON_VERSION=3.12
ARG UV_VERSION=0.11.30

ENV DEBIAN_FRONTEND=noninteractive \
    MACA_DIRECT_DISPATCH=1 \
    FLAGTREE_BACKEND=metax \
    USE_FLAGTUNE_COST_MODEL=0 \
    UV_HTTP_TIMEOUT=600 \
    MACA_PATH=/opt/maca \
    PATH=/opt/maca/mxgpu_llvm/bin:/opt/maca/bin:${PATH} \
    LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/mxgpu_llvm/lib:/opt/maca/ompi/lib

ARG EXTRA_PYPI=https://mirrors.aliyun.com/pypi/simple
ARG APT_MIRROR=mirrors.tuna.tsinghua.edu.cn
ARG MACA_PYPI=https://repos.metax-tech.com/r/maca-pypi/simple
ARG FLAGOS_METAX_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-metax/simple
ARG FLAGOS_DAILY_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-daily/simple

# torchcodec loads the system FFmpeg shared libraries at import time.  The
# Python-free base carries the MACA SDK but not FFmpeg, so install its runtime
# libraries from the configured China apt mirror.
RUN set -eux; \
    for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do \
        [ -f "$f" ] || continue; \
        sed -i -E "s#(archive|security|ports)\\.ubuntu\\.com#${APT_MIRROR}#g" "$f" || true; \
    done; \
    apt-get update; \
    apt-get install -y --no-install-recommends ffmpeg; \
    rm -rf /var/lib/apt/lists/*

# The base image is intentionally Python-free.  Recreate the same relocatable
# /flagos Python layout used by build-infra runtime images.
RUN set -eux; \
    mkdir -p /opt/uv; \
    curl -fsSL "https://resource.flagos.net/repository/flagos-filestore/utils/uv-x86_64-${UV_VERSION}-linux-gnu.tar.gz" \
      | tar xz -C /opt/uv --strip-components=1; \
    install -m 0755 /opt/uv/uv /usr/local/bin/uv; \
    UV_PYTHON_INSTALL_MIRROR=https://resource.flagos.net/repository/flagos-filestore/uv-python \
      uv python install "${PYTHON_VERSION}" --python-preference only-managed -q; \
    uv venv /flagos --python "${PYTHON_VERSION}" --relocatable --seed

ENV VIRTUAL_ENV=/flagos \
    PATH=/flagos/bin:/usr/local/bin:/opt/maca/mxgpu_llvm/bin:/opt/maca/bin:${PATH}

# FlagTree supplies the MACA Triton implementation.  Stage and swap the tree
# atomically so a failed download never leaves a partial compiler directory.
ARG FLAGTREE_PIN=0.7.1.dev20261214
RUN set -eux; \
    rm -fr /opt/flagtree.new; \
    uv pip install --python /flagos/bin/python --no-cache --no-deps \
      --index-url "${FLAGOS_DAILY_INDEX_URL}" \
      --allow-insecure-host resource.flagos.net \
      --target /opt/flagtree.new "flagtree-metax==${FLAGTREE_PIN}"; \
    rm -fr /opt/flagtree; mv /opt/flagtree.new /opt/flagtree
ENV PYTHONPATH=/opt/flagtree:${PYTHONPATH}

# Keep the runtime's known compatible FlagGems release.  It is a pure Python
# overlay and must not resolve a different torch or Triton.
RUN uv pip install --python /flagos/bin/python --no-cache --no-deps \
      --index-url "${FLAGOS_METAX_INDEX_URL}" \
      --extra-index-url "${FLAGOS_DAILY_INDEX_URL}" \
      --extra-index-url "${EXTRA_PYPI}" \
      --index-strategy unsafe-best-match "flag-gems==5.4.0"

# The vllm-metax metadata names the vendor's 3.10.1.2 builds.  Those exact
# artifacts are not exposed by the current public simple index, so pin the
# published cp312 torch-2.10 equivalents explicitly.  Everything is --no-deps:
# the base SDK and this file own the ABI matrix.
RUN uv pip install --python /flagos/bin/python --no-cache --no-deps \
      --index-url "${MACA_PYPI}" \
      --index-strategy unsafe-best-match \
      "numpy==1.26.4" \
      "torch==2.10.0+metax3.10.3.3" \
      "torchvision==0.25.0+metax3.10.3.3torch2.10" \
      "torchaudio==2.4.1+metax3.10.3.3torch2.10" \
      "torchcodec==0.6.0+metax3.10.3.3torch2.10" \
      "apex==0.1+metax3.10.3.3torch2.10" \
      "flash-attn==2.6.3+metax3.10.3.3torch2.10" \
      "flash-attn-3==3.0.0+metax3.10.3.3torch2.10" \
      "flash-linear-attention==0.5.0+metax3.10.3.3torch2.10" \
      "flash-mla==1.0.1+metax3.10.3.3torch2.10" \
      "flashinfer==0.2.6+metax3.10.3.3torch2.10" \
      "block-sparse-attn==0.0.2+metax3.10.3.3torch2.10" \
      "causal-conv1d==1.5.4+metax3.10.3.3torch2.10" \
      "dropout-layer-norm==0.1+metax3.10.3.3torch2.10" \
      "fused-dense-lib==2.6.3+metax3.10.3.3torch2.10" \
      "mamba-ssm==2.2.4+metax3.10.3.3torch2.10" \
      "rotary-emb==0.1+metax3.10.3.3torch2.10" \
      "xentropy-cuda-lib==0.1+metax3.10.3.3torch2.10" \
      "mctlassex==0.1.1+metax3.9.1.1torch2.10" \
      "deep-ep==1.0.0+metax3.9.1.0torch2.10" \
      "deep-gemm==0.5.0+maca0.4.10.1028" \
      "mcoplib==0.4.15+g71cf364.maca3.9.0.31.torch2.10" \
      "apache-tvm-ffi==0.1.11+maca" \
      "tilelang==0.1.13+maca" \
      "lmcache==0.5.4+maca3.10.1.0" \
      "mixl==1.0.0+metax3.9.0.11" \
      "mooncake-transfer-engine==0.3.12+g8a49a3.d20261201.maca3.10.1.6" \
      "maca-python==0.0.1"

# The C550-labeled flagcx wheel is built against torch 2.13 and cannot load
# after the torch-2.10 transition.  This published 2.10 build is ABI-compatible
# with torch 2.10; its MACA sonames are supplied by the 3.10.1 SDK at runtime.
RUN uv pip install --python /flagos/bin/python --no-cache --no-deps \
      --index-url "${FLAGOS_METAX_INDEX_URL}" \
      --allow-insecure-host resource.flagos.net \
      "flagcx==0.14.1+maca3.8.1.3"

# Protect the ABI-owned packages while vLLM and the MetaX plugin resolve their
# pure-Python closures.  The plugin metadata requires exact 3.10.1.2 wheels;
# those artifacts are not present in the public index, so the published
# 3.10.3.3 torch-2.10 wheels above remain the source of truth for the compiled
# stack.  Excluding those names lets uv install the plugin's generic runtime
# dependencies (including numba and torch-c-dlpack-ext) without replacing the
# working ABI or the FlagOS xgrammar/compressed-tensors wheels installed by
# the empty vLLM step above.  torch-c-dlpack-ext is also excluded: its public
# 0.1.5 wheel contains torch 2.4-2.9 add-ons but no torch-2.10 binary, so the
# metadata requirement cannot be satisfied safely on this image.
ARG UV_EXCLUDE_PKGS="numpy torch torchvision torchaudio torchcodec triton flagtree flagtree-metax flagcx apex flash_attn flash_attn_3 flash_linear_attention flash_mla flashinfer block_sparse_attn causal_conv1d dropout_layer_norm fused_dense_lib mamba_ssm mctlassEx rotary_emb xentropy_cuda_lib deep_ep deep_gemm mcoplib apache-tvm-ffi tilelang lmcache mixl mooncake-transfer-engine maca-python torch-c-dlpack-ext"
RUN printf '%s\n' ${UV_EXCLUDE_PKGS} > /etc/flagos-uv-excludes.txt

ARG VLLM_VERSION=0.32.0+flagos
ARG VLLM_METAX_WHEEL=https://repos.metax-tech.com/r/maca-pypi/packages/vllm-metax/0.32.0+g97189b.d20261204.maca3.10.1.10.torch2.10.0/vllm_metax-0.32.0+g97189b.d20261204.maca3.10.1.10.torch2.10.0-cp312-cp312-linux_x86_64.whl#sha256=595380dd598d7c41895bcc052acd2d7622a4aa340005b2d9d00049e4295b81f0

RUN uv pip install --python /flagos/bin/python --no-cache \
      --index-url "${FLAGOS_METAX_INDEX_URL}" \
      --extra-index-url "${EXTRA_PYPI}" \
      --allow-insecure-host resource.flagos.net \
      --index-strategy unsafe-best-match \
      --excludes /etc/flagos-uv-excludes.txt "vllm==${VLLM_VERSION}"

RUN uv pip install --python /flagos/bin/python --no-cache \
      --index-url "${FLAGOS_METAX_INDEX_URL}" \
      --extra-index-url "${MACA_PYPI}" \
      --extra-index-url "${EXTRA_PYPI}" \
      --allow-insecure-host resource.flagos.net \
      --index-strategy unsafe-best-match \
      --excludes /etc/flagos-uv-excludes.txt \
      "${VLLM_METAX_WHEEL}"

# These packages are optest's metax-group test extras.  They are not part of
# either vLLM wheel's dependency closure, so deps-on vLLM cannot install them.
# Keep NumPy on the 1.x ABI required by the MetaX torch and compiled extensions.
# ml_dtypes 0.7+ is built against the NumPy 2 C API; flashinfer/tvm_ffi on this
# image still requires the NumPy 1.26 C API.
RUN uv pip install --python /flagos/bin/python --no-cache \
      --index-url "${EXTRA_PYPI}" \
      --index-strategy unsafe-best-match \
      "scikit-learn>=1.4,<2.0" \
      "xgboost==3.3.0" \
      "ml_dtypes<0.7" \
      "numpy<2"

# Keep the optest runtime tools available in the application image.
RUN uv pip install --python /flagos/bin/python --no-cache \
      --index-url "${EXTRA_PYPI}" --index-strategy unsafe-best-match \
      --excludes /etc/flagos-uv-excludes.txt \
      "pytest>=7.1.0" "distro>=1.9.0" "sympy>=1.13"

# Build-time import and ABI tripwire.  Device availability is checked only by
# the runner verify job because Docker builds do not receive /dev/mxcd.
RUN python - <<'PY'
import importlib.metadata as md
import torch

assert torch.__version__.startswith("2.10"), torch.__version__
for name in (
    "vllm",
    "vllm-metax",
    "flagtree-metax",
    "flag-gems",
    "torchvision",
    "torchaudio",
    "torchcodec",
    "flagcx",
    "scikit-learn",
    "xgboost",
    "ml_dtypes",
):
    print(name, md.version(name))
print("torch", torch.__version__)
PY

WORKDIR /workspace

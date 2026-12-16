# image-tag: vllm0.32.0-ascend-910b-cann9.2.1
# runner-backend: 910B
# SPDX-License-Identifier: Apache-2.0
#
# Standalone Huawei Ascend 910B vLLM image. CANN 9.2.1 comes from the FlagOS
# base image; this file owns a clean Python 3.12 environment and the complete
# Torch 2.10 dependency matrix required by vllm-ascend 0.32.0rc1.
#
# vllm==0.32.0+flagos is the FlagOS empty wheel. vllm and vllm-ascend are
# installed with dependency resolution enabled. Only Triton compiler packages
# are excluded because /opt/flagtree supplies their implementation. Torch,
# torch-npu, torchvision, torchaudio and NumPy remain resolver-owned.
#
# BLOCKER: flagcx==0.14.1+cann9.2.1 is a temporary wheel built against the
# Torch 2.13 runtime. Replace FLAGCX_PIN with a CANN 9.2.1 wheel built against
# Torch 2.10 before building, publishing or validating this image.

ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-base/flagos-base-ascend-cann9.2.1:2.3.0
FROM ${BASE_IMAGE}

# Build-time proxy values are relayed as name-only build args. ARG keeps
# credentials out of the image.
ARG http_proxy=
ARG https_proxy=
ARG no_proxy=

ARG PYTHON_VERSION=3.12
ARG UV_VERSION=0.11.30
ARG APT_MIRROR=mirrors.tuna.tsinghua.edu.cn
ARG EXTRA_PYPI=https://mirrors.aliyun.com/pypi/simple
ARG FLAGOS_FILESTORE=https://resource.flagos.net/repository/flagos-filestore
ARG FLAGOS_VENDOR_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-ascend/simple
ARG FLAGOS_DAILY_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-daily/simple
ARG FLAGOS_HOSTED_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-hosted/simple
ARG ASCEND_VARIANT_INDEX_URL=https://repo.huaweicloud.com/ascend/repos/pypi/variant

ENV DEBIAN_FRONTEND=noninteractive \
    UV_DEFAULT_INDEX=${EXTRA_PYPI} \
    UV_HTTP_TIMEOUT=600
SHELL ["/bin/bash", "-c"]

# The base image contains CANN but no FlagOS Python runtime. Recreate
# build-infra's relocatable /flagos layout with architecture-matched uv and
# managed CPython artifacts from the FlagOS filestore.
RUN set -eux; \
    for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do \
        [ -f "$f" ] || continue; \
        sed -i -E "s#(archive|security|ports)\.ubuntu\.com#${APT_MIRROR}#g" "$f" || true; \
    done; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        ca-certificates gcc g++ cmake ninja-build libnuma-dev git curl jq; \
    rm -rf /var/lib/apt/lists/*; \
    curl -LsSf --retry 3 \
        "${FLAGOS_FILESTORE}/utils/uv-$(uname -m)-${UV_VERSION}-linux-gnu.tar.gz" \
        | tar xz -C /usr/local/bin --strip-components=1; \
    UV_PYTHON_INSTALL_MIRROR="${FLAGOS_FILESTORE}/uv-python" \
        uv python install "${PYTHON_VERSION}" --python-preference only-managed -q; \
    uv venv /flagos --python "${PYTHON_VERSION}" --relocatable --seed

ENV VIRTUAL_ENV=/flagos \
    PATH="/flagos/bin:${PATH}"

# Source the SDK-specific CANN and NNAL paths at container start. Reassert
# /flagos/bin because the vendor scripts may replace PATH.
RUN set -eux; \
    mkdir -p /opt/flagos; \
    { \
      echo '# FlagOS Ascend runtime environment.'; \
      echo 'export ASCEND_WORK_PATH="${ASCEND_WORK_PATH:-/tmp/ascend_work}"'; \
      echo 'mkdir -p "$ASCEND_WORK_PATH" 2>/dev/null || true'; \
      echo 'if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then'; \
      echo '    . /usr/local/Ascend/ascend-toolkit/set_env.sh'; \
      echo 'fi'; \
      echo 'if [ -f /usr/local/Ascend/nnal/atb/set_env.sh ]; then'; \
      echo '    . /usr/local/Ascend/nnal/atb/set_env.sh'; \
      echo 'fi'; \
      echo 'export ASCEND_TOOLKIT_HOME="${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit/latest}"'; \
      echo 'export ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-$ASCEND_TOOLKIT_HOME}"'; \
      echo 'export PATH="/flagos/bin:$PATH"'; \
    } > /opt/flagos/ascend-env.sh; \
    { \
      echo '#!/usr/bin/env bash'; \
      echo 'set -e'; \
      echo '[ -f /opt/flagos/ascend-env.sh ] && . /opt/flagos/ascend-env.sh'; \
      echo 'exec "$@"'; \
    } > /opt/flagos/ascend-entrypoint.sh; \
    chmod +x /opt/flagos/ascend-entrypoint.sh; \
    printf '%s\n' '. /opt/flagos/ascend-env.sh' > /etc/profile.d/flagos-ascend.sh; \
    test -f /usr/local/Ascend/ascend-toolkit/set_env.sh

# FlagTree replaces Triton. This is an intentional --no-deps exception: the
# wheel is staged outside site-packages and atomically swapped into
# /opt/flagtree. The resolved environment below owns its runtime dependencies.
ARG FLAGTREE_PIN=0.7.2+ascend3.5
RUN set -eux; \
    rm -fr /opt/flagtree.new; \
    uv pip install --python /flagos/bin/python \
        --no-cache --no-deps \
        --index-url "${FLAGOS_HOSTED_INDEX_URL}" \
        --allow-insecure-host resource.flagos.net \
        --target /opt/flagtree.new \
        "flagtree==${FLAGTREE_PIN}"; \
    rm -fr /opt/flagtree; \
    mv /opt/flagtree.new /opt/flagtree

ENV PYTHONPATH="/opt/flagtree:${PYTHONPATH}" \
    FLAGGEMS_ASCEND_TENSORVIEW=0

# Exclude only compiler distributions replaced by /opt/flagtree.
ARG UV_EXCLUDE_PKGS="triton triton-ascend flagtree"
RUN printf '%s\n' ${UV_EXCLUDE_PKGS} > /etc/flagos-uv-excludes.txt \
    && cat /etc/flagos-uv-excludes.txt

ARG VLLM_VERSION=0.32.0+flagos
ARG VLLM_ASCEND_VERSION=0.32.0rc1
ARG TORCH_VERSION=2.10.0
ARG TORCH_NPU_VERSION=2.10.0.post7
ARG TORCHVISION_VERSION=0.25.0
ARG TORCHAUDIO_VERSION=2.10.0

# Resolve the native ABI family and both vLLM distributions together. The
# explicit Torch pins match vllm-ascend 0.32.0rc1; all remaining dependencies
# stay resolver-owned. unsafe-best-match lets the FlagOS empty vLLM wheel and
# Huawei variant wheels resolve from their respective indexes.
RUN uv pip install --python /flagos/bin/python \
        --no-cache \
        --index-strategy unsafe-best-match \
        --prerelease allow \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${FLAGOS_VENDOR_INDEX_URL}" \
        --extra-index-url "${ASCEND_VARIANT_INDEX_URL}" \
        --extra-index-url "${EXTRA_PYPI}" \
        --allow-insecure-host resource.flagos.net \
        "torch==${TORCH_VERSION}" \
        "torch-npu==${TORCH_NPU_VERSION}" \
        "torchvision==${TORCHVISION_VERSION}" \
        "torchaudio==${TORCHAUDIO_VERSION}" \
        "numpy==1.26.4" \
        "pandas==2.3.2" \
        "pandas-stubs==3.1.0.261029" \
        "decorator==5.3.1" \
        "ml-dtypes==0.4.1" \
        "scipy==1.17.1" \
        "attrs==24.2.0" \
        "psutil==6.0.0" \
        "opentelemetry-exporter-otlp-proto-grpc==1.45.2" \
        "opentelemetry-exporter-otlp-proto-http==1.45.2" \
        "cann-shmem==1.6.0" \
        "vllm==${VLLM_VERSION}" \
        "vllm-ascend==${VLLM_ASCEND_VERSION}"

# This FlagGems build honors FLAGGEMS_ASCEND_TENSORVIEW=0. Install with deps
# enabled so non-compiler requirements are checked against Torch 2.10.
ARG FLAGGEMS_PIN=5.6.0.dev20261216
RUN uv pip install --python /flagos/bin/python \
        --no-cache \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${FLAGOS_DAILY_INDEX_URL}" \
        --extra-index-url "${EXTRA_PYPI}" \
        --allow-insecure-host resource.flagos.net \
        "flag-gems==${FLAGGEMS_PIN}"

# Temporary compatibility placeholder. --no-deps keeps this known
# Torch-2.13-built wheel from re-resolving the Torch-2.10 matrix. Replace this
# pin with the forthcoming Torch 2.10 build before any image build.
ARG FLAGCX_PIN=0.14.1+cann9.2.1
RUN uv pip install --python /flagos/bin/python \
        --no-cache --no-deps \
        --index-url "${FLAGOS_VENDOR_INDEX_URL}" \
        --allow-insecure-host resource.flagos.net \
        "flagcx==${FLAGCX_PIN}"

# Operator-test harness requirements keep dependency resolution enabled.
RUN uv pip install --python /flagos/bin/python \
        --no-cache \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${EXTRA_PYPI}" \
        "pytest>=7.1.0" \
        "distro>=1.9.0"

# Version and import tripwire. This remains intentionally unvalidated while
# FLAGCX_PIN is the Torch 2.13 placeholder. After replacement, this probe must
# pass before publication. vllm-ascend custom-op loading and FlagTree kernels
# remain NPU-runner checks because Docker build has no driver or devices.
RUN set -eux; \
    set +u; . /opt/flagos/ascend-env.sh; set -u; \
    /flagos/bin/python - <<'PY'
import importlib.metadata as md
import os

expected = {
    "torch-npu": "2.10.0.post7",
    "numpy": "1.26.4",
    "pandas": "2.3.2",
    "pandas-stubs": "3.1.0.261029",
    "vllm": os.environ["VLLM_VERSION"],
    "vllm-ascend": os.environ["VLLM_ASCEND_VERSION"],
    "flagtree": os.environ["FLAGTREE_PIN"],
    "flag-gems": os.environ["FLAGGEMS_PIN"],
    "flagcx": os.environ["FLAGCX_PIN"],
}
for name, version in expected.items():
    actual = md.version(name)
    assert actual == version, f"{name}: expected {version}, found {actual}"
    print(name, actual)

for name, version_prefix in {
    "torch": os.environ["TORCH_VERSION"],
    "torchvision": os.environ["TORCHVISION_VERSION"],
    "torchaudio": os.environ["TORCHAUDIO_VERSION"],
}.items():
    actual = md.version(name)
    assert actual.startswith(version_prefix), (
        f"{name}: expected {version_prefix} ABI family, found {actual}"
    )
    print(name, actual)

import torch
import torch_npu
import torchvision
import torchaudio
import triton
import flagcx
import flag_gems
import vllm

assert torch.__version__.startswith("2.10.0"), torch.__version__
assert triton.__file__.startswith("/opt/flagtree/"), triton.__file__
print("torch", torch.__version__)
print("triton", triton.__file__)
PY

ENV ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest \
    ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest \
    ASCEND_WORK_PATH=/tmp/ascend_work

WORKDIR /workspace
ENTRYPOINT ["/opt/flagos/ascend-entrypoint.sh"]
CMD ["/bin/bash"]

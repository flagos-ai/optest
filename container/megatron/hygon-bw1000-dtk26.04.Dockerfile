# image-tag: megatron_rl0.18.2-hygon-bw1000-dtk26.04
# runner-backend: BW1000
# SPDX-License-Identifier: Apache-2.0
#
# Standalone Hygon BW1000 Megatron-RL image (FlagOS megatron-core wheel).
#
# Mirrors build-infra app/megatron/Containerfile.rl for hygon: install the
# FlagOS `megatron-core[rl]` wheel from flagos-pypi-hygon. The [rl] extra pulls
# the full public RL group (pydantic / tensorboard / wandb / fastapi / uvicorn /
# openai / datasets(+pyarrow) / ...) from the public fallback. The wheel keeps
# torch>=2.6 as a Requires-Dist, satisfied by the runtime's vendor torch, so the
# install (no --no-deps) does not touch the baked torch / triton / flag_gems
# matrix. transformer_engine is the one vendor-conditional dep (build-infra
# deps_app.megatron_rl for hygon), installed first from the vendor index. The
# validated wheel is currently PRUNED from the index, so this build is blocked on
# a flagos-pypi-hygon regression; see the TE install block below for the full
# diagnosis and the ruled-out substitutes.
# torch/triton/flash_attn/flagcx come from the dtk26.04 runtime base and are NOT
# reinstalled. PYTHONPATH=/opt/triton keeps the side-dir vendor triton dist-info
# visible so pip does not install a fresh generic triton.
#
# Runtime base: flagos-runtime-hygon-dtk26.04 (Python 3.10). megatron-core is
# published cp310 only (megatron_core-0.18.2+0.3.0-cp310); the dtk26.10 runtime is
# Python 3.12 and carries no megatron-core wheel, so this image MUST build on
# dtk26.04. build-infra ships hygon megatron (rl and training) on dtk26.04 only.
#
# Verify goal: `import torch` and `import megatron.core` with no error.
#
# See container/README.md "Standalone per-vendor Dockerfiles".

ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-hygon-dtk26.04:2.3.0
FROM ${BASE_IMAGE}

# Proxy relayed from CI as --build-arg. ARG (not ENV) keeps it out of the image.
ARG http_proxy=
ARG https_proxy=
ARG no_proxy=

SHELL ["/bin/bash", "-c"]

# DTK environment. ROCM_PATH/HIP_PATH/PATH are baked as ENV so a non-login
# `docker run ... python3` (the import-only verify) sees them without a login
# shell. LD_LIBRARY_PATH is NOT baked here: the base image sets it only for login
# shells, so instead we register the DTK runtime libraries with ldconfig below,
# which puts them on the loader path for every process.
ENV ROCM_PATH=/opt/dtk \
    DTKROOT=/opt/dtk \
    HIP_PATH=/opt/dtk/hip \
    HYHAL_PATH=/opt/hyhal
ENV PATH=/opt/dtk/bin:/opt/dtk/hip/bin:/opt/dtk/llvm/bin:/opt/hyhal/bin:${PATH}

# Put the DTK runtime SMI libraries on the loader path for the non-login
# import-only verify. torch's ROCm build dlopens librocm_smi64.so.2 at
# `import torch`, and on the HIP path torch also imports the amdsmi Python
# package, whose C extension dlopens libamd_smi.so; neither is on the default
# loader path in a non-login `docker run`. Register the directories of both
# (from the base image's own login-shell LD_LIBRARY_PATH plus a direct lookup),
# and, if libamd_smi.so lives outside /opt/dtk/lib (amdsmi's absolute fallback),
# symlink it there too. Diagnostics are printed to the build log. The build
# still fails loudly if librocm_smi64.so.2 stays unresolved. Re-check after a
# DTK package bump.
RUN set -eux; \
    { bash -lc 'printf "%s\n" "${LD_LIBRARY_PATH:-}"' | tr ':' '\n'; \
      find / -xdev \( -name 'librocm_smi64.so*' -o -name 'libamd_smi.so*' \) \
        -printf '%h\n' 2>/dev/null; } \
      | grep -vE '^[[:space:]]*$' | sort -u > /etc/ld.so.conf.d/zz-dtk-runtime.conf; \
    cat /etc/ld.so.conf.d/zz-dtk-runtime.conf; \
    ldconfig; \
    real_amd="$(find / -xdev -name 'libamd_smi.so' 2>/dev/null | head -n1 || true)"; \
    if [ -n "${real_amd}" ] && [ ! -e /opt/dtk/lib/libamd_smi.so ]; then \
      mkdir -p /opt/dtk/lib; ln -s "${real_amd}" /opt/dtk/lib/libamd_smi.so; ldconfig; fi; \
    echo "=== diag libamd_smi.so ==="; find / -xdev -name 'libamd_smi.so*' 2>/dev/null || true; \
    echo "=== diag ldconfig smi ==="; ldconfig -p | grep -iE 'amd_smi|rocm_smi' || true; \
    echo "=== diag torch amdsmi import ==="; grep -rn 'import amdsmi' /flagos/lib/python3.*/site-packages/torch/ 2>/dev/null | head || true; \
    ldconfig -p | grep -q 'librocm_smi64\.so\.2'

ARG MEGATRON_VERSION=0.18.2+0.3.0
ARG FLAGOS_PYPI=https://resource.flagos.net/repository/flagos-pypi-hygon/simple
ARG EXTRA_PYPI=https://mirrors.cloud.tencent.com/pypi/simple

# transformer_engine (build-infra deps_app.megatron_rl for hygon), installed
# first from the vendor index.
#
# BLOCKED -- flagos-pypi-hygon TE index regression (diagnosed 2026-12-03, not a
# Dockerfile defect). megatron-core 0.18.2+0.3.0 hard-imports the TE extension via
# megatron.core.tensor_parallel.inference_layers, and that extension subclasses
# te.pytorch.distributed.CudaRNGStatesTracker at import time
# (extensions/transformer_engine.py:3056). So `import megatron.core` REQUIRES a
# transformer_engine whose pytorch.distributed loads on this runtime. build-infra's
# validated pin -- 2.14.1+dtk2604.torch2100.2610161042.g4b8b86 (configs.yaml,
# "re-verified for 0.18.2 ... MLF #189 caveat") -- provides it, but that exact
# wheel has been PRUNED from the index. Until it (or a newer torch2100 2.14.x cp310
# build that keeps a working pytorch/distributed) is restored, this step fails
# with "No matching distribution" and the image cannot be built. It builds,
# verifies, and can be pushed with no further edit once the wheel is back.
#
# The three wheels currently on the index are all ruled out; do NOT substitute:
#   - 2.14.1+...g5d6bbd (torch2100 cp310): dropped transformer_engine.pytorch
#     .distributed -> AttributeError at `import megatron.core`.
#   - 2.17.0+fl.0.3.0 (TE-FL, py3-none-any): ships pytorch/distributed.py, but it
#     imports the C-ext `transformer_engine_torch` that the pure-Python
#     TE_FL_SKIP_CUDA wheel omits, so te.pytorch.distributed never binds -> same
#     AttributeError. (Verified by cracking the wheel open.)
#   - 2.10.0+das...torch290 (cp310): C-ext built for torch 2.9.0, ABI-mismatched
#     with the runtime's torch 2.10.0, so its extension will not load.
# dtk26.10 is not an alternative either: it is cp312, and the index carries no
# cp312 megatron-core and no dtk2610 transformer_engine.
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir \
        --index-url "${FLAGOS_PYPI}" --extra-index-url "${EXTRA_PYPI}" \
        "transformer_engine==2.14.1+dtk2604.torch2100.2610161042.g4b8b86"

# megatron-core with the [rl] extra. No --no-deps: the extra must pull its public
# deps, while the runtime vendor torch satisfies the wheel's torch>=2.6 so the
# baked matrix is left intact.
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir \
        --index-url "${FLAGOS_PYPI}" --extra-index-url "${EXTRA_PYPI}" \
        "megatron-core[rl]==${MEGATRON_VERSION}"

WORKDIR /workspace

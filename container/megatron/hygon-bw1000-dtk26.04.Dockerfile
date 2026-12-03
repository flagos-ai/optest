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
# matrix. transformer_engine is installed first as FlagOS TE-FL
# (2.17.0+fl.0.3.0, pure-Python py3-none-any) rather than the vendor HIP wheel;
# see the TE install block below for the rationale and its kernel caveat.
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

# transformer_engine: FlagOS TE-FL (pure-Python), same 0.3.0 release line as the
# megatron-core wheel below. Installed first from the vendor index.
#
# Why TE-FL and not the vendor HIP wheel: build-infra's validated hygon pin for
# megatron_rl 0.18.2 is 2.14.1+dtk2604.torch2100.2610161042.g4b8b86 (configs.yaml,
# "re-verified for 0.18.2 ... MLF #189 caveat"), but that wheel has been PRUNED
# from flagos-pypi-hygon. The only cp310 2.14.1 build left (...g5d6bbd) dropped
# transformer_engine.pytorch.distributed, which megatron-core 0.18.2 needs, so it
# raised `AttributeError: module 'transformer_engine.pytorch' has no attribute
# 'distributed'` at `import megatron.core`. TE-FL 2.17.0+fl.0.3.0 is FlagOS's
# pure-Python TE (TE_FL_SKIP_CUDA -> ext_modules=[] -> py3-none-any, one wheel for
# all backends); it carries the full TE 2.17.0 Python API including
# pytorch.distributed, so `import megatron.core` succeeds and megatron's
# transformer_engine.__version__ feature gates read 2.17.0.
#
# Caveat: being pure-Python, TE-FL ships NO hygon HIP-accelerated TE kernels -- it
# is the optimization-layer API only, so megatron computes via
# `--transformer-impl local` (TE is a lazy try/except import in MLF, not a hard
# requirement). To restore vendor HIP kernels, re-pin to a compatible cp310
# 2.14.1+dtk2604.torch2100...g4b8b86 (or newer) wheel once it is back on the
# index. dtk26.10 is not an alternative: it is cp312, and the index has no cp312
# megatron-core and no dtk2610 transformer_engine.
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir \
        --index-url "${FLAGOS_PYPI}" --extra-index-url "${EXTRA_PYPI}" \
        "transformer_engine==2.17.0+fl.0.3.0"

# megatron-core with the [rl] extra. No --no-deps: the extra must pull its public
# deps, while the runtime vendor torch satisfies the wheel's torch>=2.6 so the
# baked matrix is left intact.
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir \
        --index-url "${FLAGOS_PYPI}" --extra-index-url "${EXTRA_PYPI}" \
        "megatron-core[rl]==${MEGATRON_VERSION}"

WORKDIR /workspace

# image-tag: vllm0.32.0-ascend-910b-cann9.2.1
# runner-backend: 910B
# SPDX-License-Identifier: Apache-2.0
#
# Standalone Huawei Ascend 910B vLLM image (empty FlagOS vLLM + vllm-ascend).
#
# Built FROM the FlagOS Ascend cann9.2.1 runtime, which already provides the CANN
# 9.2.1 toolkit + NNAL, the matched torch / torch_npu stack, FlagTree and
# flag_gems. vLLM itself is the device-agnostic empty FlagOS build
# (vllm==0.32.0+flagos, the same wheel the Enflame image uses) installed from the
# FlagOS vendor index; the Ascend platform comes from vllm-ascend==0.32.0rc1, which
# is the ONLY package pulled from a public (Huawei Ascend) mirror. vllm-ascend
# auto-registers as the platform plugin, so VLLM_PLUGINS is left unset.
#
# Every deps-on install uses `uv pip install --excludes` to drop
# numpy/torch/triton/triton-ascend/torch-npu/torchvision/torchaudio from resolution,
# so the base CANN torch/torch_npu (matched to CANN 9.2.1) and the pinned
# /opt/flagtree FlagTree are kept rather than pulled or clobbered. torch-npu,
# triton-ascend, torchvision and torchaudio are added to the base numpy/torch/triton
# exclude set specifically to protect the CANN-matched vendor stack; drop them from
# UV_EXCLUDE_PKGS if a fresh vllm-ascend requirement must win instead.
#
# FlagTree (the triton fork) is pinned on top of the base to the CANN-9.2.1-matched
# daily build flagtree-ascend-cann9-2-1==0.7.0.dev20261207, REPLACING the base's
# /opt/flagtree tree via the repo-wide staging-and-swap convention (see AGENTS.md
# "FlagTree Install Convention").
# FlagGems is pinned to the FlagOS daily build on top (see AGENTS.md "FlagGems
# overlay").
#
# CANN + NNAL set_env.sh are sourced at container start (an entrypoint for a plain
# `docker run ... python3`, and /etc/profile.d for a `bash -lc` login shell) rather
# than frozen as static ENV: the CANN env is too path/version-dependent to bake.
# ops-test supplies the same env through .github/scripts/install/ascend.sh.
#
# Verify goal (on a 910B runner, NPU driver mounted): `import torch`,
# `import torch_npu`, `import vllm`, `import vllm_ascend`, `import flag_gems`, and
# `from vllm_ascend._build_info import __device_type__` with no error; `npu-smi
# info` lists the devices.
#
# See container/README.md "Standalone per-vendor Dockerfiles".

ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-ascend-cann9.2.1:2.3.0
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

# System build deps for vllm-ascend (and native extensions). Point apt at a China
# mirror first for fast, reliable fetches (APT_MIRROR, the shared apt-mirror
# convention in AGENTS.md "Mirror conventions"); the rewrite is best-effort and
# non-fatal, so an unexpected sources layout just falls back to the image's own apt
# sources. Swapping only the Ubuntu host keeps the /ubuntu and /ubuntu-ports paths,
# so this works on both x86 and aarch64 CANN bases.
ARG APT_MIRROR=mirrors.tuna.tsinghua.edu.cn
RUN set -eux; \
    for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do \
        [ -f "$f" ] || continue; \
        sed -i -E "s#(archive|security|ports)\.ubuntu\.com#${APT_MIRROR}#g" "$f" || true; \
    done; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        gcc g++ cmake ninja-build libnuma-dev wget git curl jq; \
    rm -rf /var/lib/apt/lists/*

# CANN + NNAL runtime environment. torch_npu / libatb need the toolkit and NNAL
# set_env.sh sourced; those scripts are too path/version-dependent to freeze as
# static ENV, so source them at container start instead: an entrypoint covers a
# plain `docker run ... python3 -c`, and /etc/profile.d covers a `bash -lc` login
# shell. The $VARS below are written literally (single-quoted echo) so they expand
# at run time, not build time. (ops-test gets the same env from
# .github/scripts/install/ascend.sh, which also pins ASCEND_WORK_PATH off
# HOME=/github/home.)
RUN set -eux; \
    mkdir -p /opt/flagos; \
    { \
      echo '# FlagOS Ascend runtime env; sourced by the entrypoint and /etc/profile.d.'; \
      echo 'if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then'; \
      echo '    . /usr/local/Ascend/ascend-toolkit/set_env.sh'; \
      echo 'fi'; \
      echo 'if [ -f /usr/local/Ascend/nnal/atb/set_env.sh ]; then'; \
      echo '    . /usr/local/Ascend/nnal/atb/set_env.sh'; \
      echo 'fi'; \
      echo 'export ASCEND_TOOLKIT_HOME="${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit/latest}"'; \
      echo 'export ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-$ASCEND_TOOLKIT_HOME}"'; \
      echo 'export ASCEND_WORK_PATH="${ASCEND_WORK_PATH:-/tmp/ascend_work}"'; \
      echo 'mkdir -p "$ASCEND_WORK_PATH" 2>/dev/null || true'; \
    } > /opt/flagos/ascend-env.sh; \
    { \
      echo '#!/usr/bin/env bash'; \
      echo 'set -e'; \
      echo '[ -f /opt/flagos/ascend-env.sh ] && . /opt/flagos/ascend-env.sh'; \
      echo 'exec "$@"'; \
    } > /opt/flagos/ascend-entrypoint.sh; \
    chmod +x /opt/flagos/ascend-entrypoint.sh; \
    printf '%s\n' '. /opt/flagos/ascend-env.sh' > /etc/profile.d/flagos-ascend.sh; \
    cat /opt/flagos/ascend-env.sh

# NNAL / CANN sanity check: the toolkit set_env.sh is required (fatal if absent);
# NNAL ATB and libatb.so are reported but non-fatal (NNAL may be an add-on layer).
# npu-smi needs the NPU driver, which is mounted at run time on the 910B runner, so
# it is a runtime check, not a build-time one.
#
# Source the vendor env with nounset OFF (set +u around it, restored after): the
# CANN/NNAL set_env.sh scripts are not `set -u` clean -- NNAL atb set_env.sh
# dereferences $ZSH_VERSION unguarded, which aborts this `set -eux` step. The runtime
# entrypoint sources the same file under `set -e` only, so it is unaffected.
RUN set -eux; \
    set +u; . /opt/flagos/ascend-env.sh; set -u; \
    echo "[ascend] ASCEND_TOOLKIT_HOME=${ASCEND_TOOLKIT_HOME:-<unset>}"; \
    if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then \
        echo "[ascend] CANN toolkit set_env.sh present"; \
    else \
        echo "[ascend] FATAL: CANN toolkit set_env.sh missing from base image"; exit 1; \
    fi; \
    if [ -f /usr/local/Ascend/nnal/atb/set_env.sh ]; then \
        echo "[ascend] NNAL ATB set_env.sh present"; \
    else \
        echo "[ascend] WARNING: NNAL ATB set_env.sh not found; NNAL ops may be unavailable"; \
    fi; \
    libatb="$(find /usr/local/Ascend/nnal -name 'libatb.so*' 2>/dev/null | head -n1 || true)"; \
    if [ -n "$libatb" ]; then echo "[ascend] found $libatb"; \
    else echo "[ascend] WARNING: libatb.so not found under /usr/local/Ascend/nnal"; fi

ARG VLLM_VERSION=0.32.0+flagos
ARG VLLM_ASCEND_VERSION=0.32.0rc1
# FlagOS vendor index for the +flagos vLLM wheel. flagos-pypi-ascend on
# resource.flagos.net is a PROXYING index (like flagos-pypi-hygon): --index-url here
# + EXTRA_PYPI as --extra-index-url, so vllm==0.32.0+flagos resolves from the vendor
# repo by name while generic deps resolve from either index.
ARG FLAGOS_VENDOR_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-ascend/simple
# Public Huawei Ascend "variant" index that hosts vllm-ascend. A China host
# (huaweicloud.com), reached directly.
ARG ASCEND_VARIANT_INDEX_URL=https://repo.huaweicloud.com/ascend/repos/pypi/variant
ARG EXTRA_PYPI=https://mirrors.aliyun.com/pypi/simple

# FlagTree (triton fork) for cann9.2.1, pinned to the CANN-9.2.1-matched daily build.
# The daily wheel is published as flagtree-ascend-cann9-2-1 on flagos-pypi-daily,
# never as bare flagtree. The pin ARG is deliberately NOT named FLAGTREE_VERSION (the
# base pip hook fires on that env var); FLAGTREE_PIN keeps the hook dormant so this
# staging-swap is the only FlagTree override.
ARG FLAGOS_DAILY_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-daily/simple
ARG FLAGTREE_PIN=0.7.0.dev20261207

# Packages the runtime base already provides and that must never be reinstalled or
# clobbered: base numpy/torch, the CANN-matched torch_npu, the vendor triton-ascend,
# the base torchvision/torchaudio, and the FlagTree triton in /opt/flagtree. Written
# one-per-line and passed to every `uv pip install --excludes`, which drops them from
# resolution with no error even when a wheel requires them, so the base versions stay.
# torchvision/torchaudio must be excluded because vllm-ascend==0.32.0rc1 otherwise
# pins them down to the torch-2.10 family (torchvision 0.25.0 / torchaudio 2.10.0)
# over the base torch-2.13-ABI build (0.28.0+cpu / 2.11.0+cpu); after that downgrade
# `import torchvision` fails with `operator torchvision::nms does not exist` and
# `from vllm import LLM` aborts.
ARG UV_EXCLUDE_PKGS="numpy torch triton triton-ascend torch-npu torchvision torchaudio"

# Bootstrap a uv new enough for --excludes and write the exclude list.
RUN pip install --no-cache-dir -U --index-url "${EXTRA_PYPI}" uv \
    && printf '%s\n' ${UV_EXCLUDE_PKGS} > /etc/flagos-uv-excludes.txt \
    && cat /etc/flagos-uv-excludes.txt

# FlagTree (triton) for cann9.2.1: REPLACE the base's /opt/flagtree tree with the
# pinned daily build, via the repo-wide staging-and-swap convention (AGENTS.md
# "FlagTree Install Convention"). Install --no-deps into /opt/flagtree.new from the
# FlagOS daily index, then swap it over /opt/flagtree only after success so a
# failure leaves the old tree intact. --no-deps resolves nothing, so no --excludes /
# --index-strategy is needed here.
RUN set -eux; \
    rm -fr /opt/flagtree.new; \
    uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --no-deps \
        --index-url "${FLAGOS_DAILY_INDEX_URL}" \
        --allow-insecure-host resource.flagos.net \
        --target /opt/flagtree.new \
        "flagtree-ascend-cann9-2-1==${FLAGTREE_PIN}"; \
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
# resolve from the China mirror; --excludes keeps the base CANN torch/torch_npu,
# numpy and the /opt/flagtree FlagTree out of resolution. The +flagos wheel itself
# comes from the FlagOS vendor index.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${FLAGOS_VENDOR_INDEX_URL}" \
        --extra-index-url "${EXTRA_PYPI}" \
        --allow-insecure-host resource.flagos.net \
        "vllm==${VLLM_VERSION}"

# Ascend platform plugin, the only package from a public mirror (Huawei Ascend
# variant index). Deps-on with --excludes so the base torch_npu / triton-ascend are
# kept; --prerelease allow admits the rc pin.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --prerelease allow \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${EXTRA_PYPI}" \
        --extra-index-url "${ASCEND_VARIANT_INDEX_URL}" \
        "vllm-ascend==${VLLM_ASCEND_VERSION}"

# Guard the UV_EXCLUDE_PKGS fix (FATAL): assert vllm-ascend did NOT ABI-downgrade the
# base torchvision/torchaudio off the torch-2.13 stack. These imports are
# NPU-independent, so a regression -- torchvision 0.25.0 / torchaudio 2.10.0 pinned
# over torch 2.13, which makes `import torchvision` raise `operator torchvision::nms
# does not exist` and then `from vllm import LLM` abort -- fails the build here,
# before the image is ever pushed, instead of only at run time on the NPU.
RUN set -eux; \
    python3 -c "import torch, torchvision, torchaudio; print('[ascend] torch', torch.__version__, 'torchvision', torchvision.__version__, 'torchaudio', torchaudio.__version__)"

# Build-type / import probe. `import vllm` should work without the NPU; the full
# vllm_ascend import + device-type probe may need the NPU driver (mounted at run
# time), so a build-time failure is a NOTE, not a hard error. Source the vendor env
# with nounset OFF (set +u/-u), same reason as the sanity-check step above.
RUN set -eux; \
    set +u; . /opt/flagos/ascend-env.sh; set -u; \
    python3 -c "import vllm; print('[ascend] vllm', getattr(vllm, '__version__', '?'))" \
        || echo "[ascend] WARNING: import vllm failed at build time"; \
    python3 -c "from vllm_ascend._build_info import __device_type__; print('[ascend] vllm-ascend device type:', __device_type__)" \
        || echo "[ascend] NOTE: vllm_ascend device-type probe deferred to runtime (needs NPU driver)"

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

# Static CANN defaults for contexts that skip the entrypoint (e.g. a GitHub Actions
# container: job, where ops-test's ascend.sh supplies the full env). The entrypoint
# re-sources set_env.sh for the complete LD_LIBRARY_PATH / PATH.
ENV ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest \
    ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest \
    ASCEND_WORK_PATH=/tmp/ascend_work

WORKDIR /workspace
ENTRYPOINT ["/opt/flagos/ascend-entrypoint.sh"]
CMD ["/bin/bash"]

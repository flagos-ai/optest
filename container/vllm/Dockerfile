# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# ============================================================
# FlagOS vLLM app image (optest-managed)
#
# Build args drive all per-vendor configuration; this single
# Dockerfile builds every vllm stack listed in configs.yaml.
#
# Two-layer model:
#   baked:    FlagTree / FlagGems / plugin-fl baked here.
#   hot-patch: ops-test.yaml upgrade step reinstalls a newer
#              daily at test time without a full image rebuild.
#
# Torch / runtime protection:
#   /etc/flagos/flaggems-constraints.txt written by the runtime
#   base pins torch, triton, and numpy. We generate
#   /tmp/protect.txt (constraints + live freeze) and pass
#   -c /tmp/protect.txt to every uv pip install so those
#   packages are never replaced.
#
# Proxy:
#   http_proxy / https_proxy / no_proxy are ARG (not ENV) so
#   they drive network access during build but are never baked
#   into the pushed image layer.
# ============================================================

ARG BASE_IMAGE
FROM ${BASE_IMAGE}

# --- Build arguments ------------------------------------------

ARG VLLM_VERSION=0.32.0

# Vendor PyPI: vllm, plugin-fl, flagcx, flagtree, flaggems land here.
# Pattern: https://resource.flagos.net/repository/flagos-pypi-<vendor>/simple
ARG FLAGOS_PYPI=""

# Daily wheel index (flagtree daily builds).
ARG FLAGOS_PYPI_DAILY="https://resource.flagos.net/repository/flagos-pypi-daily/simple"

# Fallback index for packages not on the vendor index.
ARG EXTRA_PYPI="https://mirrors.cloud.tencent.com/pypi/simple"

# vllm-plugin-fl wheel version. Empty = skip.
ARG PLUGIN_FL_VERSION=""

# flagcx wheel version (full PEP 440 including local segment). Empty = skip.
ARG FLAGCX_VERSION=""

# --- vLLM vendor-platform controls ----------------------------
# Defaults reproduce the FlagOS +flagos path. A vendor whose own vLLM platform
# wheel replaces +flagos (e.g. metax -> vllm-metax, installed via the uv escape
# hatch) gets these from gen_matrix/configs.yaml:
#   VLLM_FLAGOS_WHEEL=0         skip the vllm=={version}+flagos install.
#   VLLM_NODEPS_PACKAGES=...    space-separated specs/URLs installed --no-deps
#                               (upstream vLLM base wheel, xgrammar) so the
#                               pinned torch/triton/numpy matrix is untouched.
#   VLLM_UNINSTALL_PACKAGES=... space-separated packages removed after installs.
#   VLLM_PLUGINS=fl             baked to /etc/profile.d; "" leaves it unset so a
#                               vendor platform's own plugins auto-load.
ARG VLLM_FLAGOS_WHEEL="1"
ARG VLLM_NODEPS_PACKAGES=""
ARG VLLM_UNINSTALL_PACKAGES=""
ARG VLLM_PLUGINS="fl"

# FlagTree wheel version and package name (e.g. flagtree-nvidia).
ARG FLAGTREE_VERSION=""
ARG FLAGTREE_PACKAGE="flagtree"

# FlagGems wheel version.
ARG FLAGGEMS_VERSION=""

# Per-backend env vars written to /etc/profile.d/app_env.sh.
# Newline-separated KEY=VALUE pairs. Empty = skip.
ARG APP_ENV=""

# Space-separated list of apt packages to install before uv pip installs.
# Chinese mirrors tried in order; falls back to image default sources.
# Empty = skip apt install entirely.
ARG APT_PACKAGES=""

# Additive uv escape hatch: extra packages installed on top of every
# specialized step below, pinned by -c /tmp/protect.txt. Empty = skip.
#   UV_PACKAGES:         space-separated 'name' / 'name==version' with no
#                        configured index; installed from the public pip
#                        mirrors (tsinghua -> aliyun -> tencent -> 163).
#   UV_INDEXED_PACKAGES: space-separated 'spec|index_url' tokens; each spec is
#                        installed directly from its own index (for wheels not
#                        on the public mirrors, e.g. a vendor or daily index).
ARG UV_PACKAGES=""
ARG UV_INDEXED_PACKAGES=""

# Proxy relayed as --build-arg from the workflow. ARG not ENV keeps
# the value out of pushed image metadata.
ARG http_proxy=
ARG https_proxy=
ARG no_proxy=

# --- Constraint file (torch / runtime protection) -------------

# Generate /tmp/protect.txt: constraints from the runtime base image
# (torch, triton, numpy) plus a live freeze snapshot of everything
# already installed. Every subsequent uv pip install passes
# -c /tmp/protect.txt so the runtime matrix is never disturbed. flag-gems,
# setuptools, and transformers are dropped from the file. flag-gems is
# deliberately (re)installed from the configured version below, so the base
# image's older flag-gems (captured by the freeze) must not pin it. setuptools is
# dropped because the repacked app wheel can require setuptools<81 while the base
# freeze captures a newer one (e.g. 84.x); keeping that pin would make the app
# install unsatisfiable. transformers is dropped for the same reason: the vllm
# <version>+flagos wheel requires transformers>=5.16.1,<5.20.0 while the base
# freeze can capture a newer one (e.g. 5.24.0); transformers is not part of the
# protected torch/triton/numpy set, so vllm owns its compatible range.
# torch/triton/numpy stay pinned and are never dropped. The final line records
# the base image's triton version for the triton-provenance guard.
RUN set -e; \
    protect=/tmp/protect.txt; \
    # Seed from the runtime base constraint file when present.
    if [ -f /etc/flagos/flaggems-constraints.txt ]; then \
        cp /etc/flagos/flaggems-constraints.txt "${protect}"; \
    else \
        : > "${protect}"; \
    fi; \
    # Append a full freeze so any unlisted runtime package is also pinned.
    uv pip freeze --python /flagos/bin/python >> "${protect}" 2>/dev/null || true; \
    { grep -ivE '^[[:space:]]*(flag[_-]gems|setuptools|transformers)([[:space:]]|[=<>!~@]|$)' "${protect}" || true; } > "${protect}.tmp"; \
    mv "${protect}.tmp" "${protect}"; \
    /flagos/bin/python -c "import importlib.metadata as m; print(m.version('triton'))" > /tmp/base_triton.txt 2>/dev/null || : > /tmp/base_triton.txt

# --- APT packages (optional system-library dependencies) -------
#
# APT_PACKAGES: space-separated list supplied via --build-arg. Empty = skip.
# Tries Chinese mirrors in order (tsinghua → aliyun → tencent → 163) to
# avoid international network failures; falls back to the image default
# sources on all-mirror failure.
# BuildKit cache mount reuses downloaded .deb archives between builds.
# /var/lib/apt/lists is NOT cached: apt-get update always runs fresh so
# mirror selection stays consistent with the current sources.list.
RUN --mount=type=cache,id=flagos-apt-vllm,target=/var/cache/apt \
    if [ -n "${APT_PACKAGES}" ]; then \
        set -e; \
        _CODENAME="$(. /etc/os-release && echo "${VERSION_CODENAME:-focal}")"; \
        _ORIG="$(cat /etc/apt/sources.list 2>/dev/null || true)"; \
        _INSTALLED=0; \
        for _MIRROR in \
            "http://mirrors.tuna.tsinghua.edu.cn/ubuntu/" \
            "http://mirrors.aliyun.com/ubuntu/" \
            "http://mirrors.cloud.tencent.com/ubuntu/" \
            "http://mirrors.163.com/ubuntu/"; do \
            printf 'deb %s %s main restricted universe multiverse\ndeb %s %s-updates main restricted universe multiverse\ndeb %s %s-security main restricted universe multiverse\n' \
                   "${_MIRROR}" "${_CODENAME}" \
                   "${_MIRROR}" "${_CODENAME}" \
                   "${_MIRROR}" "${_CODENAME}" \
                > /etc/apt/sources.list 2>/dev/null || true; \
            if apt-get update -qq 2>/dev/null && \
               DEBIAN_FRONTEND=noninteractive apt-get install -y \
                   --no-install-recommends ${APT_PACKAGES} 2>/dev/null; then \
                _INSTALLED=1; break; \
            fi; \
            printf '%s\n' "${_ORIG}" > /etc/apt/sources.list 2>/dev/null || true; \
        done; \
        if [ "${_INSTALLED}" -eq 0 ]; then \
            printf '%s\n' "${_ORIG}" > /etc/apt/sources.list 2>/dev/null || true; \
            apt-get update -qq && \
            DEBIAN_FRONTEND=noninteractive apt-get install -y \
                --no-install-recommends ${APT_PACKAGES}; \
        fi; \
    fi

# --- Index strategy -------------------------------------------
# The uv installs below pair --index-url with --extra-index-url and add
# --index-strategy unsafe-best-match. The FlagOS daily and vendor indexes
# carry dev and +flagos wheels whose base name also exists on the public
# tencent mirror; uv's default first-index strategy would stop at tencent
# and miss them. -c /tmp/protect.txt still pins torch/triton/numpy either way.

# --- FlagTree (staging-swap, mirrors ops-test pattern) --------

# Install to /opt/flagtree.new and replace /opt/flagtree only on success,
# matching the ops-test upgrade step behaviour. Prepend to PYTHONPATH so
# the baked version is active without further setup.
RUN --mount=type=cache,id=flagos-uv-${FLAGTREE_PACKAGE},target=/root/.cache/uv \
    set -e; \
    if [ -n "${FLAGTREE_VERSION}" ] && [ -n "${FLAGTREE_PACKAGE}" ]; then \
        rm -rf /opt/flagtree.new; \
        uv pip install \
            --python /flagos/bin/python \
            --index-url "${FLAGOS_PYPI_DAILY}" \
            --extra-index-url "${EXTRA_PYPI}" \
            --index-strategy unsafe-best-match \
            --no-deps \
            --target /opt/flagtree.new \
            -c /tmp/protect.txt \
            "${FLAGTREE_PACKAGE}==${FLAGTREE_VERSION}"; \
        rm -rf /opt/flagtree; \
        mv /opt/flagtree.new /opt/flagtree; \
    fi

ENV PYTHONPATH=/opt/flagtree:${PYTHONPATH}

# --- FlagGems --------------------------------------------------

RUN --mount=type=cache,id=flagos-uv-flaggems,target=/root/.cache/uv \
    if [ -n "${FLAGGEMS_VERSION}" ]; then \
        uv pip install \
            --python /flagos/bin/python \
            --index-url "${FLAGOS_PYPI_DAILY}" \
            --extra-index-url "${EXTRA_PYPI}" \
            --index-strategy unsafe-best-match \
            --no-deps \
            -c /tmp/protect.txt \
            "flag-gems==${FLAGGEMS_VERSION}"; \
    fi

# --- vLLM (repacked +flagos wheel, default path) --------------

# The vendor PyPI carries the repacked wheel as vllm=={version}+flagos.
# The +flagos local label is mandatory — a bare == would fall through to
# the upstream wheel whose torch constraint would disturb the pinned matrix.
# Skipped (VLLM_FLAGOS_WHEEL=0) on a vendor-platform stack whose own wheel
# replaces +flagos; that stack installs its upstream vLLM base via
# VLLM_NODEPS_PACKAGES below and its platform wheel via the uv escape hatch.
RUN --mount=type=cache,id=flagos-uv-vllm,target=/root/.cache/uv \
    if [ "${VLLM_FLAGOS_WHEEL}" = "1" ]; then \
        uv pip install \
            --python /flagos/bin/python \
            --index-url "${FLAGOS_PYPI}" \
            --extra-index-url "${EXTRA_PYPI}" \
            --index-strategy unsafe-best-match \
            -c /tmp/protect.txt \
            "vllm==${VLLM_VERSION}+flagos"; \
    fi

# --- vLLM vendor base + platform wheels (no-deps, vendor-platform path) -------
#
# When a vendor platform wheel replaces +flagos, every vendor artifact installs
# here from VLLM_NODEPS_PACKAGES: the upstream vLLM base wheel, xgrammar, and the
# vendor platform wheels themselves (e.g. apache-tvm-ffi, mcoplib, vllm-metax),
# as bare requirements or direct wheel URLs. --no-deps keeps the pinned
# torch/triton/numpy matrix untouched: nothing listed here is torch/triton/numpy
# and no transitive dependency is resolved, so no install can replace the matrix.
#
# This step deliberately does NOT pass -c /tmp/protect.txt. protect.txt is a
# freeze of the base image, so it pins whatever vendor build the base already
# ships (e.g. apache-tvm-ffi==0.1.16, upstream vLLM's pin). A vendor platform
# needs a different build (e.g. apache-tvm-ffi 0.1.11+maca), supplied here as an
# exact wheel URL. Applying the freeze would re-pin the base's version and make
# uv resolve an absent one ("no version of apache-tvm-ffi==0.1.16"), failing the
# build. --no-deps already protects the matrix, so the constraint file is both
# unnecessary and harmful on this step. Empty = skip (default +flagos path).
RUN --mount=type=cache,id=flagos-uv-vllm-nodeps,target=/root/.cache/uv \
    if [ -n "${VLLM_NODEPS_PACKAGES}" ]; then \
        uv pip install \
            --python /flagos/bin/python \
            --index-url "${FLAGOS_PYPI}" \
            --extra-index-url "${EXTRA_PYPI}" \
            --index-strategy unsafe-best-match \
            --no-deps \
            ${VLLM_NODEPS_PACKAGES}; \
    fi

# --- vllm-plugin-fl -------------------------------------------

RUN --mount=type=cache,id=flagos-uv-plugin-fl,target=/root/.cache/uv \
    if [ -n "${PLUGIN_FL_VERSION}" ]; then \
        uv pip install \
            --python /flagos/bin/python \
            --index-url "${FLAGOS_PYPI}" \
            --extra-index-url "${EXTRA_PYPI}" \
            --index-strategy unsafe-best-match \
            -c /tmp/protect.txt \
            "vllm-plugin-fl==${PLUGIN_FL_VERSION}"; \
    fi

# --- FlagCX ----------------------------------------------------

# Full version pin including the local segment is required — PEP 440
# ignores the local label in a bare == comparison so a shortened pin
# would match another vendor's build of the same commit.
RUN --mount=type=cache,id=flagos-uv-flagcx,target=/root/.cache/uv \
    if [ -n "${FLAGCX_VERSION}" ]; then \
        uv pip install \
            --python /flagos/bin/python \
            --index-url "${FLAGOS_PYPI}" \
            --extra-index-url "${EXTRA_PYPI}" \
            --index-strategy unsafe-best-match \
            -c /tmp/protect.txt \
            "flagcx==${FLAGCX_VERSION}"; \
    fi

# --- Extra uv packages (additive escape hatch) ----------------
#
# Installed after every specialized step so extra packages layer on top
# without reordering FlagTree/FlagGems/vLLM/plugin/flagcx. -c /tmp/protect.txt
# keeps the torch/runtime matrix pinned.
#   UV_PACKAGES         -> public pip mirrors (tsinghua -> aliyun -> tencent
#                          -> 163); the first mirror that resolves wins.
#   UV_INDEXED_PACKAGES -> each 'spec|index_url' installed from that index.
RUN --mount=type=cache,id=flagos-uv-extra-vllm,target=/root/.cache/uv \
    set -e; \
    if [ -n "${UV_PACKAGES}" ]; then \
        _ok=0; \
        for _m in \
            "https://pypi.tuna.tsinghua.edu.cn/simple" \
            "https://mirrors.aliyun.com/pypi/simple" \
            "https://mirrors.cloud.tencent.com/pypi/simple" \
            "https://mirrors.163.com/pypi/simple"; do \
            if uv pip install \
                    --python /flagos/bin/python \
                    --index-url "${_m}" \
                    -c /tmp/protect.txt \
                    ${UV_PACKAGES}; then \
                _ok=1; break; \
            fi; \
        done; \
        if [ "${_ok}" -eq 0 ]; then \
            echo "uv: all public mirrors failed for: ${UV_PACKAGES}" >&2; \
            exit 1; \
        fi; \
    fi; \
    if [ -n "${UV_INDEXED_PACKAGES}" ]; then \
        for _tok in ${UV_INDEXED_PACKAGES}; do \
            _spec="${_tok%%|*}"; \
            _url="${_tok#*|}"; \
            uv pip install \
                --python /flagos/bin/python \
                --index-url "${_url}" \
                --extra-index-url "${EXTRA_PYPI}" \
                --index-strategy unsafe-best-match \
                -c /tmp/protect.txt \
                "${_spec}"; \
        done; \
    fi

# --- vLLM vendor cleanup (uninstall incompatible packages) -----
#
# A vendor platform may ship a package built against a torch ABI it does not
# use (e.g. the base image's torchaudio). Remove it after all installs so it
# cannot shadow the vendor stack. torch/triton/numpy are never listed here.
# '|| true' keeps an already-absent package non-fatal. Empty = skip.
RUN if [ -n "${VLLM_UNINSTALL_PACKAGES}" ]; then \
        uv pip uninstall --python /flagos/bin/python ${VLLM_UNINSTALL_PACKAGES} || true; \
    fi

# --- Triton provenance guard ----------------------------------
#
# FlagTree (installed to /opt/flagtree, first on PYTHONPATH) *is* triton:
# `import triton` must resolve to FlagTree, which carries the vendor ABI. The
# repacked app wheel still declares a `triton` dependency, so uv resolves and
# installs a generic triton wheel into site-packages (wrong ABI for vendor
# hardware). Remove a generic triton that THIS build newly introduced so
# FlagTree stays the sole triton. A triton the runtime base legitimately ships
# is pinned by -c /tmp/protect.txt and is left in place; torch/numpy are never
# removed here.
RUN set -e; \
    base_triton="$(cat /tmp/base_triton.txt 2>/dev/null || true)"; \
    now_triton="$(/flagos/bin/python -c 'import importlib.metadata as m; print(m.version("triton"))' 2>/dev/null || true)"; \
    if [ -z "${base_triton}" ] && [ -n "${now_triton}" ]; then \
        if [ -d /opt/flagtree ]; then \
            echo "[triton-guard] base shipped no triton; app pulled generic triton==${now_triton}; removing so FlagTree (/opt/flagtree) provides import triton"; \
            uv pip uninstall --python /flagos/bin/python triton; \
        else \
            echo "[triton-guard] WARNING: generic triton==${now_triton} present but /opt/flagtree missing; leaving it so import triton does not break" >&2; \
        fi; \
    elif [ -n "${base_triton}" ] && [ "${base_triton}" != "${now_triton}" ]; then \
        echo "[triton-guard] WARNING: base triton ${base_triton} -> ${now_triton:-<none>}; expected pinned by protect.txt, leaving in place for review" >&2; \
    else \
        echo "[triton-guard] triton unchanged (base='${base_triton:-<none>}' now='${now_triton:-<none>}') — no action"; \
    fi

# --- App env ---------------------------------------------------

# Bake per-backend env vars into /etc/profile.d/app_env.sh.
# Lines are 'export'-prefixed so they survive the launcher's exec
# (bare KEY=value assignments die with the sourcing shell).
RUN if [ -n "${APP_ENV}" ]; then \
        printf '%s\n' "${APP_ENV}" | sed 's/^/export /' \
            > /etc/profile.d/app_env.sh; \
    fi

# --- Serve launcher -------------------------------------------

COPY vllm/vllm-serve /usr/local/bin/vllm-serve
RUN chmod +x /usr/local/bin/vllm-serve

# vLLM plugin allowlist. VLLM_PLUGINS is an allowlist: "fl" selects the FlagOS
# plugin; an empty value must leave the variable UNSET, because an empty
# allowlist loads NO plugins and a vendor platform wheel could not register its
# MACA/HCU/MUSA platform. Docker ENV cannot express "unset when empty", so write
# it to /etc/profile.d only when non-empty; the vllm-serve launcher and the
# verify blocks source /etc/profile.d/*.sh before exec.
RUN if [ -n "${VLLM_PLUGINS}" ]; then \
        printf 'export VLLM_PLUGINS=%s\n' "${VLLM_PLUGINS}" \
            > /etc/profile.d/vllm_plugins.sh; \
    fi
WORKDIR /workspace
CMD ["vllm-serve", "--model", "/data/models/Qwen3-4B", "--port", "8031", \
    "--gpu-memory-utilization", "0.6", "--enforce-eager", "--trust-remote-code", \
    "--max-model-len", "2048", "--dtype", "bfloat16"]

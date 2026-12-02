# image-tag: vllm0.29.0-metax-c550-maca3.10.1.11
# runner-backend: C550
# SPDX-License-Identifier: Apache-2.0
#
# Standalone MetaX C550 vLLM image (vendor-official vllm_metax adapter).
#
# Mirrors the green optest recipe (flagos-ai/optest#84): upstream vLLM 0.29.0
# base + xgrammar + the MetaX platform wheels (apache-tvm-ffi 0.1.11+maca,
# mcoplib, vllm_metax 0.29.0), all installed --no-deps so the base image's
# torch 2.10 / triton (FlagTree) / numpy matrix is never disturbed. VLLM_PLUGINS
# is left UNSET so vllm_metax auto-registers as the MACA platform plugin (an
# empty allowlist would load no plugins).
#
# See container/README.md "Standalone per-vendor Dockerfiles".

ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-metax-maca3.10.1.11:2.3.0
FROM ${BASE_IMAGE}

# Proxy relayed from CI as --build-arg. ARG (not ENV) keeps it out of the image.
ARG http_proxy=
ARG https_proxy=
ARG no_proxy=

# Platform-wide MetaX env, required on every metax image. Baked as ENV so a
# non-login `docker run ... python` sees it without sourcing a profile.
ENV MACA_DIRECT_DISPATCH=1 \
    FLAGTREE_BACKEND=metax

# Package indexes. FlagOS daily carries FlagTree/FlagGems dev wheels; the MetaX
# vendor wheels are direct URLs below. A public mirror is the extra index for
# xgrammar. All .net/.cn indexes stay off any proxy (handled on the runner).
ARG FLAGOS_PYPI_DAILY=https://resource.flagos.net/repository/flagos-pypi-daily/simple
ARG FLAGOS_PYPI=https://resource.flagos.net/repository/flagos-pypi-metax/simple
ARG EXTRA_PYPI=https://mirrors.cloud.tencent.com/pypi/simple

# FlagTree provides `import triton` with the MACA ABI. Install into /opt/flagtree
# via a staging swap so a failed install never replaces a working tree, then
# prepend it to PYTHONPATH.
RUN rm -rf /opt/flagtree.new \
    && uv pip install --python /flagos/bin/python --no-deps \
        --index-url "${FLAGOS_PYPI_DAILY}" --extra-index-url "${EXTRA_PYPI}" \
        --index-strategy unsafe-best-match \
        --target /opt/flagtree.new \
        flagtree-metax==0.7.1.dev20261125 \
    && rm -rf /opt/flagtree \
    && mv /opt/flagtree.new /opt/flagtree
ENV PYTHONPATH=/opt/flagtree:${PYTHONPATH}

# FlagGems (--no-deps: leave the pinned torch/triton/numpy untouched).
RUN uv pip install --python /flagos/bin/python --no-deps \
        --index-url "${FLAGOS_PYPI_DAILY}" --extra-index-url "${EXTRA_PYPI}" \
        --index-strategy unsafe-best-match \
        flag-gems==5.5.0.dev20261123

# vLLM base + MetaX platform wheels, all --no-deps and WITHOUT any -c constraint.
# Upstream vLLM 0.29.0 pins apache-tvm-ffi==0.1.16 but the MetaX stack needs
# 0.1.11+maca, so a base-image constraint freeze must not re-pin (and block) it.
# Direct wheel URLs are index-independent; xgrammar resolves from the indexes.
RUN uv pip install --python /flagos/bin/python --no-deps \
        --index-url "${FLAGOS_PYPI}" --extra-index-url "${EXTRA_PYPI}" \
        --index-strategy unsafe-best-match \
        "https://files.pythonhosted.org/packages/ca/09/7f79450e21bd1c2a0897ab946a544816a4f7e04c54f0ca49849b14b12d6a/vllm-0.29.0-cp38-abi3-manylinux_2_28_x86_64.whl#sha256=09d48617fc2be9c6cdcd5db480651ab0d84817b257204f2cc2e3ecbb70bbb635" \
        "xgrammar==0.2.8" \
        "https://repos.metax-tech.com/r/maca-pypi/packages/apache-tvm-ffi/0.1.11+maca/apache_tvm_ffi-0.1.11+maca-cp312-abi3-linux_x86_64.whl#sha256=266a9267ff07678c2f18b920c30c3cd0b0c5b0c52971e822714a7cc256bfe060" \
        "https://repos.metax-tech.com/r/maca-pypi/packages/mcoplib/0.4.14+gf3794c4.maca3.9.0.31.torch2.10/mcoplib-0.4.14+gf3794c4.maca3.9.0.31.torch2.10-cp312-cp312-linux_x86_64.whl#sha256=2733e4d1bb338ef3f6b2e152c41ebdeddff03bd5b28ae87f58177bdcca3adc23" \
        "https://repos.metax-tech.com/r/maca-pypi/packages/vllm-metax/0.29.0+gdc48c1.d20261030.maca3.9.0.9.torch2.10.0/vllm_metax-0.29.0+gdc48c1.d20261030.maca3.9.0.9.torch2.10.0-cp312-cp312-linux_x86_64.whl#sha256=873329f1dd3d6b01e45d41f9812a576fe792644fb07d80f56817a0a23849a5b8"

# Remove torchaudio: the base ships it against a torch ABI vllm_metax does not
# use, where it would otherwise shadow the vendor stack. Non-fatal if absent.
RUN uv pip uninstall --python /flagos/bin/python torchaudio || true

# vllm_metax vendor deps that the --no-deps installs above skip. The MetaX extra
# (vLLM-MetaX pyproject / the optest metax group) requires scikit-learn and
# xgboost; install them with deps but pin numpy<2 so neither pulls the NumPy 2
# ABI that torch-metax (numpy 1.26) cannot load.
RUN uv pip install --python /flagos/bin/python \
        --index-url "${EXTRA_PYPI}" \
        --index-strategy unsafe-best-match \
        "scikit-learn>=1.4,<2.0" \
        "xgboost==3.3.0" \
        "numpy<2"

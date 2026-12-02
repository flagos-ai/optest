# Container Images

This directory holds optest-managed application container images for vLLM,
Megatron, and sglang across the supported vendor stacks. Each
vendor/backend/runtime gets **one self-contained Dockerfile** that `FROM`s its
`flagos-runtime` base and then installs the few packages the base lacks, one
step at a time — mirroring each vendor's own official Dockerfile. There is no
central config file; the Dockerfiles are self-describing and discovered by glob.

The build workflow's goal is narrow: **prove each image builds.** It does not
push by default and does not run a serve/fastapi stack. Functional checking is
import-only and opt-in (see below).

## Layout and naming

```
container/
  vllm/
    metax-c550-maca3.10.1.11.Dockerfile       # vendor adapter: vllm_metax
    hygon-bw1000-dtk26.10.Dockerfile          # vendor adapter: vllm-hcu (DAS)
    mthreads-mtt-s5000-musa5.2.0.Dockerfile   # vendor adapter: vllm_musa
    nvidia-h800-cuda13.0.3.Dockerfile         # FlagOS plugin-FL (real CUDA vllm)
    iluvatar-bi-v150-corex5.0.1.Dockerfile    # FlagOS plugin-FL
    thead-ppu-zw810e-ppu2.2.1.Dockerfile      # FlagOS plugin-FL
  sglang/
    hygon-bw1000-dtk26.04.Dockerfile          # FlagOS wheels: sglang 0.5.18+flagos
  megatron/
    hygon-bw1000-dtk26.04.Dockerfile          # FlagOS wheel: megatron-core[rl] 0.18.2
  scripts/
    discover_images.py                         # glob + header -> build matrix
```

File name: `<vendor>-<backend-lowercased>-<runtime><version>.Dockerfile`, where
`<backend>` is the exact `.github/configs/backends/` stem. `discover_images.py`
globs `container/<app>/*.Dockerfile`, so the file must carry the `.Dockerfile`
suffix to be discovered.

## Header contract

Every standalone Dockerfile begins with two greppable header lines before its
`FROM`, then defaults its own base image:

```dockerfile
# image-tag: vllm0.29.0-metax-c550-maca3.10.1.11
# runner-backend: C550
ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-metax-maca3.10.1.11:2.3.0
FROM ${BASE_IMAGE}
```

- `# image-tag:` — the repository/tag stem; the workflow publishes
  `harbor.baai.ac.cn/flaggems/<image-tag>:<YYYYMMDD>-<sha8>`.
- `# runner-backend:` — the backend-YAML stem; the workflow resolves
  `runner_labels`, `output_base_dir`, and `container_options` from
  `.github/configs/backends/<backend>.yaml` (the single source of truth for
  runners — no runner identity is duplicated here).
- `ARG BASE_IMAGE=... / FROM ${BASE_IMAGE}` — a hardcoded default base, still
  overridable with `--build-arg`.

`discover_images.py` reads these headers, resolves the runner labels and output
base dir from the backend YAML, and prints the GitHub Actions
`{"include": [...]}` matrix. A missing header key or an unknown backend stem is a
hard error, so a typo cannot silently drop an image or produce a runner-less job.

```bash
# All images (8), or filter by app / stem substring.
python container/scripts/discover_images.py --app all
python container/scripts/discover_images.py --app vllm --target metax
```

## Build-only workflow

`.github/workflows/container-build.yaml` (workflow_dispatch):

| Input | Default | Description |
| --- | --- | --- |
| `app` | `all` | `vllm`, `sglang`, `megatron`, or `all` |
| `target` | `''` | substring filter on the Dockerfile stem (e.g. `metax`, `nvidia`) |
| `push` | `false` | push to Harbor after build (and verify, when enabled) passes |
| `verify` | `false` | run the opt-in import-only verify step |

`set-matrix` (GitHub-hosted) runs `discover_images.py`; `build` runs on each
backend's self-hosted runner (`runner_labels`). The one mandatory step is
**Build image** (`docker build`); proxy is relayed via `--build-arg` without
echoing values. **Push stays off unless `push=true` is set explicitly.**

## Import-only verify (opt-in)

With `verify=true`, a single `docker run <container_options> <image> python3 -c`
imports what each family provides — no server, no fastapi. For example metax
asserts `import vllm, vllm_metax, flagcx` and vLLM `0.29.0`; the FlagOS plugin-FL
images assert `import torch, flag_gems, vllm`. Device/privilege flags come from
the backend YAML's `container_options`.

## The two vLLM families

- **Vendor-official adapter** — the vendor's own vLLM plugin
  (`vllm_metax` / `vllm-hcu` / `vllm_musa`), used for metax, hygon, mthreads.
- **FlagOS plugin-FL** — upstream vLLM + `flaggems-vllm` (the FL plugin path),
  used for nvidia, iluvatar, thead.

## Published image location

`harbor.baai.ac.cn/flaggems/<image-tag>:<YYYYMMDD>-<sha8>`

Example:
`harbor.baai.ac.cn/flaggems/vllm0.29.0-metax-c550-maca3.10.1.11:20261202-4b5c94af`

After publishing a new image, point the relevant backend YAML's
`container_image` at it:

```yaml
# .github/configs/backends/C550.yaml
container_image: harbor.baai.ac.cn/flaggems/vllm0.29.0-metax-c550-maca3.10.1.11:20261202-4b5c94af
```

For repos that override per-backend images in `repos.yaml`
(FlagGems-sglang, FlagTrain), update their `container_images:` block.

## Status

metax vLLM (0.29.0) mirrors the validated optest recipe and is the
highest-confidence build; nvidia and thead follow their `vllm-plugin-FL`
references and build green. iluvatar, the hygon trio, and mthreads are honest
**seeds** built `FROM` the runtime — their header lists the exact
versions/kernels to pin on the first green run on each vendor runner.

This standalone system replaces the earlier shared build (one ARG-driven
`Dockerfile` per app assembled from `configs.yaml` by `gen_matrix.py`, with a
serve/op verify in `app-image.yaml`). Those files were removed once the
per-vendor Dockerfiles built green; see the git history for the retired layout.

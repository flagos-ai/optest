# Installing `docker buildx` on the vendor build runners

The standalone container images (`container/<app>/*.Dockerfile`) are built by
`.github/workflows/container-build.yaml` on each vendor's self-hosted runner.
That workflow prefers the BuildKit path and **auto-detects** the buildx plugin:

```bash
# .github/workflows/container-build.yaml (Build image step)
if docker buildx version >/dev/null 2>&1; then
  bk=1
else
  bk=0
  echo "docker buildx not available on this runner; using the legacy builder (DOCKER_BUILDKIT=0)."
fi
DOCKER_BUILDKIT=$bk docker build --pull --file "<dockerfile>" --tag "<tag>" ... container
```

The standalone Dockerfiles use no BuildKit-only features (no `RUN --mount`, no
heredoc), so a runner **without** buildx still builds via the legacy
`DOCKER_BUILDKIT=0` builder. Installing buildx is therefore an **upgrade, not a
requirement**: it gives the runner the faster BuildKit path, better layer-cache
reuse, and `docker buildx` subcommands. Install it where `docker buildx version`
currently fails (observed on MThreads MTT-S5000).

This document has **no login/SSH details** and **no real proxy values** — proxy
endpoints and credentials live only in the local agent config, never in this
repo. Replace every `<...>` placeholder with the value your team provides.

## Scope

One Docker CLI plugin binary (`docker-buildx`) installed per runner. All runners
are Linux; the binary is chosen by CPU architecture, not by vendor — so the
procedure is identical everywhere and only the **network path** differs per
vendor (which proxy, or a direct mirror). Covered servers: the two NVIDIA H800
hosts (`nvidia`, `nvidia3`) and the hygon, metax, mthreads, iluvatar (tianshu),
cambricon, kunlunxin, enflame, huawei (ascend), and amd runners.

## 1. Pick the version and architecture

Latest release at time of writing: **`v0.39.1`**
(<https://github.com/docker/buildx/releases>). Check the releases page for a
newer tag and bump `BUILDX_VERSION` if desired.

```bash
BUILDX_VERSION=v0.39.1
OS=linux
case "$(uname -m)" in
  x86_64|amd64)  ARCH=amd64 ;;
  aarch64|arm64) ARCH=arm64 ;;   # Huawei Ascend (Kunpeng) hosts are arm64
  *) echo "unsupported arch: $(uname -m)" >&2; exit 1 ;;
esac
ASSET="buildx-${BUILDX_VERSION}.${OS}-${ARCH}"
echo "will install ${ASSET}"
```

Release asset names follow `buildx-<tag>.<os>-<arch>`, e.g.
`buildx-v0.39.1.linux-amd64` and `buildx-v0.39.1.linux-arm64`.

## 2. Download the binary

Pick the matching network path from the per-vendor table in section 5. The
download goes to a temp file; section 3 installs it as the CLI plugin.

### 2a. Chinese vendor runners (hygon / metax / mthreads / iluvatar / cambricon / kunlunxin / enflame / huawei / amd)

`github.com` is overseas, so it needs the overseas proxy; `.cn`/`.net` stay
direct. Scope the proxy to the one command:

```bash
env https_proxy="<CN_OVERSEAS_PROXY>" http_proxy="<CN_OVERSEAS_PROXY>" \
    no_proxy="localhost,127.0.0.1,.cn,.net,.baai.ac.cn,resource.flagos.net" \
  curl -fL -o /tmp/docker-buildx \
    "https://github.com/docker/buildx/releases/download/${BUILDX_VERSION}/${ASSET}"
```

If the runner cannot reach GitHub even through the proxy, use the FlagOS
filestore mirror instead (it is `.net`, so **no proxy** — direct). Open the
vendor bucket in a browser to find the exact object path, then download the raw
object:

- Browse: `https://resource.flagos.net/#browse/browse:flagos-filestore:<vendor>`
  (`<vendor>` = `hygon`, `metax`, `mthreads`, `iluvatar`, `cambricon`,
  `kunlunxin`, `enflame`, `ascend`, `amd` — the keyword for that server).
- Raw download (adjust the path to what the browse view shows):

  ```bash
  curl -fL -o /tmp/docker-buildx \
    "https://resource.flagos.net/repository/flagos-filestore/<vendor>/<path-to>/${ASSET}"
  ```

### 2b. NVIDIA H800 runners (`nvidia`, `nvidia3`)

These two hosts route **all** traffic (including `.cn`) through their own proxy,
so set the proxy with no `no_proxy` exclusions:

```bash
env https_proxy="<NVIDIA_PROXY>" http_proxy="<NVIDIA_PROXY>" \
  curl -fL -o /tmp/docker-buildx \
    "https://github.com/docker/buildx/releases/download/${BUILDX_VERSION}/${ASSET}"
```

## 3. Install as a Docker CLI plugin

Install for the user that runs the Docker/Actions daemon (usually the runner's
own user). The user-level path needs no root:

```bash
mkdir -p ~/.docker/cli-plugins
install -m 0755 /tmp/docker-buildx ~/.docker/cli-plugins/docker-buildx
rm -f /tmp/docker-buildx
```

For an all-users install (runner executes as root or another account), use the
system plugin directory instead:

```bash
sudo install -m 0755 /tmp/docker-buildx /usr/local/lib/docker/cli-plugins/docker-buildx
# some distros expect /usr/libexec/docker/cli-plugins instead
```

## 4. Verify

```bash
docker buildx version          # e.g. github.com/docker/buildx v0.39.1 <sha>
docker buildx install          # optional: make `docker build` an alias of buildx
```

Once `docker buildx version` exits 0, the next `container-build.yaml` run on
that runner selects `DOCKER_BUILDKIT=1` automatically — no workflow change
needed. A custom `docker buildx create` builder is **not** required: the default
`docker` driver uses the daemon's built-in BuildKit, and the images need no
extra builder. (Only create one — `docker buildx create --driver docker-container`
— for advanced cache/multi-platform work; that driver pulls a `moby/buildkit`
image, which on a Chinese runner needs a registry mirror or the proxy.)

### Package-manager alternative

If the runner already has Docker's official apt/dnf repository configured, the
plugin ships as a package and you can skip the manual binary download:

```bash
sudo apt-get update && sudo apt-get install -y docker-buildx-plugin   # Debian/Ubuntu
sudo dnf install -y docker-buildx-plugin                              # RHEL/CentOS/Fedora
```

The Docker repo is overseas, so apply the same proxy rule as section 2 when the
package metadata lives on `download.docker.com`.

## 5. Per-vendor reference

Same binary everywhere (by arch); only the network path and filestore keyword
differ. `<CN_OVERSEAS_PROXY>` and `<NVIDIA_PROXY>` are redacted placeholders.

| Server(s) | Vendor key | Backend | Arch | GitHub network path | Filestore keyword |
| --- | --- | --- | --- | --- | --- |
| `nvidia`, `nvidia3` | nvidia | H800 | amd64 | all traffic via `<NVIDIA_PROXY>` | — (use GitHub) |
| hygon | hygon | BW1000 | amd64 | `<CN_OVERSEAS_PROXY>`; `.cn`/`.net` direct | `hygon` |
| metax | metax | C550 | amd64 | `<CN_OVERSEAS_PROXY>`; `.cn`/`.net` direct | `metax` |
| mthreads | mthreads | MTT-S5000 | amd64 | `<CN_OVERSEAS_PROXY>`; `.cn`/`.net` direct | `mthreads` |
| tianshu | iluvatar | BI-V150 | amd64 | `<CN_OVERSEAS_PROXY>`; `.cn`/`.net` direct | `iluvatar` |
| cambricon | cambricon | — | amd64 | `<CN_OVERSEAS_PROXY>`; `.cn`/`.net` direct | `cambricon` |
| kunlunxin | kunlunxin | — | amd64 | `<CN_OVERSEAS_PROXY>`; `.cn`/`.net` direct | `kunlunxin` |
| enflame | enflame | — | amd64 | `<CN_OVERSEAS_PROXY>`; `.cn`/`.net` direct | `enflame` |
| huawei | ascend | — | **arm64** | `<CN_OVERSEAS_PROXY>`; `.cn`/`.net` direct | `ascend` |
| amd | amd | — | amd64 | `<CN_OVERSEAS_PROXY>`; `.cn`/`.net` direct | `amd` |

Notes:

- The two NVIDIA hosts are the only special case: everything goes through
  `<NVIDIA_PROXY>`, so do **not** add `no_proxy` exclusions there.
- Verify the architecture on the box with `uname -m` before downloading; the
  Huawei Ascend (Kunpeng) hosts are arm64, and a thead host may be too.
- The filestore is a fallback for runners that cannot reach GitHub. If the
  vendor bucket has no buildx object, download from the official GitHub release
  through the proxy (section 2).

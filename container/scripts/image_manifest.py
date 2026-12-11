#!/usr/bin/env python3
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

"""Record the container images published to Harbor and render a per-app view.

This is the bookkeeping half of the standalone container build (see
container/README.md). After a `push=true` run of
`.github/workflows/container-build.yaml`, each matrix job that actually pushed an
image emits one record with `emit-record`; the `update-manifest` job then merges
every record into `container/images.json`, appends `container/images-history.jsonl`,
and renders `container/IMAGES.md` with `merge`.

The manifest (`images.json`) is the machine-readable source of truth: the latest
image per `image-tag` stem. The history log (`images-history.jsonl`) is an
append-only record of every push ever seen. `IMAGES.md` is a rendered view grouped
by app subdirectory (vllm -> sglang -> megatron); it is generated, never hand-edited.

This module is intentionally stdlib-only (no PyYAML) so it runs unchanged on the
bare vendor self-hosted runners that emit records and in the GitHub-hosted job that
merges them. A record is emitted by the host python of each build runner, which can
predate 3.7 (the thead PPU runner does), so this file avoids `from __future__ import
annotations`, PEP 604 `X | None` unions, and PEP 585 subscripted builtin generics in
its signatures -- any of which an older interpreter rejects at import -- and uses bare
builtin annotations instead. All provenance is captured from the workflow at push
time, so nothing here queries the Harbor registry.

Subcommands:
    emit-record   one pushed image -> a single record JSON (run on the build runner)
    merge         record JSON(s) -> update images.json + images-history.jsonl + IMAGES.md
    render        images.json -> IMAGES.md (regenerate the rendered view only)

Example (local regenerate of the rendered doc):
    python container/scripts/image_manifest.py render \\
        --manifest container/images.json --out container/IMAGES.md
"""

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

# Current on-disk manifest schema. Bump when the record/manifest shape changes.
# v2 added the per-image `digest` (registry sha256 content digest).
SCHEMA_VERSION = 2

# Apps are rendered in this fixed order; it also orders the manifest entries so the
# JSON and the Markdown stay stable and diff-friendly across runs.
APP_ORDER = ("vllm", "sglang", "megatron")

# Default repository, used to build Dockerfile blob links and to describe where the
# images live. Overridable with --repo-url for a fork.
DEFAULT_REPO_URL = "https://github.com/flagos-ai/optest"

# Matches the leading `ARG BASE_IMAGE=<value>` a standalone Dockerfile declares, so a
# record can capture the exact runtime base an image was built from.
_BASE_IMAGE_RE = re.compile(r"""^\s*ARG\s+BASE_IMAGE\s*=\s*["']?([^"'\s]+)""")


def utc_now() -> str:
    """Return the current time as a second-resolution UTC ISO-8601 string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def split_image(image: str) -> tuple:
    """Split a full image reference into its ``(image_tag_stem, tag)``.

    ``harbor.baai.ac.cn/flaggems/vllm0.33.0-hygon-bw1000-dtk26.10:20261208-78d2071b``
    -> ``("vllm0.33.0-hygon-bw1000-dtk26.10", "20261208-78d2071b")``. The stem is the
    last path segment before the tag; it is the stable key a later run re-publishes.
    """
    ref, _, tag = image.rpartition(":")
    if not ref or not tag:
        sys.exit(
            f"image reference {image!r} is not of the form "
            "host/project/<image-tag-stem>:<tag>."
        )
    stem = ref.rsplit("/", 1)[-1]
    return stem, tag


def parse_base_image(dockerfile: Path) -> str:
    """Return the Dockerfile's ``ARG BASE_IMAGE`` default, or ``""`` if absent.

    Scans only the leading lines up to the first ``FROM``; a Dockerfile that is not
    present (e.g. when seeding from history) yields an empty base image rather than
    an error.
    """
    try:
        with open(dockerfile, encoding="utf-8") as handle:
            for raw in handle:
                if raw.lstrip().startswith("FROM "):
                    break
                match = _BASE_IMAGE_RE.match(raw)
                if match:
                    return match.group(1)
    except OSError:
        return ""
    return ""


def emit_record(
    *,
    app: str,
    vendor: str,
    backend: str,
    image: str,
    dockerfile: str,
    commit: str,
    run_url: str,
    built_at=None,
    base_image=None,
    digest=None,
) -> dict:
    """Build one image record dict from the facts the build job knows.

    ``image_tag_stem``/``tag`` are derived from ``image``; ``base_image`` is parsed
    from the Dockerfile when not supplied; ``built_at`` defaults to now (UTC).
    ``digest`` is the registry content digest (``sha256:...``) of the pushed image,
    letting the manifest pin an exact, immutable image independent of its mutable
    tag; it is optional and defaults to an empty string.
    """
    stem, tag = split_image(image)
    if base_image is None:
        base_image = parse_base_image(Path(dockerfile))
    return {
        "app": app,
        "vendor": vendor,
        "backend": backend,
        "image_tag_stem": stem,
        "tag": tag,
        "image": image,
        "dockerfile": dockerfile,
        "base_image": base_image,
        "digest": digest or "",
        "commit": commit,
        "built_at": built_at or utc_now(),
        "run_url": run_url,
    }


def _sort_key(record: dict) -> tuple:
    """Order records by fixed app order, then by image-tag stem."""
    try:
        app_index = APP_ORDER.index(record.get("app", ""))
    except ValueError:
        app_index = len(APP_ORDER)
    return (app_index, record.get("image_tag_stem", ""))


def empty_manifest() -> dict:
    """Return a fresh, empty manifest."""
    return {"schema_version": SCHEMA_VERSION, "images": []}


def load_manifest(path: Path) -> dict:
    """Load an existing manifest, or return an empty one when the file is absent."""
    if not path.exists():
        return empty_manifest()
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    data.setdefault("schema_version", SCHEMA_VERSION)
    data.setdefault("images", [])
    return data


def merge_records(
    manifest: dict,
    records: list,
    *,
    generated_at=None,
    generated_run_url: str = "",
) -> dict:
    """Merge ``records`` into ``manifest``, keeping the latest image per stem.

    An incoming record replaces the stored one for its ``image_tag_stem`` only when
    its ``built_at`` is newer (or equal), so a re-run that reports an older build can
    never regress the manifest. The result's ``images`` list is re-sorted into the
    stable app/stem order.
    """
    by_stem = {rec["image_tag_stem"]: rec for rec in manifest.get("images", [])}
    for record in records:
        stem = record["image_tag_stem"]
        existing = by_stem.get(stem)
        if existing is None or record.get("built_at", "") >= existing.get(
            "built_at", ""
        ):
            by_stem[stem] = record
    merged = dict(manifest)
    merged["schema_version"] = SCHEMA_VERSION
    merged["images"] = sorted(by_stem.values(), key=_sort_key)
    merged["generated_at"] = generated_at or utc_now()
    merged["generated_run_url"] = generated_run_url
    return merged


def append_history(path: Path, records: list) -> None:
    """Append each record to ``path`` as one compact JSON line (JSONL)."""
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        for record in sorted(records, key=_sort_key):
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def _md_cell(value: str) -> str:
    """Escape a value for a Markdown table cell (pipes would break the column)."""
    return value.replace("|", "\\|") if value else "—"


def _dockerfile_link(record: dict, repo_url: str) -> str:
    """Render the Dockerfile cell as a blob link pinned to the build commit."""
    dockerfile = record.get("dockerfile", "")
    commit = record.get("commit", "")
    if dockerfile and commit:
        return f"[`{dockerfile}`]({repo_url}/blob/{commit}/{dockerfile})"
    return f"`{dockerfile}`" if dockerfile else "—"


def _run_link(record: dict) -> str:
    """Render the workflow-run cell as a link labelled by the run id."""
    run_url = record.get("run_url", "")
    if not run_url:
        return "—"
    run_id = run_url.rstrip("/").rsplit("/", 1)[-1]
    return f"[{run_id}]({run_url})"


def render_markdown(manifest: dict, *, repo_url: str = DEFAULT_REPO_URL) -> str:
    """Render the manifest as per-app Markdown tables.

    Produces a `vllm` / `sglang` / `megatron` section (only for apps that have
    images), each a table of image-tag stem, tag, Dockerfile (blob link), base
    image, build time, commit, workflow run, and the registry digest (the full
    `sha256:...`, so a reader can pull the exact image by digest).
    """
    images = manifest.get("images", [])
    lines = []
    lines.append("# Latest Harbor Container Images")
    lines.append("")
    lines.append(
        "<!-- Generated by container/scripts/image_manifest.py from "
        "container/images.json. Do not edit by hand. -->"
    )

    generated_at = manifest.get("generated_at", "")
    generated_run_url = manifest.get("generated_run_url", "")
    stamp = f"_Updated {generated_at}" if generated_at else "_Updated"
    if generated_run_url:
        run_id = generated_run_url.rstrip("/").rsplit("/", 1)[-1]
        stamp += f" by run [{run_id}]({generated_run_url})"
    stamp += "._"
    lines.append("")
    lines.append(stamp)
    lines.append("")
    lines.append(
        "Images currently published to "
        "`harbor.baai.ac.cn/flaggems/<image-tag>:<YYYYMMDD>-<sha8>`, grouped by app. "
        "This file is regenerated after every `push=true` run of "
        "`container-build.yaml`; full history is in `images-history.jsonl` and this "
        "branch's commit log."
    )
    lines.append("")

    if not images:
        lines.append("No images recorded yet.")
        lines.append("")
        return "\n".join(lines)

    header = (
        "| image-tag | tag | Dockerfile | base image | built (UTC) | commit | run "
        "| digest |"
    )
    divider = "| --- | --- | --- | --- | --- | --- | --- | --- |"
    for app in APP_ORDER:
        app_images = [img for img in images if img.get("app") == app]
        if not app_images:
            continue
        lines.append(f"## {app}")
        lines.append("")
        lines.append(header)
        lines.append(divider)
        for record in sorted(app_images, key=_sort_key):
            row = " | ".join(
                [
                    f"`{_md_cell(record.get('image_tag_stem', ''))}`",
                    f"`{_md_cell(record.get('tag', ''))}`",
                    _dockerfile_link(record, repo_url),
                    f"`{_md_cell(record.get('base_image', ''))}`"
                    if record.get("base_image")
                    else "—",
                    _md_cell(record.get("built_at", "")),
                    f"`{_md_cell(record.get('commit', ''))}`"
                    if record.get("commit")
                    else "—",
                    _run_link(record),
                    f"`{_md_cell(record.get('digest', ''))}`"
                    if record.get("digest")
                    else "—",
                ]
            )
            lines.append(f"| {row} |")
        lines.append("")

    return "\n".join(lines)


def write_json(path: Path, data: dict) -> None:
    """Write ``data`` as pretty, newline-terminated, deterministic JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def write_text(path: Path, text: str) -> None:
    """Write UTF-8 text, ensuring a single trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text if text.endswith("\n") else text + "\n")


def load_records(path: Path) -> list:
    """Load record(s) from a single JSON file or a directory of JSON files.

    Each file may hold one record (a dict) or a list of records.
    """
    files = sorted(path.glob("*.json")) if path.is_dir() else [path]
    records = []
    for file in files:
        with open(file, encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, list):
            records.extend(payload)
        else:
            records.append(payload)
    return records


def _cmd_emit_record(args: argparse.Namespace) -> None:
    record = emit_record(
        app=args.app,
        vendor=args.vendor,
        backend=args.backend,
        image=args.image,
        dockerfile=args.dockerfile,
        commit=args.commit,
        run_url=args.run_url,
        built_at=args.built_at,
        base_image=args.base_image,
        digest=args.digest,
    )
    text = json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True)
    if args.out:
        write_text(Path(args.out), text)
    else:
        print(text)


def _cmd_merge(args: argparse.Namespace) -> None:
    records = load_records(Path(args.records))
    manifest = load_manifest(Path(args.manifest))
    manifest = merge_records(
        manifest,
        records,
        generated_run_url=args.generated_run_url,
    )
    write_json(Path(args.manifest), manifest)
    if args.history:
        append_history(Path(args.history), records)
    if args.render:
        write_text(Path(args.render), render_markdown(manifest, repo_url=args.repo_url))
    print(
        f"Merged {len(records)} record(s); manifest now tracks "
        f"{len(manifest['images'])} image(s)."
    )


def _cmd_render(args: argparse.Namespace) -> None:
    manifest = load_manifest(Path(args.manifest))
    write_text(Path(args.out), render_markdown(manifest, repo_url=args.repo_url))
    print(f"Rendered {args.out} from {args.manifest}.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Record published container images and render a per-app view."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    emit = sub.add_parser("emit-record", help="Emit one image record as JSON.")
    emit.add_argument("--app", required=True)
    emit.add_argument("--vendor", required=True)
    emit.add_argument("--backend", required=True)
    emit.add_argument("--image", required=True, help="Full host/project/stem:tag ref.")
    emit.add_argument("--dockerfile", required=True, help="Repo-relative Dockerfile.")
    emit.add_argument("--commit", required=True)
    emit.add_argument("--run-url", required=True)
    emit.add_argument("--built-at", default=None, help="UTC ISO-8601; default now.")
    emit.add_argument(
        "--base-image",
        default=None,
        help="Override; default parsed from the Dockerfile's ARG BASE_IMAGE.",
    )
    emit.add_argument(
        "--digest",
        default=None,
        help="Registry content digest (sha256:...) of the pushed image; optional.",
    )
    emit.add_argument("--out", default=None, help="Output file; default stdout.")
    emit.set_defaults(func=_cmd_emit_record)

    merge = sub.add_parser(
        "merge", help="Merge record(s) into the manifest, history, and rendered doc."
    )
    merge.add_argument("--manifest", required=True, help="Path to images.json.")
    merge.add_argument(
        "--records", required=True, help="A record JSON file or a directory of them."
    )
    merge.add_argument("--history", default=None, help="Append to this JSONL log.")
    merge.add_argument("--render", default=None, help="Render Markdown to this path.")
    merge.add_argument("--repo-url", default=DEFAULT_REPO_URL)
    merge.add_argument(
        "--generated-run-url",
        default="",
        help="Workflow run URL recorded in the rendered doc's header.",
    )
    merge.set_defaults(func=_cmd_merge)

    render = sub.add_parser("render", help="Render IMAGES.md from the manifest.")
    render.add_argument("--manifest", required=True, help="Path to images.json.")
    render.add_argument("--out", required=True, help="Output Markdown path.")
    render.add_argument("--repo-url", default=DEFAULT_REPO_URL)
    render.set_defaults(func=_cmd_render)

    return parser


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

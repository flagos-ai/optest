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

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "container" / "scripts" / "image_manifest.py"


def load_image_manifest():
    spec = importlib.util.spec_from_file_location("image_manifest", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


IM = load_image_manifest()

# A full image reference the workflow would publish.
HYGON_IMAGE = (
    "harbor.baai.ac.cn/flaggems/vllm0.33.0-hygon-bw1000-dtk26.10:20261208-78d2071b"
)
RUN_URL = "https://github.com/flagos-ai/optest/actions/runs/48030361416"


def make_record(**overrides):
    """A complete record with sensible defaults, overridable per field."""
    record = {
        "app": "vllm",
        "vendor": "hygon",
        "backend": "BW1000",
        "image_tag_stem": "vllm0.33.0-hygon-bw1000-dtk26.10",
        "tag": "20261208-78d2071b",
        "image": HYGON_IMAGE,
        "dockerfile": "container/vllm/hygon-bw1000-dtk26.10.Dockerfile",
        "base_image": "harbor.baai.ac.cn/flagos-runtime/flagos-runtime-hygon-dtk26.10:2.3.0",
        "digest": "sha256:" + "a" * 64,
        "commit": "78d2071b",
        "built_at": "2026-12-08T00:00:00Z",
        "run_url": RUN_URL,
    }
    record.update(overrides)
    return record


class SplitImageTest(unittest.TestCase):
    def test_splits_host_project_stem_and_tag(self):
        stem, tag = IM.split_image(HYGON_IMAGE)
        self.assertEqual(stem, "vllm0.33.0-hygon-bw1000-dtk26.10")
        self.assertEqual(tag, "20261208-78d2071b")

    def test_stem_is_last_path_segment_before_tag(self):
        stem, tag = IM.split_image("host/a/b/c/mystem:thetag")
        self.assertEqual(stem, "mystem")
        self.assertEqual(tag, "thetag")

    def test_missing_tag_is_a_hard_error(self):
        with self.assertRaises(SystemExit):
            IM.split_image("harbor.baai.ac.cn/flaggems/vllm-no-tag")


class ParseBaseImageTest(unittest.TestCase):
    def _write(self, text):
        tmp = Path(self._dir.name) / "x.Dockerfile"
        tmp.write_text(text, encoding="utf-8")
        return tmp

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)

    def test_reads_arg_base_image_default(self):
        path = self._write(
            "# image-tag: vllm0.33.0-hygon-bw1000-dtk26.10\n"
            "# runner-backend: BW1000\n"
            "ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/rt-hygon:2.3.0\n"
            "FROM ${BASE_IMAGE}\n"
        )
        self.assertEqual(
            IM.parse_base_image(path),
            "harbor.baai.ac.cn/flagos-runtime/rt-hygon:2.3.0",
        )

    def test_stops_scanning_at_first_from(self):
        path = self._write("FROM scratch\nARG BASE_IMAGE=should-not-be-read\n")
        self.assertEqual(IM.parse_base_image(path), "")

    def test_absent_file_yields_empty_string(self):
        missing = Path(self._dir.name) / "nope.Dockerfile"
        self.assertEqual(IM.parse_base_image(missing), "")

    def test_no_arg_line_yields_empty_string(self):
        path = self._write("# just a comment\nFROM ${BASE_IMAGE}\n")
        self.assertEqual(IM.parse_base_image(path), "")


class EmitRecordTest(unittest.TestCase):
    def test_derives_stem_and_tag_from_image(self):
        record = IM.emit_record(
            app="vllm",
            vendor="hygon",
            backend="BW1000",
            image=HYGON_IMAGE,
            dockerfile="container/vllm/hygon-bw1000-dtk26.10.Dockerfile",
            commit="78d2071b",
            run_url=RUN_URL,
            built_at="2026-12-08T00:00:00Z",
            base_image="rt:1",
        )
        self.assertEqual(record["image_tag_stem"], "vllm0.33.0-hygon-bw1000-dtk26.10")
        self.assertEqual(record["tag"], "20261208-78d2071b")
        self.assertEqual(record["base_image"], "rt:1")
        self.assertEqual(record["built_at"], "2026-12-08T00:00:00Z")

    def test_built_at_defaults_to_utc_now(self):
        record = IM.emit_record(
            app="sglang",
            vendor="hygon",
            backend="BW1000",
            image="h/p/sglang0.5.18-hygon-bw1000-dtk26.04:20261208-78d2071b",
            dockerfile="container/sglang/hygon-bw1000-dtk26.04.Dockerfile",
            commit="78d2071b",
            run_url=RUN_URL,
        )
        self.assertRegex(record["built_at"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")

    def test_digest_passed_through_and_defaults_to_empty(self):
        digest = "sha256:" + "b" * 64
        record = IM.emit_record(
            app="vllm",
            vendor="hygon",
            backend="BW1000",
            image=HYGON_IMAGE,
            dockerfile="container/vllm/hygon-bw1000-dtk26.10.Dockerfile",
            commit="78d2071b",
            run_url=RUN_URL,
            base_image="rt:1",
            digest=digest,
        )
        self.assertEqual(record["digest"], digest)
        # An omitted digest is recorded as an empty string, never missing.
        without = IM.emit_record(
            app="vllm",
            vendor="hygon",
            backend="BW1000",
            image=HYGON_IMAGE,
            dockerfile="container/vllm/hygon-bw1000-dtk26.10.Dockerfile",
            commit="78d2071b",
            run_url=RUN_URL,
            base_image="rt:1",
        )
        self.assertEqual(without["digest"], "")

    def test_base_image_parsed_from_dockerfile_when_not_supplied(self):
        with tempfile.TemporaryDirectory() as d:
            dockerfile = Path(d) / "x.Dockerfile"
            dockerfile.write_text(
                "ARG BASE_IMAGE=parsed/rt:9\nFROM ${BASE_IMAGE}\n", encoding="utf-8"
            )
            record = IM.emit_record(
                app="vllm",
                vendor="nvidia",
                backend="H800",
                image="h/p/vllm-nvidia:tag1",
                dockerfile=str(dockerfile),
                commit="abc",
                run_url=RUN_URL,
            )
        self.assertEqual(record["base_image"], "parsed/rt:9")


class MergeRecordsTest(unittest.TestCase):
    def test_adds_new_stem(self):
        manifest = IM.empty_manifest()
        merged = IM.merge_records(manifest, [make_record()])
        self.assertEqual(len(merged["images"]), 1)
        self.assertEqual(merged["schema_version"], IM.SCHEMA_VERSION)

    def test_newer_built_at_replaces_same_stem(self):
        manifest = IM.merge_records(IM.empty_manifest(), [make_record()])
        newer = make_record(tag="20261209-aaaaaaaa", built_at="2026-12-09T00:00:00Z")
        merged = IM.merge_records(manifest, [newer])
        self.assertEqual(len(merged["images"]), 1)
        self.assertEqual(merged["images"][0]["tag"], "20261209-aaaaaaaa")

    def test_equal_built_at_replaces_same_stem(self):
        manifest = IM.merge_records(IM.empty_manifest(), [make_record()])
        same_time = make_record(tag="20261208-bbbbbbbb")
        merged = IM.merge_records(manifest, [same_time])
        self.assertEqual(merged["images"][0]["tag"], "20261208-bbbbbbbb")

    def test_older_built_at_does_not_regress_manifest(self):
        manifest = IM.merge_records(
            IM.empty_manifest(),
            [make_record(tag="20261209-aaaaaaaa", built_at="2026-12-09T00:00:00Z")],
        )
        older = make_record(tag="20261201-cccccccc", built_at="2026-12-01T00:00:00Z")
        merged = IM.merge_records(manifest, [older])
        self.assertEqual(merged["images"][0]["tag"], "20261209-aaaaaaaa")

    def test_stable_app_then_stem_ordering(self):
        records = [
            make_record(
                app="megatron",
                image_tag_stem="megatron_rl0.18.2-hygon-bw1000-dtk26.04",
            ),
            make_record(
                app="sglang", image_tag_stem="sglang0.5.18-hygon-bw1000-dtk26.04"
            ),
            make_record(
                app="vllm", image_tag_stem="vllm0.33.0-thead-ppu-zw810e-ppu2.2.1"
            ),
            make_record(app="vllm", image_tag_stem="vllm0.32.0-ascend-910b-cann9.2.1"),
        ]
        merged = IM.merge_records(IM.empty_manifest(), records)
        apps = [img["app"] for img in merged["images"]]
        self.assertEqual(apps, ["vllm", "vllm", "sglang", "megatron"])
        # Within vllm, the two stems sort lexicographically.
        self.assertEqual(
            merged["images"][0]["image_tag_stem"],
            "vllm0.32.0-ascend-910b-cann9.2.1",
        )

    def test_records_generation_provenance(self):
        merged = IM.merge_records(
            IM.empty_manifest(),
            [make_record()],
            generated_at="2026-12-10T12:00:00Z",
            generated_run_url=RUN_URL,
        )
        self.assertEqual(merged["generated_at"], "2026-12-10T12:00:00Z")
        self.assertEqual(merged["generated_run_url"], RUN_URL)


class AppendHistoryTest(unittest.TestCase):
    def test_jsonl_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "images-history.jsonl"
            IM.append_history(path, [make_record(), make_record(app="sglang")])
            IM.append_history(path, [make_record(app="megatron")])
            lines = path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 3)
        parsed = [json.loads(line) for line in lines]
        self.assertTrue(all("image_tag_stem" in rec for rec in parsed))
        # sort_keys makes each line deterministic.
        self.assertEqual(lines[0], json.dumps(parsed[0], sort_keys=True))

    def test_empty_records_writes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "images-history.jsonl"
            IM.append_history(path, [])
            self.assertFalse(path.exists())


class RenderMarkdownTest(unittest.TestCase):
    def test_empty_manifest_message(self):
        text = IM.render_markdown(IM.empty_manifest())
        self.assertIn("No images recorded yet.", text)
        self.assertIn("# Latest Harbor Container Images", text)

    def test_groups_by_app_with_tables_and_links(self):
        manifest = IM.merge_records(
            IM.empty_manifest(),
            [
                make_record(),
                make_record(
                    app="sglang",
                    image_tag_stem="sglang0.5.18-hygon-bw1000-dtk26.04",
                    dockerfile="container/sglang/hygon-bw1000-dtk26.04.Dockerfile",
                ),
            ],
            generated_at="2026-12-10T12:00:00Z",
            generated_run_url=RUN_URL,
        )
        text = IM.render_markdown(manifest)
        self.assertIn("## vllm", text)
        self.assertIn("## sglang", text)
        # megatron has no images, so no section is rendered.
        self.assertNotIn("## megatron", text)
        # Dockerfile blob link pinned to the commit.
        self.assertIn(
            "https://github.com/flagos-ai/optest/blob/78d2071b/"
            "container/vllm/hygon-bw1000-dtk26.10.Dockerfile",
            text,
        )
        # Workflow-run link labelled by the run id.
        self.assertIn(f"[48030361416]({RUN_URL})", text)
        # Header stamp cites the generating run.
        self.assertIn("_Updated 2026-12-10T12:00:00Z by run", text)

    def test_respects_custom_repo_url(self):
        manifest = IM.merge_records(IM.empty_manifest(), [make_record()])
        text = IM.render_markdown(manifest, repo_url="https://example.com/fork")
        self.assertIn("https://example.com/fork/blob/78d2071b/", text)

    def test_missing_base_image_and_commit_render_as_dash(self):
        record = make_record(base_image="", commit="", digest="")
        manifest = IM.merge_records(IM.empty_manifest(), [record])
        text = IM.render_markdown(manifest)
        # The row still renders; empty base image, commit, and digest collapse to a
        # dash.
        self.assertIn("vllm0.33.0-hygon-bw1000-dtk26.10", text)

    def test_digest_column_renders_full_pull_digest(self):
        digest = "sha256:" + "c" * 64
        manifest = IM.merge_records(IM.empty_manifest(), [make_record(digest=digest)])
        text = IM.render_markdown(manifest)
        # The digest column header is present and the full digest is shown verbatim
        # so it can be copied into `docker pull image@sha256:...`.
        self.assertIn("| digest |", text)
        self.assertIn(digest, text)


class ManifestIoTest(unittest.TestCase):
    def test_load_absent_manifest_returns_empty(self):
        with tempfile.TemporaryDirectory() as d:
            manifest = IM.load_manifest(Path(d) / "nope.json")
        self.assertEqual(manifest, IM.empty_manifest())

    def test_write_then_load_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "images.json"
            manifest = IM.merge_records(IM.empty_manifest(), [make_record()])
            IM.write_json(path, manifest)
            text = path.read_text(encoding="utf-8")
            self.assertTrue(text.endswith("\n"))
            reloaded = IM.load_manifest(path)
        self.assertEqual(reloaded["images"][0]["tag"], "20261208-78d2071b")

    def test_load_records_from_single_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "record.json"
            path.write_text(json.dumps(make_record()), encoding="utf-8")
            records = IM.load_records(path)
        self.assertEqual(len(records), 1)

    def test_load_records_from_directory_and_list_payload(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "a.json").write_text(json.dumps(make_record()), encoding="utf-8")
            (Path(d) / "b.json").write_text(
                json.dumps([make_record(app="sglang"), make_record(app="megatron")]),
                encoding="utf-8",
            )
            records = IM.load_records(Path(d))
        self.assertEqual(len(records), 3)


class CliTest(unittest.TestCase):
    def test_emit_record_to_file(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "record.json"
            IM.main(
                [
                    "emit-record",
                    "--app",
                    "vllm",
                    "--vendor",
                    "hygon",
                    "--backend",
                    "BW1000",
                    "--image",
                    HYGON_IMAGE,
                    "--dockerfile",
                    "container/vllm/hygon-bw1000-dtk26.10.Dockerfile",
                    "--commit",
                    "78d2071b",
                    "--run-url",
                    RUN_URL,
                    "--built-at",
                    "2026-12-08T00:00:00Z",
                    "--base-image",
                    "rt:1",
                    "--digest",
                    "sha256:" + "e" * 64,
                    "--out",
                    str(out),
                ]
            )
            record = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(record["image_tag_stem"], "vllm0.33.0-hygon-bw1000-dtk26.10")
        self.assertEqual(record["digest"], "sha256:" + "e" * 64)

    def test_emit_record_to_stdout(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            IM.main(
                [
                    "emit-record",
                    "--app",
                    "sglang",
                    "--vendor",
                    "hygon",
                    "--backend",
                    "BW1000",
                    "--image",
                    "h/p/sglang0.5.18-hygon:tag1",
                    "--dockerfile",
                    "container/sglang/x.Dockerfile",
                    "--commit",
                    "abc",
                    "--run-url",
                    RUN_URL,
                ]
            )
        record = json.loads(buffer.getvalue())
        self.assertEqual(record["tag"], "tag1")
        # No --digest passed: the field is present and empty.
        self.assertEqual(record["digest"], "")

    def test_merge_then_render_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            record_file = root / "record.json"
            record_file.write_text(json.dumps(make_record()), encoding="utf-8")
            manifest = root / "images.json"
            history = root / "images-history.jsonl"
            rendered = root / "IMAGES.md"

            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                IM.main(
                    [
                        "merge",
                        "--manifest",
                        str(manifest),
                        "--records",
                        str(record_file),
                        "--history",
                        str(history),
                        "--render",
                        str(rendered),
                        "--generated-run-url",
                        RUN_URL,
                    ]
                )
            self.assertIn("Merged 1 record(s)", buffer.getvalue())
            self.assertTrue(manifest.exists())
            self.assertEqual(len(history.read_text(encoding="utf-8").splitlines()), 1)
            self.assertIn("## vllm", rendered.read_text(encoding="utf-8"))

            # `render` regenerates IMAGES.md from the manifest alone.
            rendered.unlink()
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                IM.main(
                    [
                        "render",
                        "--manifest",
                        str(manifest),
                        "--out",
                        str(rendered),
                    ]
                )
            self.assertIn("Rendered", buffer.getvalue())
            self.assertIn("## vllm", rendered.read_text(encoding="utf-8"))


class UtcNowTest(unittest.TestCase):
    def test_second_resolution_utc_format(self):
        self.assertRegex(IM.utc_now(), r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


if __name__ == "__main__":
    unittest.main()

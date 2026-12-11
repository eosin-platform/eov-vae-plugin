#!/usr/bin/env python3
"""Tests of the release tooling (release.py, eov_ref.py):

python3 -m unittest discover -s scripts -p 'test_*.py' -v
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import shutil
import tempfile
import tomllib
import unittest
from pathlib import Path

import eov_ref
import release
from release import PLATFORMS, ReleaseError, artifact_name

ROOT = Path(__file__).resolve().parents[1]


def manifest(name: str) -> dict:
    with (ROOT / name).open("rb") as file:
        return tomllib.load(file)


VERSION = manifest("Cargo.toml")["package"]["version"]
ENVIRONMENT = manifest("plugin.toml")["environment"]["version"]
SOURCE = release.Source(
    commit="1" * 40,
    eov_ref="v1.1.1",
    eov_commit="2" * 40,
    plugin_api_tree="3" * 40,
)


def quietly(function, *args):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
        io.StringIO()
    ):
        return function(*args)


class SourceTests(unittest.TestCase):
    def copy_sources(self, directory: Path) -> Path:
        for name in ("Cargo.toml", "plugin.toml"):
            shutil.copy2(ROOT / name, directory / name)
        return directory

    def edit(self, path: Path, old: str, new: str) -> None:
        text = path.read_text(encoding="utf-8")
        self.assertIn(old, text)
        path.write_text(text.replace(old, new, 1), encoding="utf-8")

    def test_the_sources_agree_on_their_version(self) -> None:
        plugin = release.validate_source(ROOT, VERSION)
        self.assertEqual(plugin["id"], "eovae")
        self.assertEqual(plugin["repository"], release.REPOSITORY_URL)

    def test_another_version_is_refused(self) -> None:
        with self.assertRaisesRegex(ReleaseError, "versions disagree"):
            release.validate_source(ROOT, "999.0.0")
        with self.assertRaisesRegex(ReleaseError, "SemVer"):
            release.validate_source(ROOT, "v" + VERSION)

    def test_manifests_unfit_for_release_are_refused(self) -> None:
        cases = [
            ("plugin.toml", 'id = "eovae"', 'id = "other"', "id"),
            (
                "plugin.toml",
                f'repository = "{release.REPOSITORY_URL}"',
                'repository = "https://github.com/eosin-platform/eov"',
                "repository",
            ),
            (
                "Cargo.toml",
                f'repository = "{release.REPOSITORY_URL}"',
                'repository = "https://github.com/eosin-platform/eov"',
                "repository",
            ),
            (
                "plugin.toml",
                f'version = "{ENVIRONMENT}"',
                'version = ">=1.0.0"',
                "upper bound",
            ),
            ("plugin.toml", "Research use only", "Use it", "research use only"),
            ("plugin.toml", 'api = ">=1.0, <2"', 'api = ""', "api"),
            (
                "plugin.toml",
                'api = ">=1.0, <2"',
                'api = ">=1.0, <2"\nentry_ui = "ui/x.slint"',
                "before plugin API 1.0",
            ),
        ]
        for name, old, new, message in cases:
            with self.subTest(message), tempfile.TemporaryDirectory() as directory:
                root = self.copy_sources(Path(directory))
                self.edit(root / name, old, new)
                with self.assertRaisesRegex(ReleaseError, message):
                    release.validate_source(root, VERSION)

    def test_bounded_requirements(self) -> None:
        for requirement in (
            ">=1.0.0, <2.0.0",
            "^1",
            "~1.2",
            "=1.0.0",
            "1.2.3",
            "1.*",
            "<2",
        ):
            self.assertTrue(release.is_bounded(requirement), requirement)
        for requirement in (">=1.0.0", ">1", "*", ""):
            self.assertFalse(release.is_bounded(requirement), requirement)


class ManifestTests(unittest.TestCase):
    def write_artifacts(
        self, directory: Path, version: str = VERSION
    ) -> dict[str, bytes]:
        """Packages and sidecars laid out as actions/download-artifact does:
        one folder per artifact."""
        contents = {}
        for _, platform in PLATFORMS:
            name = artifact_name(version, platform)
            data = f"package for {platform}".encode()
            folder = directory / name
            folder.mkdir(parents=True)
            (folder / name).write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()
            (folder / f"{name}.sha256").write_text(
                f"{digest}  {name}\n", encoding="ascii"
            )
            contents[name] = data
        return contents

    def run_manifest(self, directory: Path) -> int:
        return quietly(
            release.main,
            [
                "manifest",
                "--root",
                str(ROOT),
                "--version",
                VERSION,
                "--artifacts-dir",
                str(directory / "artifacts"),
                "--staging-dir",
                str(directory / "release-files"),
                "--output",
                str(directory / "release-files" / "release.toml"),
                "--source-commit",
                SOURCE.commit,
                "--eov-ref",
                SOURCE.eov_ref,
                "--eov-commit",
                SOURCE.eov_commit,
                "--plugin-api-tree",
                SOURCE.plugin_api_tree,
            ],
        )

    def test_release_toml_pins_every_package(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            contents = self.write_artifacts(directory / "artifacts")
            self.assertEqual(self.run_manifest(directory), 0)
            staged = sorted(
                path.name for path in (directory / "release-files").iterdir()
            )
            expected = sorted(
                [*contents, *(f"{name}.sha256" for name in contents), "release.toml"]
            )
            self.assertEqual(staged, expected)
            with (directory / "release-files" / "release.toml").open("rb") as file:
                data = tomllib.load(file)
            self.assertEqual(data["manifest"]["schema"], 1)
            self.assertEqual(data["manifest"]["kind"], "plugin")
            self.assertEqual(data["plugin"]["id"], "eovae")
            self.assertEqual(data["plugin"]["environment"], ENVIRONMENT)
            self.assertEqual(release.validate_source_table(data["source"]), SOURCE)
            for section, platform in PLATFORMS:
                name = artifact_name(VERSION, platform)
                entry = release.nested(data, section)
                self.assertEqual(
                    entry["sha256"], hashlib.sha256(contents[name]).hexdigest()
                )
                self.assertEqual(
                    entry["url"],
                    f"https://github.com/eosin-platform/eov-vae-plugin/releases/download/v{VERSION}/{name}",
                )
                self.assertEqual(entry["version"], VERSION)
                self.assertEqual(entry["environment"], ENVIRONMENT)
            plugin = release.validate_source(ROOT, VERSION)
            release.check_manifest(data, plugin, VERSION, SOURCE)
            # eov's release refuses a release.toml without [source] or with
            # another one than the build.
            text = (directory / "release-files" / "release.toml").read_text(
                encoding="utf-8"
            )
            for old, new, message in (
                ("[source]", "[origin]", "no \\[source\\]"),
                ("3" * 40, "4" * 40, "does not match the build"),
                ("1" * 40, "short", "not a full git object id"),
            ):
                with self.subTest(message), self.assertRaisesRegex(
                    ReleaseError, message
                ):
                    release.check_manifest(
                        tomllib.loads(text.replace(old, new)), plugin, VERSION, SOURCE
                    )

    def test_unexpected_missing_or_mismatched_artifacts_are_refused(self) -> None:
        def unexpected(artifacts: Path) -> None:
            (artifacts / "eovae-v0.0.1-linux-x86_64.eop").write_bytes(b"old")

        def missing_package(artifacts: Path) -> None:
            name = artifact_name(VERSION, "windows-arm64")
            (artifacts / name / name).unlink()

        def missing_checksum(artifacts: Path) -> None:
            name = artifact_name(VERSION, "macos-x86_64")
            (artifacts / name / f"{name}.sha256").unlink()

        def wrong_checksum(artifacts: Path) -> None:
            name = artifact_name(VERSION, "linux-arm64")
            (artifacts / name / f"{name}.sha256").write_text(f"{'0' * 64}  {name}\n")

        def duplicate(artifacts: Path) -> None:
            name = artifact_name(VERSION, "linux-arm64")
            (artifacts / "copy").mkdir()
            shutil.copy2(artifacts / name / name, artifacts / "copy" / name)

        for change in (
            unexpected,
            missing_package,
            missing_checksum,
            wrong_checksum,
            duplicate,
        ):
            with self.subTest(
                change.__name__
            ), tempfile.TemporaryDirectory() as directory:
                directory = Path(directory)
                self.write_artifacts(directory / "artifacts")
                change(directory / "artifacts")
                self.assertEqual(self.run_manifest(directory), 1)
                self.assertFalse(
                    (directory / "release-files" / "release.toml").exists()
                )

    def test_a_manifest_for_another_release_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            self.write_artifacts(directory / "artifacts")
            self.assertEqual(self.run_manifest(directory), 0)
            path = directory / "release-files" / "release.toml"
            plugin = release.validate_source(ROOT, VERSION)
            for old, new in (
                ("/releases/download/", "/releases/latest/download/"),
                ('kind = "plugin"', 'kind = "eov"'),
                (f'environment = "{ENVIRONMENT}"', 'environment = ">=1.0.0"'),
            ):
                with self.subTest(new):
                    data = tomllib.loads(
                        path.read_text(encoding="utf-8").replace(old, new, 1)
                    )
                    with self.assertRaises(ReleaseError):
                        release.check_manifest(data, plugin, VERSION)


class EovRefTests(unittest.TestCase):
    def test_the_pinned_eov_release_is_the_default(self) -> None:
        pinned = manifest("Cargo.toml")["package"]["metadata"]["eov"]["ref"]
        self.assertEqual(eov_ref.resolve(ROOT, None), pinned)
        self.assertEqual(eov_ref.resolve(ROOT, ""), pinned)

    def test_releases_build_against_an_exact_eov(self) -> None:
        pinned = manifest("Cargo.toml")["package"]["metadata"]["eov"]["ref"]
        self.assertEqual(eov_ref.release_ref(ROOT), pinned)
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            for ref, accepted in (
                ("v1.1.1", True),
                ("v1.2.0-rc.1", True),
                ("0" * 40, True),
                ("master", False),
                ("1.1.1", False),
                ("0" * 12, False),
            ):
                (directory / "Cargo.toml").write_text(
                    f'[package]\nname = "x"\n\n[package.metadata.eov]\nref = "{ref}"\n'
                )
                with self.subTest(ref):
                    if accepted:
                        self.assertEqual(eov_ref.release_ref(directory), ref)
                    else:
                        with self.assertRaisesRegex(eov_ref.RefError, "exact eov"):
                            eov_ref.release_ref(directory)

    def test_overrides_are_validated(self) -> None:
        self.assertEqual(eov_ref.resolve(ROOT, " v1.2.3 "), "v1.2.3")
        self.assertEqual(eov_ref.resolve(ROOT, "0" * 40), "0" * 40)
        for bad in ("$(id)", "a b", "../x", "-x", "main.lock", "x/"):
            with self.subTest(bad), self.assertRaises(eov_ref.RefError):
                eov_ref.resolve(ROOT, bad)


if __name__ == "__main__":
    unittest.main()

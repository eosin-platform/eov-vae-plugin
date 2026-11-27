#!/usr/bin/env python3
"""Tests of the packaging script (package_eop.py), on this plugin's own
manifest, sidebar and catalogs with a stand-in library:

    python3 -m unittest discover -s scripts -p 'test_*.py' -v
"""

from __future__ import annotations

import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "package_eop.py"
ZSTD_MAGIC = bytes([0x28, 0xB5, 0x2F, 0xFD])


def package(*args: str, epoch: str = "0") -> subprocess.CompletedProcess:
    environment = {**os.environ, "SOURCE_DATE_EPOCH": epoch}
    environment.pop("EOVAE_ORT_DIR", None)
    environment.pop("EOVAE_ORT_ARCHIVE", None)
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        env=environment,
        check=False,
    )


def zstd_available() -> bool:
    try:
        from compression import zstd  # noqa: F401
        return True
    except ImportError:
        pass
    try:
        import zstandard  # noqa: F401
        return True
    except ImportError:
        pass
    from shutil import which

    return which("zstd") is not None


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.scratch = Path(self.directory.name)

    def tearDown(self) -> None:
        self.directory.cleanup()

    def library(self, name: str) -> Path:
        path = self.scratch / name
        path.write_bytes(b"\x7fELF stand-in")
        return path

    def test_packages_the_manifest_library_sidebar_and_catalogs(self) -> None:
        output = self.scratch / "eovae.eop"
        result = package(
            "--library", str(self.library("libeovae.so")), "--output", str(output),
            "--platform", "linux-x64", "--no-ort",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        with tarfile.open(output) as archive:
            members = {member.name: member for member in archive.getmembers()}
        self.assertIn("plugin.toml", members)
        self.assertIn("libeovae.so", members)
        self.assertIn("ui/eovae-sidebar.slint", members)
        catalogs = sorted(ROOT.glob("translations/*/LC_MESSAGES/eovae.po"))
        self.assertTrue(catalogs, "the plugin has catalogs")
        for catalog in catalogs:
            self.assertIn(catalog.relative_to(ROOT).as_posix(), members)
        self.assertFalse([name for name in members if name.endswith(".pot")])
        self.assertFalse([name for name in members if name.startswith("onnxruntime/")])
        self.assertEqual(members["libeovae.so"].mode, 0o755)
        self.assertEqual(members["plugin.toml"].mode, 0o644)
        self.assertTrue(all(m.isfile() and m.uid == 0 and m.mtime == 0 for m in members.values()))

    def test_packages_are_reproducible(self) -> None:
        library = self.library("libeovae.so")
        outputs = [self.scratch / "a.eop", self.scratch / "b.eop"]
        for output in outputs:
            result = package(
                "--library", str(library), "--output", str(output),
                "--platform", "linux-x64", "--no-ort", epoch="1700000000",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(outputs[0].read_bytes(), outputs[1].read_bytes())

    def test_the_library_is_named_for_its_platform(self) -> None:
        for platform, good, bad in (
            ("linux-aarch64", "libeovae.so", "eovae.so"),
            ("osx-arm64", "libeovae.dylib", "libeovae.so"),
            ("osx-x64", "libeovae.dylib", "eovae.dll"),
            ("win-x64", "eovae.dll", "libeovae.dll"),
            ("win-arm64", "eovae.dll", "libeovae.so"),
        ):
            with self.subTest(platform):
                output = self.scratch / f"{platform}.eop"
                common = ["--output", str(output), "--platform", platform, "--no-ort"]
                refused = package("--library", str(self.library(bad)), *common)
                self.assertNotEqual(refused.returncode, 0)
                self.assertIn(good, refused.stderr)
                accepted = package("--library", str(self.library(good)), *common)
                self.assertEqual(accepted.returncode, 0, accepted.stderr)

    def test_a_runtime_folder_contributes_only_what_the_runtime_needs(self) -> None:
        runtime = self.scratch / "onnxruntime-linux-x64-1.28.3"
        lib = runtime / "lib"
        lib.mkdir(parents=True)
        (lib / "libonnxruntime.so.1.28.3").write_bytes(b"runtime")
        os.symlink("libonnxruntime.so.1.28.3", lib / "libonnxruntime.so.1")
        os.symlink("libonnxruntime.so.1", lib / "libonnxruntime.so")
        (lib / "libonnxruntime_providers_shared.so").write_bytes(b"bridge")
        (lib / "libonnxruntime_providers_tensorrt.so").write_bytes(b"not wanted")
        (runtime / "LICENSE").write_text("licence", encoding="utf-8")
        (runtime / "ThirdPartyNotices.txt").write_text("notices", encoding="utf-8")
        output = self.scratch / "eovae.eop"
        result = package(
            "--library", str(self.library("libeovae.so")), "--output", str(output),
            "--platform", "linux-x64", "--ort-dir", str(runtime),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        with tarfile.open(output) as archive:
            bundled = sorted(n for n in archive.getnames() if n.startswith("onnxruntime/"))
            runtime_bytes = archive.extractfile("onnxruntime/libonnxruntime.so.1").read()
        self.assertEqual(
            bundled,
            [
                "onnxruntime/LICENSE",
                "onnxruntime/ThirdPartyNotices.txt",
                "onnxruntime/libonnxruntime.so.1",
                "onnxruntime/libonnxruntime_providers_shared.so",
            ],
        )
        self.assertEqual(runtime_bytes, b"runtime")

    @unittest.skipUnless(zstd_available(), "no zstd implementation")
    def test_zstd_packages(self) -> None:
        output = self.scratch / "eovae.eop"
        result = package(
            "--library", str(self.library("libeovae.so")), "--output", str(output),
            "--platform", "linux-x64", "--no-ort", "--zstd",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(output.read_bytes()[:4], ZSTD_MAGIC)


if __name__ == "__main__":
    unittest.main()

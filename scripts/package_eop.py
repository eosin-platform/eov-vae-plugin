#!/usr/bin/env python3
"""Package eovae as an eov plugin package (.eop).

An .eop is a tar archive, plain or compressed with zstd (``--zstd``); eov
1.0 reads both and detects the compression from the content:

    plugin.toml
    libeovae.so | libeovae.dylib | eovae.dll
    ui/...                          sidebar and icons
    translations/<tag>/LC_MESSAGES/*.po
                                    the catalogs ([i18n] in plugin.toml),
                                    not the template (.pot); none is fine

Inference (tract) is compiled into the library: a package carries no
runtime. CUDA and cuDNN are never packaged (gigabytes, and licensed
separately); eovae finds them on the system when CUDA is selected (see the
README).

The archive is reproducible: sorted entries, fixed timestamps
(``SOURCE_DATE_EPOCH``, default 0) and no owner names (with ``--zstd``, for
a given zstd implementation and level).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import tarfile

PLUGIN_ROOT = pathlib.Path(__file__).resolve().parent.parent


def host_platform() -> str:
    machine = platform.machine().lower()
    arch = "arm64" if machine in ("arm64", "aarch64") else "x64"
    if sys.platform.startswith("linux"):
        return "linux-aarch64" if arch == "arm64" else "linux-x64"
    if sys.platform == "darwin":
        return f"osx-{arch}"
    if sys.platform.startswith("win"):
        return f"win-{arch}"
    raise SystemExit(f"unsupported platform {sys.platform}/{machine}")


def plugin_id() -> str:
    text = (PLUGIN_ROOT / "plugin.toml").read_text(encoding="utf-8")
    try:
        import tomllib

        return tomllib.loads(text)["id"]
    except ModuleNotFoundError:  # Python < 3.11
        match = re.search(r'^id\s*=\s*"([^"]+)"', text, re.MULTILINE)
        if not match:
            raise SystemExit("plugin.toml has no id")
        return match.group(1)


def catalogs_dir() -> pathlib.Path | None:
    """The folder of the plugin's translations (``[i18n]`` in plugin.toml,
    ``translations`` by default); ``None`` when the plugin declares none."""
    text = (PLUGIN_ROOT / "plugin.toml").read_text(encoding="utf-8")
    try:
        import tomllib

        i18n = tomllib.loads(text).get("i18n")
        if i18n is None:
            return None
        folder = i18n.get("catalogs", "translations")
    except ModuleNotFoundError:  # Python < 3.11
        section = re.search(
            r"^\[i18n\][ \t]*$(.*?)(?=^\[|\Z)", text, re.MULTILINE | re.DOTALL
        )
        if section is None:
            return None
        match = re.search(r'^catalogs\s*=\s*"([^"]+)"', section.group(1), re.MULTILINE)
        folder = match.group(1) if match else "translations"
    path = (PLUGIN_ROOT / folder).resolve()
    if path != PLUGIN_ROOT and PLUGIN_ROOT not in path.parents:
        raise SystemExit(f"[i18n] catalogs must stay inside the plugin, got {folder}")
    return path


def catalog_files() -> dict[str, pathlib.Path]:
    """The catalogs to package (``<catalogs>/<tag>/LC_MESSAGES/*.po``), by
    their path in the package. The template (``.pot``) stays behind; a
    plugin without catalogs yet packages none."""
    folder = catalogs_dir()
    if folder is None or not folder.is_dir():
        return {}
    return {
        path.relative_to(PLUGIN_ROOT).as_posix(): path
        for path in sorted(folder.glob("*/LC_MESSAGES/*.po"))
        if path.is_file()
    }


def library_name(plugin: str, target: str) -> str:
    if target.startswith("win"):
        return f"{plugin}.dll"
    if target.startswith("osx"):
        return f"lib{plugin}.dylib"
    return f"lib{plugin}.so"


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def add_file(
    archive: tarfile.TarFile, name: str, source: pathlib.Path, mtime: int
) -> None:
    data = source.read_bytes()
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mtime = mtime
    info.mode = (
        0o755
        if source.suffix in (".so", ".dylib", ".dll") or ".so." in source.name
        else 0o644
    )
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    archive.addfile(info, io.BytesIO(data))


def zstd_compress(source: pathlib.Path, target: pathlib.Path, level: int) -> str:
    """Compresses ``source`` into ``target`` as one zstd frame; returns the
    implementation used."""
    try:
        from compression import zstd  # Python 3.14+

        target.write_bytes(zstd.compress(source.read_bytes(), level=level))
        return "Python compression.zstd"
    except ImportError:
        pass
    try:
        import zstandard

        target.write_bytes(
            zstandard.ZstdCompressor(level=level).compress(source.read_bytes())
        )
        return f"zstandard {zstandard.__version__}"
    except ImportError:
        pass
    tool = shutil.which("zstd")
    if tool is None:
        raise SystemExit(
            "--zstd needs Python 3.14+, the zstandard module or the zstd command"
        )
    subprocess.run(
        [
            tool,
            "-q",
            "-f",
            "-T1",
            "--no-progress",
            f"-{level}",
            "-o",
            str(target),
            str(source),
        ],
        check=True,
    )
    return "zstd command"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--library", required=True, type=pathlib.Path, help="the built plugin library"
    )
    parser.add_argument(
        "--output", required=True, type=pathlib.Path, help="the .eop to write"
    )
    parser.add_argument(
        "--platform",
        default=None,
        help="linux-x64, linux-aarch64, osx-arm64, osx-x64, win-x64 or win-arm64 "
        "(default: this machine)",
    )
    parser.add_argument(
        "--zstd",
        action="store_true",
        help="compress the package with zstd (eov 1.0 reads plain and zstd packages)",
    )
    parser.add_argument(
        "--zstd-level",
        type=int,
        default=19,
        choices=range(1, 20),
        metavar="1-19",
        help="zstd level for --zstd (default 19)",
    )
    # Accepted for older callers (eov's scripts/run-with-plugins.sh). eovae
    # bundled ONNX Runtime until it moved to tract; the runtime options are
    # ignored now.
    parser.add_argument("--plugin-root", type=pathlib.Path, help=argparse.SUPPRESS)
    parser.add_argument("--native-lib-dir", type=pathlib.Path, help=argparse.SUPPRESS)
    parser.add_argument("--no-ort", action="store_true", help=argparse.SUPPRESS)
    for legacy in ("--ort-dir", "--ort-archive", "--ort-flavor"):
        parser.add_argument(legacy, help=argparse.SUPPRESS)
    parser.add_argument("--fetch-ort", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.plugin_root and args.plugin_root.resolve() != PLUGIN_ROOT:
        raise SystemExit(f"--plugin-root must be {PLUGIN_ROOT}")
    if args.fetch_ort or args.ort_dir or args.ort_archive:
        print(
            "note: eovae runs on tract, built into the plugin; "
            "no ONNX Runtime is packaged",
            file=sys.stderr,
        )

    target = args.platform or host_platform()
    plugin = plugin_id()
    expected_library = library_name(plugin, target)
    if args.library.name != expected_library:
        raise SystemExit(
            f"the library must be named {expected_library} for {target}, got {args.library.name}"
        )
    if not args.library.is_file():
        raise SystemExit(f"missing plugin library: {args.library}")

    entries: dict[str, pathlib.Path] = {
        "plugin.toml": PLUGIN_ROOT / "plugin.toml",
        expected_library: args.library,
    }
    for path in sorted((PLUGIN_ROOT / "ui").rglob("*")):
        if path.is_file() and path.suffix in (".slint", ".svg", ".png"):
            entries[path.relative_to(PLUGIN_ROOT).as_posix()] = path
    entries.update(catalog_files())

    mtime = int(os.environ.get("SOURCE_DATE_EPOCH", "0"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(args.output.suffix + ".part")
    sizes = []
    with tarfile.open(partial, "w", format=tarfile.PAX_FORMAT) as out:
        for name in sorted(entries):
            add_file(out, name, entries[name], mtime)
            sizes.append((name, entries[name].stat().st_size))
    compressor = None
    if args.zstd:
        compressed = args.output.with_suffix(args.output.suffix + ".zst.part")
        compressor = zstd_compress(partial, compressed, args.zstd_level)
        partial.unlink()
        partial = compressed
    partial.replace(args.output)

    for name, size in sizes:
        print(f"{size:>12,}  {name}")
    total = sum(size for _, size in sizes)
    print(f"{total:>12,}  total")
    packed = args.output.stat().st_size
    how = f"zstd -{args.zstd_level} ({compressor})" if compressor else "tar"
    print(f"{packed:>12,}  {how} -> {args.output} (sha256 {sha256(args.output)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Fetch the ONNX Runtime that eovae's packages bundle, for tests.

Downloads the release scripts/package_eop.py pins for a platform, checks its
SHA-256, extracts it into an empty folder and prints the path of the runtime
library, for EOVAE_ORT_LIB:

    export EOVAE_ORT_LIB="$(python3 scripts/fetch_onnxruntime.py --dest /tmp/ort)"
    cargo test --release batch_runs_with_onnx_runtime -- --ignored

Microsoft no longer builds ONNX Runtime for Intel Macs, so there is none for
osx-x64.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import package_eop  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--platform",
        default=None,
        help="as for package_eop.py (default: this machine)",
    )
    parser.add_argument(
        "--ort-flavor", default="cpu", choices=["cpu", "cuda12", "cuda13"]
    )
    parser.add_argument(
        "--dest", required=True, type=pathlib.Path, help="a new or empty folder"
    )
    parser.add_argument(
        "--cache-dir",
        type=pathlib.Path,
        default=pathlib.Path(tempfile.gettempdir()) / "eovae-packaging",
        help="where downloads are kept (the same default as package_eop.py)",
    )
    args = parser.parse_args(argv)
    target = args.platform or package_eop.host_platform()
    archive = package_eop.fetch_archive(target, args.ort_flavor, None, args.cache_dir)
    args.dest.mkdir(parents=True, exist_ok=True)
    if any(args.dest.iterdir()):
        raise SystemExit(f"{args.dest} is not empty")
    root = package_eop.extract(archive, args.dest)
    files = package_eop.runtime_files(root / "lib", target, args.ort_flavor)
    runtime = [source for name, source in files.items() if "providers" not in name]
    if len(runtime) != 1:
        raise SystemExit(f"expected one runtime library in {root / 'lib'}, got {runtime}")
    print(runtime[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Release tooling for eovae, in the schema eov's installer reads.

    python3 scripts/release.py validate-source --version 1.1.1
    python3 scripts/release.py manifest --version 1.1.1 \\
        --artifacts-dir artifacts --staging-dir release-files \\
        --output release-files/release.toml
    python3 scripts/release.py verify-assets --version 1.1.1 \\
        --manifest release-files/release.toml

`validate-source` checks that Cargo.toml and plugin.toml agree on the
version and that the manifest is fit to release: the plugin id, this
repository, a bounded eov requirement, the plugin-API requirement and the
research-use notice. `manifest` stages the six platform packages
(eovae-v<version>-<platform>.eop, each with its .sha256 sidecar) and writes
release.toml: schema 1, a [plugin] table, a [source] table with what the
release was built from (`--source-commit`, `--eov-ref`, `--eov-commit`,
`--plugin-api-tree`), and one [platform.<os>.<arch>] table per package with
its version, SHA-256, immutable download URL and eov requirement. eov's
release checks [source] before its catalog takes a release.
`verify-assets` downloads the published packages and checks them against
release.toml.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
import tomllib
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLUGIN_ID = "eovae"
REPOSITORY = "eosin-platform/eov-vae-plugin"
REPOSITORY_URL = f"https://github.com/{REPOSITORY}"
# The [platform.<os>.<arch>] sections of release.toml and the platform part
# of the package names.
PLATFORMS = (
    ("platform.linux.x86_64", "linux-x86_64"),
    ("platform.linux.arm64", "linux-arm64"),
    ("platform.macos.arm64", "macos-arm64"),
    # No Intel macOS builds since 1.1.3 (eosin-platform/eov#15).
    ("platform.windows.x86_64", "windows-x86_64"),
    ("platform.windows.arm64", "windows-arm64"),
)
# Keys of manifests from before plugin API 1.0, which eov 1.x ignores.
LEGACY_KEYS = ("entry_ui", "entry_component", "toolbar_buttons")
SEMVER_RE = re.compile(
    r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    r"(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$"
)
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
GIT_OBJECT_RE = re.compile(r"^[0-9a-f]{40}$")
EOV_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,99}$")


class ReleaseError(Exception):
    pass


@dataclass(frozen=True)
class Source:
    """What a release was built from: the [source] table of release.toml.
    eov's release requires `commit` to be the commit its plugins/<id>
    gitlink pins and `plugin_api_tree` to be its own plugin_api tree."""

    commit: str
    eov_ref: str
    eov_commit: str
    plugin_api_tree: str


def validate_source_table(value: object) -> Source:
    if not isinstance(value, dict):
        raise ReleaseError("release.toml has no [source]")
    fields = (value.get(key) for key in ("commit", "eov_ref", "eov_commit", "plugin_api_tree"))
    source = Source(*(field if isinstance(field, str) else "" for field in fields))
    for name in ("commit", "eov_commit", "plugin_api_tree"):
        if GIT_OBJECT_RE.fullmatch(getattr(source, name)) is None:
            raise ReleaseError(f"[source] {name} is not a full git object id")
    if EOV_REF_RE.fullmatch(source.eov_ref) is None or ".." in source.eov_ref:
        raise ReleaseError(f"[source] eov_ref is not a valid ref: {source.eov_ref!r}")
    return source


def validate_version(version: str) -> str:
    if SEMVER_RE.fullmatch(version) is None:
        raise ReleaseError(f"version must be valid SemVer: {version!r}")
    return version


def artifact_name(version: str, platform: str) -> str:
    return f"{PLUGIN_ID}-v{version}-{platform}.eop"


def release_url(version: str, name: str) -> str:
    return f"{REPOSITORY_URL}/releases/download/v{version}/{name}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_toml(path: Path) -> dict:
    try:
        with path.open("rb") as file:
            return tomllib.load(file)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ReleaseError(f"cannot read {path}: {error}") from error


def nested(data: dict, dotted: str) -> dict:
    value: object = data
    for part in dotted.split("."):
        value = value.get(part) if isinstance(value, dict) else None
    if not isinstance(value, dict):
        raise ReleaseError(f"release.toml has no [{dotted}]")
    return value


def is_bounded(requirement: str) -> bool:
    """Whether a SemVer requirement has an upper bound; eov refuses official
    plugins whose requirement has none."""
    for comparator in (part.strip() for part in requirement.split(",")):
        if comparator in ("", "*", "x", "X"):
            continue
        # A bare version, as in Cargo, means ^version.
        if comparator.startswith(("<", "=", "^", "~")) or comparator[:1].isdigit():
            return True
    return False


def validate_source(root: Path, version: str) -> dict:
    """Checks the sources against a release of `version`; returns
    plugin.toml."""
    validate_version(version)
    package = read_toml(root / "Cargo.toml").get("package")
    package = package if isinstance(package, dict) else {}
    plugin = read_toml(root / "plugin.toml")
    if package.get("version") != version or plugin.get("version") != version:
        raise ReleaseError(
            f"versions disagree with {version}: Cargo.toml {package.get('version')!r}, "
            f"plugin.toml {plugin.get('version')!r}"
        )
    if plugin.get("id") != PLUGIN_ID:
        raise ReleaseError(f"plugin.toml id is {plugin.get('id')!r}, not {PLUGIN_ID!r}")
    for name, value in (
        ("Cargo.toml", package.get("repository")),
        ("plugin.toml", plugin.get("repository")),
    ):
        if value != REPOSITORY_URL:
            raise ReleaseError(f"{name} repository is {value!r}, not {REPOSITORY_URL}")
    for key in ("name", "description", "api"):
        if not isinstance(plugin.get(key), str) or not plugin[key].strip():
            raise ReleaseError(f"plugin.toml has no {key}")
    legacy = [key for key in LEGACY_KEYS if key in plugin]
    if legacy:
        raise ReleaseError(
            f"plugin.toml still has keys from before plugin API 1.0: {', '.join(legacy)}"
        )
    environment = plugin.get("environment")
    requirement = environment.get("version") if isinstance(environment, dict) else None
    if not isinstance(requirement, str) or not is_bounded(requirement):
        raise ReleaseError(
            'plugin.toml needs an [environment] version with an upper bound, e.g. ">=1.0.0, <2.0.0"'
        )
    if "research use only" not in plugin["description"].lower():
        raise ReleaseError("plugin.toml's description must say research use only")
    return plugin


def stage_artifacts(artifacts_dir: Path, staging_dir: Path, version: str) -> dict[str, Path]:
    """Copies the six packages and their .sha256 sidecars from the build
    artifacts (in any folder layout) into `staging_dir`; returns the staged
    packages by name. Anything unexpected, missing or inconsistent is an
    error."""
    if not artifacts_dir.is_dir():
        raise ReleaseError(f"artifact directory does not exist: {artifacts_dir}")
    expected = {artifact_name(version, platform) for _, platform in PLATFORMS}
    packages: dict[str, Path] = {}
    sidecars: dict[str, Path] = {}
    for path in sorted(artifacts_dir.rglob("*")):
        if not path.is_file():
            continue
        name = path.name.removesuffix(".sha256")
        found = sidecars if path.name.endswith(".sha256") else packages
        if name not in expected:
            raise ReleaseError(f"unexpected release artifact: {path}")
        if name in found:
            raise ReleaseError(f"duplicate release artifact: {path}")
        found[name] = path
    for kind, found, suffix in (("packages", packages, ""), ("checksums", sidecars, ".sha256")):
        missing = sorted(expected - found.keys())
        if missing:
            raise ReleaseError(f"missing {kind}: {', '.join(name + suffix for name in missing)}")

    staging_dir.mkdir(parents=True, exist_ok=True)
    staged: dict[str, Path] = {}
    for name in sorted(expected):
        digest = sha256_file(packages[name])
        lines = [
            line.strip()
            for line in sidecars[name].read_text(encoding="ascii").splitlines()
            if line.strip()
        ]
        match = re.fullmatch(r"([0-9a-fA-F]{64})\s+(.+)", lines[0]) if len(lines) == 1 else None
        if (
            match is None
            or match.group(1).lower() != digest
            or match.group(2).removeprefix("*") != name
        ):
            raise ReleaseError(f"{sidecars[name]} does not match {name}")
        for source in (packages[name], sidecars[name]):
            destination = staging_dir / source.name
            if destination.exists():
                raise ReleaseError(f"the staging directory already has {destination.name}")
            shutil.copy2(source, destination)
        staged[name] = staging_dir / name
    return staged


def render_manifest(plugin: dict, version: str, staged: dict[str, Path], source: Source) -> str:
    environment = plugin["environment"]["version"]
    lines = [
        "[manifest]",
        "schema = 1",
        'kind = "plugin"',
        f"version = {json.dumps(version)}",
        f"repository = {json.dumps(REPOSITORY_URL)}",
        "",
        "[plugin]",
        f"id = {json.dumps(PLUGIN_ID)}",
        f"name = {json.dumps(plugin['name'])}",
        f"version = {json.dumps(version)}",
        f"repository = {json.dumps(REPOSITORY_URL)}",
        f"description = {json.dumps(plugin['description'])}",
        f"environment = {json.dumps(environment)}",
        "",
        "[source]",
        f"commit = {json.dumps(source.commit)}",
        f"eov_ref = {json.dumps(source.eov_ref)}",
        f"eov_commit = {json.dumps(source.eov_commit)}",
        f"plugin_api_tree = {json.dumps(source.plugin_api_tree)}",
        "",
    ]
    for section, platform in PLATFORMS:
        name = artifact_name(version, platform)
        lines += [
            f"[{section}]",
            f"version = {json.dumps(version)}",
            f"sha256 = {json.dumps(sha256_file(staged[name]))}",
            f"url = {json.dumps(release_url(version, name))}",
            f"environment = {json.dumps(environment)}",
            "",
        ]
    return "\n".join(lines)


def check_manifest(data: dict, plugin: dict, version: str, source: Source | None = None) -> None:
    """Checks release.toml; with `source`, also that [source] records it."""
    environment = plugin["environment"]["version"]
    meta = data.get("manifest")
    if not isinstance(meta, dict) or meta.get("schema") != 1 or meta.get("kind") != "plugin":
        raise ReleaseError("release.toml is not a schema-1 plugin manifest")
    if meta.get("version") != version or meta.get("repository") != REPOSITORY_URL:
        raise ReleaseError("[manifest] has the wrong version or repository")
    table = data.get("plugin")
    if not isinstance(table, dict) or (
        table.get("id"),
        table.get("version"),
        table.get("repository"),
        table.get("environment"),
    ) != (PLUGIN_ID, version, REPOSITORY_URL, environment):
        raise ReleaseError("[plugin] does not match the release")
    recorded = validate_source_table(data.get("source"))
    if source is not None and recorded != source:
        raise ReleaseError("[source] does not match the build")
    for section, platform in PLATFORMS:
        entry = nested(data, section)
        if entry.get("version") != version or entry.get("environment") != environment:
            raise ReleaseError(f"[{section}] has the wrong version or environment")
        if entry.get("url") != release_url(version, artifact_name(version, platform)):
            raise ReleaseError(f"[{section}] does not use the immutable release URL")
        digest = entry.get("sha256")
        if not isinstance(digest, str) or SHA256_RE.fullmatch(digest) is None:
            raise ReleaseError(f"[{section}] has no valid SHA-256")


def write_atomically(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        newline="\n",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as file:
        temporary = Path(file.name)
        file.write(content)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def command_validate(args: argparse.Namespace) -> None:
    validate_source(args.root, args.version)
    print(f"the sources agree on {args.version}")


def command_manifest(args: argparse.Namespace) -> None:
    version = validate_version(args.version)
    plugin = validate_source(args.root, version)
    source = validate_source_table(
        {
            "commit": args.source_commit,
            "eov_ref": args.eov_ref,
            "eov_commit": args.eov_commit,
            "plugin_api_tree": args.plugin_api_tree,
        }
    )
    staged = stage_artifacts(args.artifacts_dir, args.staging_dir, version)
    write_atomically(args.output, render_manifest(plugin, version, staged, source))
    data = read_toml(args.output)
    check_manifest(data, plugin, version, source)
    for section, platform in PLATFORMS:
        name = artifact_name(version, platform)
        if nested(data, section)["sha256"] != sha256_file(staged[name]):
            raise ReleaseError(f"[{section}] does not match the staged {name}")
    print(f"wrote {args.output}")


def download_sha256(url: str, attempts: int = 5, wait: float = 15.0) -> str:
    """The SHA-256 of what `url` serves; retried, since a just-published
    asset can take a moment to be served everywhere."""
    request = urllib.request.Request(url, headers={"User-Agent": "eov-plugin-release-verifier"})
    for attempt in range(1, attempts + 1):
        digest = hashlib.sha256()
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                while block := response.read(1 << 20):
                    digest.update(block)
            return digest.hexdigest()
        except (OSError, urllib.error.URLError) as error:
            if attempt == attempts:
                raise ReleaseError(f"cannot download {url}: {error}") from error
            print(f"retrying {url} ({error})", file=sys.stderr)
            time.sleep(wait)
    raise AssertionError("unreachable")


def command_verify_assets(args: argparse.Namespace) -> None:
    version = validate_version(args.version)
    plugin = validate_source(args.root, version)
    data = read_toml(args.manifest)
    check_manifest(data, plugin, version)
    for section, _ in PLATFORMS:
        entry = nested(data, section)
        if download_sha256(entry["url"]) != entry["sha256"]:
            raise ReleaseError(f"{entry['url']} does not match its SHA-256")
    print(f"verified {len(PLATFORMS)} published packages")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, run) -> argparse.ArgumentParser:
        sub = commands.add_parser(name)
        sub.add_argument("--root", type=Path, default=ROOT, help="the plugin's sources")
        sub.add_argument("--version", required=True)
        sub.set_defaults(run=run)
        return sub

    command("validate-source", command_validate)
    manifest = command("manifest", command_manifest)
    manifest.add_argument("--artifacts-dir", type=Path, required=True)
    manifest.add_argument("--staging-dir", type=Path, required=True)
    manifest.add_argument("--output", type=Path, required=True)
    manifest.add_argument("--source-commit", required=True, help="the commit being released")
    manifest.add_argument("--eov-ref", required=True, help="the eov tag (or commit) built against")
    manifest.add_argument("--eov-commit", required=True, help="that eov commit")
    manifest.add_argument(
        "--plugin-api-tree", required=True, help="the git tree of plugin_api in that eov commit"
    )
    verify = command("verify-assets", command_verify_assets)
    verify.add_argument("--manifest", type=Path, required=True)

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except ReleaseError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

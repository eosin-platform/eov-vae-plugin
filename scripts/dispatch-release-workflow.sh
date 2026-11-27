#!/bin/bash
# Dispatches the release workflow on master:
#
#   scripts/dispatch-release-workflow.sh VERSION [EOV_REF]
#
# EOV_REF, an eov tag or commit, overrides [package.metadata.eov] ref in
# Cargo.toml: e.g. the commit of an eov release whose tag does not exist yet.
set -euo pipefail
cd "$(dirname "$0")/.."
VERSION=$1
EOV_REF=${2:-}
REPO=eosin-platform/eov-vae-plugin
args=(-f version="$VERSION")
if [ -n "$EOV_REF" ]; then
  args+=(-f eov_ref="$EOV_REF")
fi
echo "Dispatching release workflow for $REPO version $VERSION"
gh workflow run release.yml \
  --repo "$REPO" \
  --ref master "${args[@]}"

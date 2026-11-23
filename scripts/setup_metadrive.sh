#!/usr/bin/env bash
# Fetch the exact simulator revision used by the experiments.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

metadrive_revision="fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1"
if [[ ! -e vendor/metadrive ]]; then
    mkdir -p vendor
    git clone https://github.com/metadriverse/metadrive.git vendor/metadrive
    git -C vendor/metadrive checkout --detach "$metadrive_revision"
fi

if [[ "$(git -C vendor/metadrive rev-parse HEAD)" != "$metadrive_revision" ]]; then
    printf '%s\n' "vendor/metadrive uses a different revision. Expected: $metadrive_revision" >&2
    exit 1
fi
printf '%s\n' "MetaDrive revision verified: $metadrive_revision"

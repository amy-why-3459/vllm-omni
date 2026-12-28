#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
set -euo pipefail

dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "$CARGO_TARGET_DIR"
build=$(mktemp -d "$CARGO_TARGET_DIR/granian.XXXXXXXX")
trap 'rm -rf -- "$build"' EXIT
archive=${GRANIAN_SDIST:-"$build/granian.tar.gz"}
if [[ -z ${GRANIAN_SDIST:-} ]]; then
    curl --fail --silent --show-error --location --retry 3 \
        'https://files.pythonhosted.org/packages/b2/5e/b8d6c268d6fada1ae69c124347f50f46c35be334cd80c7ac99a27782ca9e/granian-2.8.10.tar.gz' \
        --output "$archive"
fi
echo "18107b45703806c3976afb0099ccd0fff079c3510be34b85e2e90d2e16953863  $archive" | sha256sum --check --status
tar -xzf "$archive" -C "$build"
cd "$build/granian-2.8.10"
git apply --no-index --unidiff-zero "$dir/http1-settings.patch"
"${PYTHON:-python}" -m maturin build --locked --release --interpreter "${PYTHON:-python}" --out "$1"

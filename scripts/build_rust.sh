#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/build_rust.sh [all|check|test|build|transport]

  all     Run checks and Rust tests, then build the release libraries and wheel (default).
  check   Check formatting and lint both Cargo manifests.
  test    Run the Rust library tests.
  build   Build release libraries and all required wheels in dist/rust/.
  transport  Build just the required Linux transport wheel for an editable install.

Use PYTHON to select the Python interpreter (default: python).
Use CARGO_TARGET_DIR to select Cargo's build directory (default: target/rust/).
EOF
}

if (( $# > 1 )); then
    usage >&2
    exit 2
fi
stage=${1:-all}
case "$stage" in
    all|check|test|build|transport) ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
frontend="$root/rust-frontend/Cargo.toml"
native="$root/rust-native/Cargo.toml"
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-"$root/target/rust"}

if [[ $stage == all || $stage == check ]]; then
    cargo fmt --all --manifest-path "$frontend" --check
    cargo fmt --manifest-path "$native" --check
    cargo clippy --locked --workspace --all-features --all-targets --manifest-path "$frontend" -- -D warnings
    PYO3_PYTHON="${PYTHON:-python}" cargo clippy --locked --all-targets --manifest-path "$native" -- -D warnings
fi

if [[ $stage == all || $stage == test ]]; then
    cargo test --locked --workspace --all-features --manifest-path "$frontend"
fi

if [[ $stage == all || $stage == build ]]; then
    cargo build --locked --release --workspace --all-features --manifest-path "$frontend"
    "${PYTHON:-python}" -m pip wheel --no-deps --wheel-dir "$root/dist/rust" "$root"
fi

if [[ $(uname -s) == Linux && ( $stage == all || $stage == build || $stage == transport ) ]]; then
    bash "$root/rust-native/transport/build.sh" "$root/dist/rust"
fi

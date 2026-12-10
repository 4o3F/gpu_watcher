#!/usr/bin/env bash
# Local checks only: live GPU tests remain an explicit, separate command.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

cargo fmt --all -- --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --all-targets --locked
# Training-side warm-mode module: stdlib only, uses a fake torch, needs no GPU.
python3 -m unittest discover -s python/tests
cargo build --release --locked

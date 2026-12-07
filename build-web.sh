#!/bin/sh
# Build the browser client (key generation, encryption, decryption) to WebAssembly.
set -e
cd "$(dirname "$0")"
cargo rustc --release --lib --target wasm32-unknown-unknown --crate-type cdylib
cp target/wasm32-unknown-unknown/release/blindfold.wasm web/blindfold.wasm
ls -la web/blindfold.wasm

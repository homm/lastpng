#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
work="$PWD/.build"
for library in png spng optipng zopfli imagezero webp avif jxl qoi fpng; do
    bash "build/build-$library.sh" "$work"
done
if [ "$(uname -sm)" = "Linux x86_64" ]; then
    bash build/build-fnbli.sh "$work"
fi
cargo build --lib --release --locked

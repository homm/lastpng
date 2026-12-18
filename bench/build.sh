#!/bin/bash
set -eu
cd "$(dirname "$0")"
work="$PWD/.build"
for library in png optipng zopfli ect imagezero webp wll libheif jxl qoi fpng; do
    bash "build/build-$library.sh" "$work"
done
if [ "$(uname -m)" = x86_64 ]; then
    bash build/build-fpnge.sh "$work"
fi
if [ "$(uname -sm)" = "Linux x86_64" ]; then
    bash build/build-fnbli.sh "$work"
fi
cargo build --lib --release --locked

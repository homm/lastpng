#!/bin/bash
source "$(dirname "$0")/common.sh"
commit=70cd6502af54022f3426fee6d5e78250eaf5b6ec
png=3061454d980de7d53608f594194cfac722721d2a
archive "Efficient-Compression-Tool-$commit" "https://codeload.github.com/fhanau/Efficient-Compression-Tool/tar.gz/$commit"
archive "libpng-$png" "https://codeload.github.com/pnggroup/libpng/tar.gz/$png"

# Patch a private copy, keeping both cached archives pristine.
dir="$work/build-ect"
mkdir -p "$dir/src"
cp -R "$src/Efficient-Compression-Tool-$commit/src/." "$dir/src/"
cp -R "$src/libpng-$png/." "$dir/src/libpng/"
cp "$dir/src/pngusr.h" "$dir/src/libpng/"
patch -d "$dir/src" -p1 < build/ect/encode.patch
cmake -S build/ect -B "$dir" -DCMAKE_BUILD_TYPE=Release -DECT_COMMIT="${commit:0:8}"
cmake --build "$dir" --target ect --parallel "$jobs"

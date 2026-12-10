#!/bin/bash
source "$(dirname "$0")/common.sh"
commit=925796543b9d26b8edfcdcecd94c1dac280f29fc
archive "fpng-$commit" "https://codeload.github.com/richgel999/fpng/tar.gz/$commit"
simd=()
case "$(uname -m)" in
    x86_64|amd64) simd=(-msse4.1 -mpclmul) ;;
esac
"$cxx" -O3 -DNDEBUG -std=c++17 -fno-strict-aliasing -fPIC "${shared[@]}" ${simd[@]+"${simd[@]}"} \
    native/fpng.cpp "$src/fpng-$commit/src/fpng.cpp" -I"$src/fpng-$commit/src" \
    "-DBENCH_FPNG_COMMIT=\"$commit\"" -o "$work/bin/fpng.$extension"

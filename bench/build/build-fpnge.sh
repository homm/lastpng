#!/bin/bash
source "$(dirname "$0")/common.sh"
commit=d7c0810f2d7029c58a054740c46ca131a6281410
archive "fpnge-$commit" "https://codeload.github.com/veluca93/fpnge/tar.gz/$commit"
"$cxx" -O3 -DNDEBUG -std=c++17 -msse4.1 -fPIC "${shared[@]}" \
    native/fpnge.cpp "$src/fpnge-$commit/fpnge.cc" -I"$src/fpnge-$commit" \
    "-DBENCH_FPNGE_COMMIT=\"$commit\"" -o "$work/bin/fpnge.$extension"

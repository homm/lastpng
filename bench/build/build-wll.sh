#!/bin/bash
source "$(dirname "$0")/common.sh"
commit=62546cf5a09a7da8af0c5e1b62905c63e504851f
archive "wll-$commit" "https://codeload.github.com/NovelAI/wll/tar.gz/$commit"
mkdir -p "$work/build-wll"
adapter="$PWD/native/wll.cpp"
cd "$work/build-wll"
sources=("$src/wll-$commit/src/"{enc,huffman,bitwriter,entropy,transforms,backward_refs,histogram,mem,fast}.c)
files=("${sources[@]##*/}")
"$cc" -O3 -std=c11 -pthread -fPIC -c "${sources[@]}"
"$cxx" -O3 -std=c++17 -fPIC "${shared[@]}" "$adapter" -I"$src/wll-$commit/src" \
    "-DBENCH_WLL_COMMIT=\"$commit\"" "${files[@]/%.c/.o}" -lm -pthread -o "$work/bin/wll.$extension"

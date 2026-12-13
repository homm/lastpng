#!/bin/bash
source "$(dirname "$0")/common.sh"
archive libpng-1.6.59 https://codeload.github.com/pnggroup/libpng/tar.gz/refs/tags/v1.6.59
archive libspng-0.7.4 https://codeload.github.com/randy408/libspng/tar.gz/refs/tags/v0.7.4
archive miniz-3.1.2 https://codeload.github.com/richgel999/miniz/tar.gz/refs/tags/3.1.2
archive zlib-1.4 https://codeload.github.com/madler/zlib/tar.gz/refs/tags/v1.4
archive zlib-ng-2.3.3 https://codeload.github.com/zlib-ng/zlib-ng/tar.gz/refs/tags/2.3.3
if [ "$extension" = dylib ]; then
    png_options=(-DPNG_STATIC=OFF)
else
    png_options=(-DPNG_SHARED=OFF)
fi
# Keep both libraries and their symbols distinct from Python's system zlib.
build_cmake zlib-1.4 zlib -DZLIB_BUILD_TESTING=OFF -DZLIB_BUILD_STATIC=OFF \
    -DCMAKE_RELEASE_POSTFIX=-stock -DZLIB_PREFIX=z_
build_cmake zlib-ng-2.3.3 ng -DZLIB_COMPAT=ON -DZLIB_ENABLE_TESTS=OFF \
    -DBUILD_SHARED_LIBS=ON -DCMAKE_RELEASE_POSTFIX=-bench -DZLIB_SYMBOL_PREFIX=bench_
ng_library="$work/ng/lib/libz-bench.$extension"
for variant in zlib ng; do
    dep="$work/$variant"
    if [ "$variant" = zlib ]; then
        library="$dep/lib/libz-stock.$extension"
    else
        library="$ng_library"
    fi
    build_cmake libpng-1.6.59 "png-$variant" -DPNG_TESTS=OFF -DPNG_TOOLS=OFF \
        "${png_options[@]}" -DZLIB_LIBRARY="$library" -DZLIB_INCLUDE_DIR="$dep/include"
    prefix="$work/png-$variant"
    if [ "$extension" = dylib ]; then
        libs=("$prefix/lib/libpng16.dylib" "$library")
    else
        libs=("$prefix/lib/libpng16.a" "$library" -Wl,-rpath,"$dep/lib" -Wl,-Map,"$work/bin/png-$variant.map")
    fi
    "$cxx" -O3 -std=c++17 -fPIC "${shared[@]}" native/png.cpp \
        -I"$prefix/include" -I"$dep/include" "${libs[@]}" -o "$work/bin/png-$variant.$extension"
done

build_cmake miniz-3.1.2 spng-miniz -DCMAKE_C_COMPILER="$cc" -DCMAKE_C_FLAGS=-O3 \
    -DBUILD_SHARED_LIBS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=OFF
spng_src="$src/libspng-0.7.4/spng"
for variant in miniz ng; do
    if [ "$variant" = miniz ]; then
        includes=(-I"$work/spng-miniz/include/miniz" -DSPNG_USE_MINIZ)
        libs=("$work/spng-miniz/lib/libminiz.a")
    else
        includes=(-I"$work/ng/include")
        libs=("$ng_library")
        if [ "$extension" = so ]; then libs+=(-Wl,-rpath,"$work/ng/lib"); fi
    fi
    "$cc" -O3 -fPIC "${includes[@]}" -c "$spng_src/spng.c" -o "$work/spng-$variant.o"
    "$cxx" -O3 -std=c++17 -fPIC "${shared[@]}" native/spng.cpp "$work/spng-$variant.o" \
        -I"$spng_src" "${includes[@]}" '-DBENCH_MINIZ_VERSION="3.1.2"' \
        "${libs[@]}" -lm -o "$work/bin/spng-$variant.$extension"
done

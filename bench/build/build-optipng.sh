#!/bin/bash
source "$(dirname "$0")/common.sh"
version=7.9.1
archive "optipng-$version" "https://downloads.sourceforge.net/project/optipng/OptiPNG/optipng-$version/optipng-$version.tar.gz"
opt="$src/optipng-$version"
png_prefix="$work/png-zlib"
zlib_prefix="$work/zlib"
library_extension=a
exports=(-Wl,-Bsymbolic -Wl,-rpath,"$zlib_prefix/lib")
if [ "$extension" = dylib ]; then
    library_extension=dylib
    exports=(-Wl,-exported_symbol,_encode_optipng -Wl,-exported_symbol,_encoder_version)
fi
if [ "$zlib_prefix/include/zconf.h" -nt "$opt/src/optipng/Makefile" ]; then
    if [ -f "$opt/src/optipng/Makefile" ]; then make -C "$opt" clean; fi
    (
        cd "$opt"
        CC="$cc" CFLAGS="-O2 -fPIC" CPPFLAGS="-I$png_prefix/include -I$zlib_prefix/include" \
            LDFLAGS="-L$png_prefix/lib -L$zlib_prefix/lib" \
            ./configure --with-system-libpng --with-system-zlib
    )
fi
make -C "$opt" -j"$jobs" LIB_ZLIB=-lz-stock
for slot in 1 2 3 4 5 6 7 8; do
    "$cc" -O2 -fPIC "${shared[@]}" "${exports[@]}" -I"$opt/src/optipng" native/optipng.c \
        "-DBENCH_OPTIPNG_VERSION=\"$version\"" "$opt/src/optipng/"{optim,bitset,ioutil,ratio}.o \
        "$opt/src/pngxtern/libpngxtern.a" "$opt/src/opngreduc/libopngreduc.a" \
        "$opt/third_party/"{gifread/libgifread,minitiff/libminitiff,pnmio/libpnmio}.a \
        "$png_prefix/lib/libpng16.$library_extension" "$zlib_prefix/lib/libz-stock.$extension" \
        -lm -o "$work/bin/optipng-$slot.$extension"
done

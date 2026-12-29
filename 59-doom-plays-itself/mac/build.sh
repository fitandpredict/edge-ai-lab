#!/bin/bash
# Builds libdoom.dylib: the board's engine, arena and picture code, compiled for the Mac.
cd "$(dirname "$0")" && C=../firmware/doom/components && mkdir -p build
NN=../third_party/esp-nn      # the plain C versions, fetched by setup.sh
F="-O2 -ffp-contract=off -std=gnu23 -fwrapv -fno-strict-aliasing -w -fPIC -DDOOMEK_PC -DHAVE_CONFIG_H -Dstrlwr=doom_strlwr -include shim/strlwr.h -Ishim -I$C/prboom/include -I$C/prboom-wad-tables/include -I$C/prboom-esp32-compat/include -I$C/arena/include -I$NN/include -I$NN/src/common"
SRC="$(sed -n '/SRCS/,/)/p' $C/prboom/CMakeLists.txt | grep -oE '[a-z0-9_]+\.c' | sed "s#^#$C/prboom/#") $(ls $C/prboom-wad-tables/*.c $C/arena/*.c) $C/prboom-esp32-compat/i_network.c $C/prboom-esp32-compat/picture.c platform.c game.c $NN/src/convolution/esp_nn_conv_ansi.c $NN/src/convolution/esp_nn_depthwise_conv_ansi.c"
n=0
for f in $SRC; do
  clang $F -c "$f" -o build/"$(basename "$f" .c)".o & n=$((n + 1))
  [ $((n % 8)) = 0 ] && wait
done
wait
clang -dynamiclib -o build/libdoom.dylib $(for f in $SRC; do echo build/$(basename $f .c).o; done) && clang -O2 -dynamiclib vec.c -o build/libvec.dylib && ls -l build/libdoom.dylib

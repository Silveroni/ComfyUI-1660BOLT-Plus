#!/bin/bash
# Rebuilds libbolt.so, only needed after changing a .cu file
set -e
cd "$(dirname "$(realpath "$0")")"
nvcc="${NVCC:-/opt/cuda/bin/nvcc}"
tmp=$(mktemp -d)
trap 'rm -r "$tmp"' EXIT
"$nvcc" -O3 -arch=sm_75 -ftz=true -c -Xcompiler -fPIC bolt_attention8.cu -o "$tmp/bolt_attention8.o"
"$nvcc" -O3 -arch=sm_75 -shared -Xcompiler -fPIC bolt_int8.cu bolt_quantize.cu bolt_attention.cu "$tmp/bolt_attention8.o" -o "$tmp/libbolt.so"
mv "$tmp/libbolt.so" libbolt.so

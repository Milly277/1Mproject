#!/bin/bash

INPUT="/mnt/fastscratch/users/zhiminwu/BoxBr/BoxBr.smi"
OUT_DIR="/mnt/fastscratch/users/zhiminwu/BoxBr/ALLLIST"
LINES_PER_FILE=1000
PREFIX="List_BoxBr_"
SUFFIX=".smi"

mkdir -p "$OUT_DIR"

awk -v outdir="$OUT_DIR" \
    -v lines="$LINES_PER_FILE" \
    -v prefix="$PREFIX" \
    -v suffix="$SUFFIX" '
{
    file_id = int((NR - 1) / lines) + 1
    filename = sprintf("%s/%s%04d%s", outdir, prefix, file_id, suffix)

    print $0 >> filename
}
' "$INPUT"

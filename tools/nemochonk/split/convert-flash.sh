#!/bin/bash
# llm-server: official NemoChonk-Flash (mistralai, consolidated safetensors) -> GGUF with llama.cpp's converter.
# Routed experts stay the official MXFP4 bit for bit (raw copy); the trunk goes to $OUTTYPE (q8_0 fits the two boxes,
# bf16 does not: see docs/server/HANDOVER-nemochonk-flash-split.md). MTP is written to its own file.
#   convert-flash.sh [q8_0|bf16]
set -e
OUTTYPE=${1:-q8_0}
SRC=/mnt/ssd/NemoChonk-Flash-official
DST=/root/models/nemochonk-flash-MXFP4-${OUTTYPE}
PY=/root/llama.cpp-nc/.venv-convert/bin/python
CONV=/root/llama.cpp-nc/convert_hf_to_gguf.py
[ -f $SRC/dl.done ] || { echo "download not finished ($SRC/dl.done missing)"; exit 1; }
mkdir -p $DST
$PY $CONV $SRC --mistral-format --outtype $OUTTYPE --no-mtp \
    --outfile $DST/NemoChonk-Flash-422B-A24B-Preview-MXFP4-${OUTTYPE}.gguf 2>&1 | tee $DST/convert.log
$PY $CONV $SRC --mistral-format --outtype $OUTTYPE --mtp \
    --outfile $DST/mtp-NemoChonk-Flash-422B-A24B-Preview-MXFP4-${OUTTYPE}.gguf 2>&1 | tee $DST/convert-mtp.log
ls -la $DST

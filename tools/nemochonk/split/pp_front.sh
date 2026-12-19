#!/bin/bash
# llm-server: the split front as the serve runs it (MTP on the front, --ram-gb 99, 32k context, cut 34) reading a
# token file as one prompt and writing n tokens - for prompt-speed (pp) measurement. No logits dump.
#   pp_front.sh <tokens.ids> <out-prefix> [n_predict=8] [listen|fake <rec>|record <rec>]
# Env passes through (MAYA_NC_PREFILL_TIMING=1 prints the prompt breakdown at exit; PP_RESERVE=<GiB> adds --reserve-gb).
set -e
IDS=$1; OUT=$2; N=${3:-8}; MODE=${4:-listen}; ARG=$5
G=/root/models/nemochonk-flash-MXFP4-q8_0
export CUDA_DEVICE_ORDER=PCI_BUS_ID MAYA_NC_LAYER_RANGE=0:34
case $MODE in
  listen) export MAYA_NC_SPLIT_LISTEN=5152 ;;
  record) export MAYA_NC_SPLIT_LISTEN=5152 MAYA_NC_SPLIT_RECORD=$ARG ;;
  fake)   export MAYA_NC_SPLIT_FAKE_BACK=$ARG ;;
esac
exec ${MAYA_EXE:-/root/maya/build-split/maya-nemochonk} --backend cuda --model $G/NemoChonk-Flash-422B-A24B-Preview-MXFP4-q8_0.gguf \
    --max-context 32768 --kv f16 --gpus 0,1 --mtp $G/mtp/mtp-NemoChonk-Flash-422B-A24B-Preview-MXFP4-q8_0.gguf \
    --ram-gb 99 --drafting mtp ${PP_RESERVE:+--reserve-gb $PP_RESERVE} --tokens "$IDS" -n "$N" > "$OUT.log" 2>&1

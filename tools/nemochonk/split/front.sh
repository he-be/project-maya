#!/bin/bash
# llm-server: the front of the NemoChonk-Flash split (layers 0..CUT-1 on the V100 + 3090), teacher forcing a token
# file and a few greedy tokens, for measuring and checking.
#   front.sh <cut> <model.gguf> <tokens.ids> <out-prefix> [listen|record <rec>|fake <rec>] [n_predict]
#     listen        wait for the PC back on 5152 (start the back with back.ps1 after "waiting for the back")
#     record <rec>  the same, and write every request/reply to <rec> (replay it on the back alone with back.ps1 -Replay)
#     fake <rec>    no back: answer from <rec> (the front's time alone; same tokens file as the record)
# Writes <out-prefix>.log (timings, greedy ids) and <out-prefix>.bin (all positions' logits, MAYA_NC_DUMP_ALL).
# Stop llama-swap's engine first if one holds the GPUs. Kill by PID, never pkill -f over ssh.
set -e
CUT=$1; MODEL=$2; IDS=$3; OUT=$4; MODE=${5:-listen}; ARG=$6; N=${7:-64}
[ "$MODE" = listen ] && N=${6:-64}
export CUDA_DEVICE_ORDER=PCI_BUS_ID MAYA_NC_LAYER_RANGE=0:$CUT MAYA_NC_DUMP_ALL=1
case $MODE in
  listen) export MAYA_NC_SPLIT_LISTEN=5152 ;;
  record) export MAYA_NC_SPLIT_LISTEN=5152 MAYA_NC_SPLIT_RECORD=$ARG ;;
  fake)   export MAYA_NC_SPLIT_FAKE_BACK=$ARG ;;
  *) echo "mode: listen | record <rec> | fake <rec>"; exit 2 ;;
esac
exec ${MAYA_EXE:-/root/maya/build-split/maya-nemochonk} --backend cuda --model "$MODEL" --max-context 4096 --kv f16 --gpus 0,1 \
    --tokens "$IDS" -n "$N" --dump-logits "$OUT.bin" > "$OUT.log" 2>&1

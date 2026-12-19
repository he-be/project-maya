#!/bin/bash
# MXFP4 (official experts, trunk Q8_0) on llm-server alone: the reference for the split (VRAM + RAM + SSD tier).
#   run-mx1.sh <tag> [ram_gb]    -> kl/mx1<tag>-{en,ja}-c{0,1}.{bin,log}
export CUDA_DEVICE_ORDER=PCI_BUS_ID MAYA_NC_DUMP_ALL=1
T=$1; R=${2:-95}
M=/root/models/nemochonk-flash-MXFP4-q8_0/NemoChonk-Flash-422B-A24B-Preview-MXFP4-q8_0.gguf
for X in en-c0 en-c1 ja-c0 ja-c1; do
  /root/maya/build-split/maya-nemochonk --backend cuda --model $M --max-context 4096 --kv f16 --gpus 0,1 --ram-gb $R \
    --tokens /root/maya/kl/maya-$X.ids -n 0 --dump-logits /root/maya/kl/mx1$T-$X.bin > /root/maya/kl/mx1$T-$X.log 2>&1
  echo "$X EXIT $?" >> /root/maya/kl/mx1$T.done
done

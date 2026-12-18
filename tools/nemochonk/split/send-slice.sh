#!/bin/bash
# llm-server -> PC over the 5GbE link (about 245 MB/s; Tailscale ssh gives only ~59 MB/s): slice a GGUF to layers
# lo..51 and stream it to the PC, which receives with recv-slice.py.
#   llm-server: send-slice.sh <model.gguf> <lo> [hi=52]          (waits for the PC on 10.0.0.3:5153)
#   PC:         python C:\LLM\maya-flash\tools\nemochonk\split\recv-slice.py <out.gguf>
# Pick lo a few layers before the intended cut so cuts can move without a new transfer, keeping the file below the
# PC's RAM (125.6 GiB; no mmap larger than RAM on the PC).
set -e
M=$1; LO=$2; HI=${3:-52}
python3 /root/maya/tools/nemochonk/slice_gguf.py "$M" $LO $HI - 2>/tmp/send-slice.log \
  | python3 /root/maya/tools/nemochonk/send_stdin.py 10.0.0.3 5153 2>>/tmp/send-slice.log
cat /tmp/send-slice.log

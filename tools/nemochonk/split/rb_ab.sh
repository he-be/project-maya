#!/bin/bash
# PC (Git Bash): rb_sweep.sh with the binaries chosen per run (teacher forcing kl/rb-mix.ids, cut 34, exact unless ENV).
#   rb_ab.sh name front_exe back_exe "ENV=.." [...repeat]
# Output: llm-server /root/maya/kl/rb-<name>.{log,bin}; compare: python3 tools/nemochonk/split/maya_cmp.py kl/rb-mix.ids kl/rb-ex1.bin kl/rb-<name>.bin seg=512
G=/root/models/nemochonk-flash-MXFP4-q8_0/NemoChonk-Flash-422B-A24B-Preview-MXFP4-q8_0.gguf
SL=C:/LLM/models/nemochonk-flash-MXFP4-q8_0/flash-L30-52.gguf
FS=/root/maya-merge/tools/nemochonk/split/front.sh
while [ $# -ge 4 ]; do
  NAME=$1; FX=$2; BX=$3; ENVS=$4; shift 4
  ssh llm-server "cd /root/maya/kl; while tmux has-session -t ncfront 2>/dev/null; do sleep 5; done; rm -f rb-$NAME.log; tmux new -d -s ncfront 'env MAYA_NC_PROFILE_READONLY=1 MAYA_EXE=$FX $ENVS bash $FS 34 $G /root/maya/kl/${IDS:-rb-mix}.ids /root/maya/kl/rb-$NAME listen 64'; for i in \$(seq 1 120); do grep -q -e 'waiting for the back' -e rror rb-$NAME.log 2>/dev/null && break; sleep 3; done" </dev/null
  env MAYA_NC_PROFILE_READONLY=1 $ENVS powershell -File C:/LLM/maya-flash-merge/tools/nemochonk/split/back.ps1 -Model $SL \
      -Range 34:52 -RamGb 66 -KeepWarm 300000 -Exe "$BX" -Log C:/LLM/maya-flash-merge/rb-$NAME-back.log > /dev/null 2>&1
  sleep 3
  echo "== $NAME ($ENVS)"
  ssh llm-server "cd /root/maya/kl; while tmux has-session -t ncfront 2>/dev/null; do sleep 2; done; grep -a -E 'prompt 1536|tok/s|rror' rb-$NAME.log | tail -4 | cut -c1-220; python3 /root/maya/tools/nemochonk/split/maya_cmp.py rb-mix.ids rb-ex1.bin rb-$NAME.bin seg=512 2>&1 | tail -6" </dev/null
done

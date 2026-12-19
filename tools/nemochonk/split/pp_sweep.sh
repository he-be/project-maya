#!/bin/bash
# PC (Git Bash): prompt-speed runs on the split (pp_front.sh on llm-server + back.ps1 here, keep-warm), each with its own
# env on both sides and its own token file.
#   pp_sweep.sh name1 ids1 "ENV=.. ENV=.." [name2 ids2 "..."] ...
# Output: llm-server /root/maya/kl/pp-<name>.log, PC C:\LLM\maya-flash\pp-<name>-back.log
SL=C:/LLM/models/nemochonk-flash-MXFP4-q8_0/flash-L30-52.gguf
while [ $# -ge 3 ]; do
  NAME=$1; IDS=$2; ENVS=$3; shift 3
  ssh llm-server "cd /root/maya/kl; while tmux has-session -t ncpp 2>/dev/null; do sleep 3; done; rm -f pp-$NAME.log; tmux new -d -s ncpp 'env MAYA_NC_PROFILE_READONLY=1 $ENVS bash /root/maya/tools/nemochonk/split/pp_front.sh /root/maya/kl/$IDS.ids /root/maya/kl/pp-$NAME ${PP_N:-8}'; until grep -q -e 'waiting for the back' -e rror pp-$NAME.log 2>/dev/null; do sleep 2; done"
  env MAYA_NC_PROFILE_READONLY=1 $ENVS powershell -File C:/LLM/maya-flash/tools/nemochonk/split/back.ps1 -Model $SL \
      -Range 34:52 -RamGb 66 -MaxContext 32768 -KeepWarm 300000 -Log C:/LLM/maya-flash/pp-$NAME-back.log > /dev/null 2>&1
  sleep 2
  echo "== $NAME ($IDS; $ENVS)"
  ssh llm-server "cd /root/maya/kl; grep -a -E 'prompt [0-9]+ tokens|prefill timing|experts:' pp-$NAME.log | sed 's/maya-nemochonk: //' | cut -c1-330"
done

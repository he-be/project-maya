#!/bin/bash
# PC (Git Bash): route-bias / top-k sweep on the network split (cut 34), teacher forcing kl/rb-mix.ids (ja-c0 + ja-c1 +
# en-c0, 1536 tokens) + 64 greedy tokens, both sides with the same env, the expert profiles read-only.
#   rb_sweep.sh name1 "ENV=.. ENV=.." name2 "..." ...
# IDS=<name> (env) uses kl/<name>.ids instead of rb-mix (default).
# Output: llm-server /root/maya/kl/rb-<name>.{log,bin}, PC C:\LLM\maya-flash\rb-<name>-back.log
G=/root/models/nemochonk-flash-MXFP4-q8_0/NemoChonk-Flash-422B-A24B-Preview-MXFP4-q8_0.gguf
SL=C:/LLM/models/nemochonk-flash-MXFP4-q8_0/flash-L30-52.gguf
while [ $# -ge 2 ]; do
  NAME=$1; ENVS=$2; shift 2
  ssh llm-server "cd /root/maya/kl; while tmux has-session -t ncfront 2>/dev/null; do sleep 5; done; rm -f rb-$NAME.log; tmux new -d -s ncfront 'env MAYA_NC_PROFILE_READONLY=1 $ENVS bash /root/maya/tools/nemochonk/split/front.sh 34 $G /root/maya/kl/${IDS:-rb-mix}.ids /root/maya/kl/rb-$NAME listen 64'; for i in \$(seq 1 90); do grep -q 'waiting for the back' rb-$NAME.log 2>/dev/null && break; sleep 5; done"
  env MAYA_NC_PROFILE_READONLY=1 $ENVS powershell -File C:/LLM/maya-flash/tools/nemochonk/split/back.ps1 -Model $SL \
      -Range 34:52 -RamGb 66 -KeepWarm 300000 -Log C:/LLM/maya-flash/rb-$NAME-back.log > /dev/null 2>&1
  sleep 3
  echo "== $NAME ($ENVS)"
  ssh llm-server "cd /root/maya/kl; grep -a -E 'route bias|TOPK|prompt 1536' rb-$NAME.log | cut -c1-200"
done

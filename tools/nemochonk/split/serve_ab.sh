#!/bin/bash
# PC (Git Bash): the production serve (cut 30, MTP, 128k; nemochonk-flash-mx-split-mtp.json) with chosen binaries:
#   serve_ab.sh name front_exe back_exe "ENV=.." [...]
# runs pp_serve.py (new prompts ~2k/~8k) and ncq_mx.py (1 English + 4 Japanese chats). Output llm-server /root/maya/kl/sab-<name>.{out,log}
SL=C:/LLM/models/nemochonk-flash-MXFP4-q8_0/flash-L30-52.gguf
while [ $# -ge 4 ]; do
  NAME=$1; FX=$2; BX=$3; ENVS=$4; shift 4
  echo "== $NAME ($ENVS)"
  ssh llm-server "cd /root/maya; python3 -c \"import json;c=json.load(open('nemochonk-flash-mx-split-mtp.json'));c['exe']='$FX';c['log']='/root/maya/sab.log';c['args']+='${XARGS:-}'.split();json.dump(c,open('/tmp/sab.json','w'),indent=1)\"; : > sab.log; : > /tmp/srv.out
    tmux new -d -s ncserve 'env MAYA_NC_PROFILE_READONLY=1 MAYA_NC_TOPK=9 $ENVS .venv/bin/python serve/server.py --engine maya --config /tmp/sab.json --port 8097 --host 0.0.0.0 > /tmp/srv.out 2>&1'
    until grep -a -q -e 'waiting for the back' -e 'error' sab.log; do sleep 1; done" </dev/null
  env MAYA_NC_PROFILE_READONLY=1 MAYA_NC_TOPK=9 $ENVS powershell -File C:/LLM/maya-flash-merge/tools/nemochonk/split/back.ps1 -Model $SL \
      -Range 30:52 -RamGb 84 -MaxContext 131072 -KeepWarm 300000 -Exe "$BX" -Log C:/LLM/maya-flash-merge/sab-$NAME-back.log > /dev/null 2>&1 &
  BACK=$!
  ssh llm-server "cd /root/maya; until grep -q -e '^ready:' -e 'rror' /tmp/srv.out; do sleep 1; done
    grep -a -E 'experts:|load' sab.log | head -4 | cut -c1-200
    if [ -n \"${RUN:-}\" ]; then ${RUN:-} > kl/sab-$NAME.out 2>&1; else
    python3 /root/maya-merge/tools/nemochonk/split/pp_serve.py http://127.0.0.1:8097/v1 /root/maya/PPTEXT.txt > kl/sab-$NAME.out 2>&1
    python3 kl/ncq_mx.py >> kl/sab-$NAME.out 2>&1; fi
    cat kl/sab-$NAME.out | grep -a -E '^chars|^===|^[A-H][0-9]|^[|]' | cut -c1-200
    grep -a 'nemochonk serve:' sab.log | sed 's/.*serve: //' | cut -c1-150
    cp -f sab.log kl/sab-$NAME.log
    p=\$(pgrep -f '^.venv/bin/python serve/server.py' | head -1); [ -n \"\$p\" ] && kill \$p
    while pgrep maya-nemochonk > /dev/null; do sleep 1; done; tmux kill-session -t ncserve 2>/dev/null; true" </dev/null
  wait $BACK
done

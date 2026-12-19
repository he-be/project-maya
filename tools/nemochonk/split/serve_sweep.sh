#!/bin/bash
# PC (Git Bash): chat check of route-bias / top-k variants on the split + MTP serve (front: llm-server
# nemochonk-flash-mx-split-mtp.json, back: PC 34:52 with keep-warm), ncq_mx.py (1 English + 4 Japanese prompts).
#   serve_sweep.sh name1 "ENV=.. ENV=.." name2 "..." ...
# Q=<name> (env) asks kl/<name>.py instead of ncq_mx.py (ncq_code.py: code, check with check_code.py).
# Output: llm-server /root/maya/kl/serve-<name>.out (answers + timings) and serve-<name>.log (engine log).
SL=C:/LLM/models/nemochonk-flash-MXFP4-q8_0/flash-L30-52.gguf
while [ $# -ge 2 ]; do
  NAME=$1; ENVS=$2; shift 2
  echo "== $NAME ($ENVS)"
  # the server starts the engine at once; the engine waits for the back, the server prints "ready:" after it
  ssh llm-server "cd /root/maya; : > nemochonk-flash-mx-split-mtp.log; : > /tmp/srv.out
    tmux new -d -s ncserve 'env MAYA_NC_PROFILE_READONLY=1 $ENVS .venv/bin/python serve/server.py --engine maya --config nemochonk-flash-mx-split-mtp.json --port 8097 --host 0.0.0.0 > /tmp/srv.out 2>&1'
    until grep -a -q -e 'waiting for the back' -e 'error' nemochonk-flash-mx-split-mtp.log; do sleep 1; done"
  env MAYA_NC_PROFILE_READONLY=1 $ENVS powershell -File C:/LLM/maya-flash/tools/nemochonk/split/back.ps1 -Model $SL \
      -Range 34:52 -RamGb 66 -MaxContext 32768 -KeepWarm 300000 -Log C:/LLM/maya-flash/serve-$NAME-back.log > /dev/null 2>&1 &
  BACK=$!
  ssh llm-server "cd /root/maya; until grep -q -e '^ready:' -e 'rror' /tmp/srv.out; do sleep 1; done
    grep -a -E 'route bias|TOPK|experts:' nemochonk-flash-mx-split-mtp.log | cut -c1-230
    python3 kl/${Q:-ncq_mx}.py > kl/serve-$NAME.out 2>&1
    grep -a '^===' kl/serve-$NAME.out | cut -c1-150
    grep -a 'nemochonk serve:' nemochonk-flash-mx-split-mtp.log | tail -5 | sed 's/.*decode/decode/' | cut -c1-110
    cp nemochonk-flash-mx-split-mtp.log kl/serve-$NAME.log
    p=\$(pgrep -f '^.venv/bin/python serve/server.py' | head -1); [ -n \"\$p\" ] && kill \$p
    while pgrep maya-nemochonk > /dev/null; do sleep 1; done; tmux kill-session -t ncserve 2>/dev/null; true"
  wait $BACK
done

#!/bin/bash
# llama-swap cmd for NemoChonk-Flash (MXFP4 + trunk Q8_0) on the network layer split (2026-12-20; 12/22: v1.2.35 merge,
# /root/maya-1235 + C:\LLM\maya-flash-1235; the python venv is still /root/maya/.venv):
#   start-flash-split.sh CONFIG PORT        (the back gets the CONFIG's --max-context)
#   env FLASH_ENV="MAYA_NC_TOPK=9 ..." is given to both machines (the same choice must hold on both).
# 1. waits for the previous engine to exit.
# 2. asks the PC over ssh whether it is free (ds41-split-parent.ps1 -Mode check: the 5080 unused, no ComfyUI / PC
#    llama-swap model, free RAM). If not: exits with an error - Flash does not answer while the PC is in use (user
#    decision 12/19; no one-box fallback, that runs at 2 tok/s).
# 3. the front: serve/server.py with CONFIG on 127.0.0.1:PORT (layers 0..CUT-1 on the V100 + 3090, MTP, the head; CUT from the CONFIG's MAYA_NC_LAYER_RANGE), which
#    loads the engine at once and waits for the back; then over ssh the PC's back (back.ps1, layers CUT-51 on the 5080, -RamGb FLASH_BACK_RAMGB).
# 4. when either side ends, both are stopped and this exits (llama-swap starts it again on the next request).
#    SIGTERM from llama-swap stops both.
# The expert profiles are read and blended at exit (no MAYA_NC_PROFILE_READONLY): real tasks refine them.
# Log: /root/maya-1235/flash-split.log (the engine log is the CONFIG's "log").
set -u
CFG=$1; P=$2
D=/root/maya-1235
PY=/root/maya/.venv/bin/python
PC=${FLASH_SPLIT_PC:-masah@10.0.0.2}
CHECK='powershell -NoProfile -ExecutionPolicy Bypass -File C:\LLM\xolotl-1216-win\tools\v41\serve\ds41-split-parent.ps1 -Mode check'
CTX=$(python3 -c "import json,sys; a=json.load(open(sys.argv[1]))['args']; print(a[a.index('--max-context')+1])" "$CFG")
CUT=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['env']['MAYA_NC_LAYER_RANGE'].split(':')[1])" "$CFG")
RAMGB=${FLASH_BACK_RAMGB:-84}   # cut 30: the back holds 3 more MoE layers (66 GiB at cut 34)
BACK="powershell -NoProfile -ExecutionPolicy Bypass -File C:\\LLM\\maya-flash-1235\\tools\\nemochonk\\split\\back.ps1 -Model C:\\LLM\\models\\nemochonk-flash-MXFP4-q8_0\\flash-L30-52.gguf -Range $CUT:52 -RamGb $RAMGB -MaxContext $CTX -KeepWarm 300000 -Log C:\\LLM\\maya-flash-1235\\split-back-serve.log"
L=${FLASH_SPLIT_LOG:-$D/flash-split.log}
log() { echo "$(date '+%F %T') [$$] $*" >> "$L"; }
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=5 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 "$PC")
ELOG=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['log'])" "$CFG")

for i in $(seq 1 240); do pgrep -x maya-nemochonk >/dev/null || pgrep -x strata >/dev/null || pgrep -x ds41_generate >/dev/null || break; sleep 0.5; done

out=$(timeout 40 "${SSH[@]}" "$CHECK" 2>&1)
case "$out" in
  *"[check] free:"*) log "PC: ${out//$'\n'/ | }" ;;
  *) log "PC not free, Flash does not start: ${out//$'\n'/ | }"; echo "Flash needs the PC (in use or not answering): ${out//$'\n'/ | }" >&2; exit 1 ;;
esac

spid=; bpid=
alive() { [ -n "$1" ] && kill -0 "$1" 2>/dev/null; }
cleanup() {
    alive "$spid" && kill "$spid" 2>/dev/null
    for i in $(seq 1 60); do alive "$spid" || break; sleep 1; done
    alive "$spid" && { log "serve $spid: KILL"; kill -9 "$spid"; }
    # the back ends when the front closes the connection; the ssh session with it
    for i in $(seq 1 60); do alive "$bpid" || break; sleep 1; done
    alive "$bpid" && { log "back ssh $bpid still up: TERM"; kill "$bpid"; }
    wait 2>/dev/null
}
trap 'log "SIGTERM: stopping the split"; cleanup; log "stopped"; exit 0' TERM INT

cd "$D"
: > "$ELOG"
# shellcheck disable=SC2086
env ${FLASH_ENV:-} "$PY" serve/server.py --engine maya --config "$CFG" --port "$P" --host 127.0.0.1 &
spid=$!
for i in $(seq 1 600); do grep -a -q -e 'waiting for the back' -e 'error' "$ELOG" 2>/dev/null && break; alive "$spid" || break; sleep 1; done
log "serve $spid on $P (ctx $CTX, env ${FLASH_ENV:-none}): $(grep -a -m1 -o -e 'waiting for the back.*' -e 'error.*' "$ELOG" | head -c 200)"
# (the PC's ssh shell is Windows PowerShell 5.1: no &&, env as $env:K='V';)
"${SSH[@]}" "$(for kv in ${FLASH_ENV:-}; do printf "\$env:%s='%s'; " "${kv%%=*}" "${kv#*=}"; done)$BACK" >> "$L" 2>&1 &
bpid=$!
log "back over ssh pid $bpid"
wait -n "$spid" "$bpid"
log "split ended: serve $(alive "$spid" && echo up || echo gone), back $(alive "$bpid" && echo up || echo gone)"
cleanup
exit 1

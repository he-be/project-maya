#!/bin/bash
# llama-swap cmd for NemoChonk-Flash IQ2_XXS (magnitudedev experts + our trunk Q8_0) on llm-server alone (2026-12-22):
#   start-flash-1box.sh CONFIG PORT
# waits for the previous engine to exit, then becomes serve/server.py (SIGTERM: QUIT to the engine, which saves the
# expert profile and the kept conversations). The PC is not used.
set -u
CFG=$1; P=$2
D=/root/maya-1235
for i in $(seq 1 240); do pgrep -x maya-nemochonk >/dev/null || pgrep -x strata >/dev/null || pgrep -x ds41_generate >/dev/null || break; sleep 0.5; done
cd "$D" || exit 1
: > "$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['log'])" "$CFG")"
exec /root/maya/.venv/bin/python serve/server.py --engine maya --config "$CFG" --port "$P" --host 127.0.0.1

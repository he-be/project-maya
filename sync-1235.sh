#!/bin/bash
# PC (Git Bash): send flash-merge-1235 to llm-server /root/maya-1235 and build there; prints errors and the exit code
cd /c/LLM/maya-flash-1235; git bundle create "$TEMP/m1235.bundle" d105a879..flash-merge-1235 2>/dev/null
scp -q "$TEMP/m1235.bundle" llm-server:/root/m1235.bundle
ssh llm-server 'cd /root/maya-1235 && git fetch -q /root/m1235.bundle flash-merge-1235:pc-1235 -f && git reset -q --hard pc-1235 && git log --oneline -1; bash /root/maya-1235-build.sh > /root/maya-1235-build.log 2>&1; grep -nE "error|BUILD EXIT" /root/maya-1235-build.log | head -40 | cut -c1-260'

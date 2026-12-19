#!/usr/bin/env python3
"""pp_serve.py URL TEXTFILE - new prompts of ~2k and ~8k tokens (a nonce first, so nothing is reused) through the
serve, max_tokens 8, then the engine log's 'prompt N tokens' lines tell the time. Prints wall times."""
import json, sys, time, urllib.request, uuid
url, path = sys.argv[1], sys.argv[2]
text = open(path, encoding="utf-8").read()
for n_chars in (3000, 12000, 3000):
    body = {"model": "x", "max_tokens": 8, "temperature": 1.0,
            "messages": [{"role": "user", "content": f"[{uuid.uuid4().hex}]\n" + text[:n_chars] + "\n\n上の文書の題名を一言で。"}],
            "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/chat/completions", json.dumps(body).encode(),
                                                                {"Content-Type": "application/json"}), timeout=1800))
    print(f"chars {n_chars}: prompt {r['usage']['prompt_tokens']} tok, wall {time.time() - t0:.1f} s", flush=True)

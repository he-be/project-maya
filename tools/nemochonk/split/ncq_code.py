"""Code-generation check for the split serve (port 8097): 4 prompts whose answers can be run (check_code.py).
Same output format as ncq_mx.py; the [answer] holds one fenced code block."""
import json, sys, time, urllib.request

URL = "http://127.0.0.1:8097/v1/chat/completions"


def ask(msg, effort="high", max_tokens=8000):
    body = {"model": "nemochonk-flash-mxfp4", "messages": [{"role": "user", "content": msg}],
            "max_tokens": max_tokens, "reasoning_effort": effort, "stream": False}
    t = time.time()
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=3600))
    m = r["choices"][0]["message"]
    tm = r.get("timings", {})
    print("=== %s | effort=%s | %.1fs | gen %.2f tok/s n=%s | prompt %s tok %.0f ms | finish=%s" % (
        msg[:40].replace("\n", " "), effort, time.time() - t, tm.get("predicted_per_second", 0), tm.get("predicted_n"),
        tm.get("prompt_n"), tm.get("prompt_ms", 0), r["choices"][0].get("finish_reason")))
    print("[reasoning]", (m.get("reasoning_content") or ""))
    print("[answer]", (m.get("content") or ""))
    print(flush=True)


ONLY = " Reply with only one fenced code block, no tests, no explanation."
qs = [
    ("Write a Python class LRUCache(capacity) with get(key) -> value or -1 and put(key, value), both O(1). "
     "Do not use OrderedDict or functools; use a dict and a doubly linked list." + ONLY, "high"),
    ("Pythonで、文字列の中の全角カタカナ (ァ〜ヶ) だけをひらがなに変換する関数 kata2hira(s: str) -> str を書いてください。"
     "長音記号「ー」やそれ以外の文字はそのまま残します。コードブロック1つだけで答えてください (テストや説明は不要)。", "high"),
    ("Write a complete C++17 program that reads integers from standard input until EOF and prints their median "
     "(the mean of the two middle values when the count is even, printed with exactly one digit after the decimal "
     "point; print \"empty\" when there are none)." + ONLY, "high"),
    ("Write a Python function parse_duration(s: str) -> int that turns strings like \"1h30m\", \"45s\", \"2h5s\" "
     "or \"10m\" into seconds and raises ValueError for anything else (empty string, unknown unit, repeated unit, "
     "units out of the order h, m, s, or a number without a unit)." + ONLY, "high"),
]
for q, e in qs:
    ask(q, e)

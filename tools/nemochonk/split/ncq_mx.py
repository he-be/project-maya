import json, sys, time, urllib.request

URL = "http://127.0.0.1:8097/v1/chat/completions"


def ask(msg, effort="high", max_tokens=3000):
    body = {"model": "nemochonk-flash-mxfp4", "messages": [{"role": "user", "content": msg}],
            "max_tokens": max_tokens, "reasoning_effort": effort, "stream": False}
    t = time.time()
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=3600))
    m = r["choices"][0]["message"]
    tm = r.get("timings", {})
    print("=== %s | effort=%s | %.1fs | gen %.2f tok/s n=%s | prompt %s tok %.0f ms | finish=%s" % (
        msg[:40], effort, time.time() - t, tm.get("predicted_per_second", 0), tm.get("predicted_n"),
        tm.get("prompt_n"), tm.get("prompt_ms", 0), r["choices"][0].get("finish_reason")))
    print("[reasoning]", (m.get("reasoning_content") or ""))
    print("[answer]", (m.get("content") or ""))
    print(flush=True)


qs = [
    ("Explain in three short sentences why the sky is blue.", "none"),
    ("日本の三大祭りを3つ挙げて、それぞれ一文で説明してください。", "high"),
    ("「猫に小判」の意味を説明し、使い方の例文を一つ作ってください。", "high"),
    ("日本の三大祭りを3つ挙げて、それぞれ一文で説明してください。", "none"),
    ("「猫に小判」の意味を説明し、使い方の例文を一つ作ってください。", "none"),
]
for q, e in qs:
    ask(q, e)

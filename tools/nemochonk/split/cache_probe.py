#!/usr/bin/env python3
"""cache_probe.py URL ENGINE_LOG [OUT_DIR] - pi-like conversations with pictures against the serve, and for every request
how much of the prompt the engine reused (the engine log's "nemochonk serve: prompt N tokens (M reused" line) next to
the least it should have reused. A row marked NG is a hole. Pictures are made here (PIL); answers are printed so a
picture mix-up shows.

Scenarios (each the way pi 1.10 sends it: tool results' pictures as an extra user message
"Attached image(s) from tool result:", the previous reasoning sent back as reasoning_content, tool-call arguments
JSON.stringify'd):
  A  main conversation: picture in the first user turn, text turns, a tool result with a picture, more turns
  B  a side conversation (same system prompt, another picture) - horizontal reuse of the system prompt
  C  back to the main conversation after B
  D  the first turn again with another picture of the same size at the same place: must not reuse past it,
     the answer must name the new picture
  E  the same request again (reuse up to len - 1)
  F  thinking on: a turn, then its continuation with the reasoning sent back
  G  a request cut off by the client mid-answer, then the conversation goes on
  H  many pictures: one more each turn (how many the tower reads per turn)
"""
import io, json, os, sys, time, base64, urllib.request
from PIL import Image, ImageDraw, ImageFont

URL, LOG = sys.argv[1], sys.argv[2]
OUT = sys.argv[3] if len(sys.argv) > 3 else "/tmp/cache_probe"
os.makedirs(OUT, exist_ok=True)
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 90)
COLORS = {"APPLE": "red", "BANANA": "gold", "CHERRY": "darkred", "GRAPE": "purple", "LEMON": "yellow",
          "MELON": "green", "OLIVE": "olive", "PEACH": "pink", "PLUM": "indigo", "KIWI": "brown"}


def picture(word, size=(840, 560)):
    im = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(im)
    d.ellipse((40, 40, 300, 300), fill=COLORS[word])
    d.text((330, 200), word, fill="black", font=FONT)
    b = io.BytesIO()
    im.save(b, "PNG")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}}


SYSTEM = ("You are an expert coding assistant operating inside pi, a coding agent harness. You help users by reading "
          "files, executing commands, editing code, and writing new files.\n\nAvailable tools:\n- read: Read file "
          "contents (text or images)\n- bash: Execute bash commands\n\nGuidelines:\n" +
          "".join(f"- Guideline {i}: be concise, show file paths clearly, prefer small edits, verify the result.\n"
                  for i in range(40)))
TOOLS = [{"type": "function", "function": {"name": "read", "description": "Read a file (text or image).",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]

rows = []


def log_size():
    return os.path.getsize(LOG)


def new_lines(at):
    with open(LOG, "rb") as f:
        f.seek(at)
        return [l.decode("utf-8", "replace") for l in f.read().splitlines()]


def ask(tag, messages, want_min, effort="none", max_tokens=200, cut_after=None, note=""):
    body = {"model": "nemochonk-flash-mxfp4", "messages": messages, "tools": TOOLS, "max_tokens": max_tokens,
            "reasoning_effort": effort, "temperature": 1.0, "stream": cut_after is not None}
    at = log_size()
    t0 = time.time()
    req = urllib.request.Request(URL + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    msg, usage = {"role": "assistant", "content": ""}, {}
    if cut_after is None:
        r = json.load(urllib.request.urlopen(req, timeout=3600))
        m = r["choices"][0]["message"]
        usage = r.get("usage", {})
        msg = {"role": "assistant", "content": m.get("content") or ""}
        if m.get("reasoning_content"):
            msg["reasoning_content"] = m["reasoning_content"]
        if m.get("tool_calls"):
            msg["tool_calls"] = [{"id": c["id"], "type": "function",
                                  "function": {"name": c["function"]["name"],
                                               "arguments": json.dumps(json.loads(c["function"]["arguments"] or "{}"),
                                                                       separators=(",", ":"), ensure_ascii=False)}}
                                 for c in m["tool_calls"]]
    else:
        resp = urllib.request.urlopen(req, timeout=3600)
        while time.time() - t0 < cut_after:
            if not resp.readline():
                break
        resp.close()  # the client goes away mid-answer
        msg = None
    wall = time.time() - t0
    time.sleep(1.5)
    lines = new_lines(at)
    eng = [l for l in lines if "nemochonk serve: prompt" in l]
    tower = sum(1 for l in lines if "vision: picture" in l and "read in" in l)
    n = reused = None
    if eng:
        import re
        m = re.search(r"prompt (\d+) tokens \((\d+) reused\)", eng[0])
        if m:
            n, reused = int(m.group(1)), int(m.group(2))
    if callable(want_min):
        ok = want_min(n, reused)
    else:
        ok = "?" if reused is None or want_min is None else ("ok" if reused >= want_min else "NG")
    rows.append((tag, n, reused, want_min if not callable(want_min) else "fn", ok, round(wall, 1), tower, note))
    ans = "" if msg is None else (msg.get("content") or "") + (" [tool_calls]" if msg.get("tool_calls") else "")
    print(f"{tag:4} n={n} reused={reused} want>={want_min if not callable(want_min) else 'fn'} {ok}  "
          f"{wall:.1f}s tower={tower}  | {ans[:160]!r}", flush=True)
    return msg, n, ans


def follow(msgs, msg, *more):
    """msgs + the assistant's message (tool calls get a tool result each) + more messages."""
    out = msgs + [msg]
    for c in msg.get("tool_calls") or []:
        out.append({"role": "tool", "tool_call_id": c["id"], "content": "(file read)"})
    return out + list(more)


U = lambda *parts: {"role": "user", "content": list(parts) if len(parts) > 1 or not isinstance(parts[0], str) else parts[0]}
T = lambda s: {"type": "text", "text": s}
sysm = {"role": "system", "content": SYSTEM}

# A: main conversation
a = [sysm, U(T("What is in this picture? Answer in one short sentence."), picture("APPLE"))]
m1, n1, _ = ask("A1", a, 0)
a = follow(a, m1, U("What color is the round shape? One word."))
m2, n2, _ = ask("A2", a, n1)
a = follow(a, m2, U("Please read fruit2.png."), {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function",
               "function": {"name": "read", "arguments": "{\"path\":\"fruit2.png\"}"}}]},
           {"role": "tool", "tool_call_id": "call_1", "content": "(see attached image)"},
           U(T("Attached image(s) from tool result:"), picture("BANANA")))
m3, n3, _ = ask("A3", a, n2, note="tool result picture")
a = follow(a, m3, U("Which word is written in the second picture? One word."))
m4, n4, _ = ask("A4", a, n3)
# B: side conversation, same system prompt
b = [sysm, U(T("Name the word in this picture. One word."), picture("CHERRY"))]
ask("B1", b, 1000, note="system prompt reused?")
# C: back to the main one
a = follow(a, m4, U("And the first picture's word? One word."))
ask("C1", a, n4, note="main after a side request")
# D: the first turn with another picture of the same size at the same place
d = [sysm, U(T("What is in this picture? Answer in one short sentence."), picture("GRAPE"))]
_, nd, ansd = ask("D1", d, lambda n, r: ("ok" if r is not None and r < n - 200 else "NG"), note="must say GRAPE")
ask("E1", d, nd - 1, note="same request again")
# F: thinking, reasoning sent back
f = [sysm, U(T("Describe this picture's colors briefly."), picture("LEMON"))]
mf, nf, _ = ask("F1", f, 0, effort="high", max_tokens=800)
f = follow(f, mf, U("Now in Japanese, one sentence."))
ask("F2", f, nf, effort="high", max_tokens=800, note="reasoning_content sent back")
# G: cut off mid-answer, then the conversation goes on
g = a + [U("Write a 300-word story about the two pictures.")]
_, ng, _ = ask("G1", g, n4, max_tokens=1500, cut_after=6, note="client leaves")
g2 = a + [U("Write a 300-word story about the two pictures."), {"role": "assistant", "content": "Once upon a time"},
          U("Stop. Just say OK.")]
ask("G2", g2, n4, note="after the cut")
# H: one more picture each turn
h = [sysm]
nprev = 0
for i, w in enumerate(["MELON", "OLIVE", "PEACH", "PLUM", "KIWI", "APPLE", "BANANA", "CHERRY", "GRAPE", "LEMON"]):
    h.append(U(T(f"Picture {i + 1}. Just say its word."), picture(w)))
    mh, nh, _ = ask(f"H{i + 1}", h, nprev, note=f"{i + 1} pictures")
    h = follow(h, mh)
    nprev = nh

print("\n| req | prompt | reused | want >= | | wall s | tower | note |\n|---|---|---|---|---|---|---|---|")
for r in rows:
    print("| " + " | ".join(str(x) for x in r) + " |")
json.dump(rows, open(os.path.join(OUT, "rows.json"), "w"))

"""Round trips in a split record (MAYA_NC_SPLIT_RECORD): per request op, T, payload/reply bytes and the round trip
the front saw. Compare the decode (T == 1) round trips with the back's own time from a replay (back.ps1 -Replay).
  python rec_stats.py <file.rec>"""
import struct
import sys

import statistics as stt

f = open(sys.argv[1], "rb")
assert f.read(8) == b"NCREC1\x00\x00"
HELLO = 32
f.read(HELLO * 2)
MSG = struct.Struct("<IiiiqQ")      # op a b c pos n
REP = struct.Struct("<iiqQ")        # status a pos n
rows = []
while True:
    h = f.read(MSG.size)
    if len(h) < MSG.size:
        break
    op, a, b, c, pos, n = MSG.unpack(h)
    f.seek(n, 1)
    r = f.read(REP.size)
    st, ra, rpos, rn = REP.unpack(r)
    f.seek(rn, 1)
    (rtt,) = struct.unpack("<q", f.read(8))
    rows.append((op, b, n, rn, rtt / 1e6))
ops = {}
for op, T, n, rn, ms in rows:
    ops.setdefault((op, T if T <= 16 else "big"), []).append((ms, n, rn))
for k, v in sorted(ops.items(), key=lambda kv: str(kv[0])):
    ms = [x[0] for x in v]
    print(f"op {k[0]:2d} T {str(k[1]):>4}: {len(v):4d} req, payload {v[0][1]:>9} B, reply {v[0][2]:>9} B, "
          f"rtt median {stt.median(ms):7.2f} p10 {sorted(ms)[len(ms) // 10]:7.2f} p90 {sorted(ms)[len(ms) * 9 // 10]:7.2f} ms")

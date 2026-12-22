#!/usr/bin/env python3
# per request: hit % of the engine's static VRAM set vs an oracle static set (the request's own most chosen experts,
# same count per layer as the engine) - how far a profile made for that very request would go
#   route_oracle.py TRACE
import importlib.util, os, sys
from collections import Counter, defaultdict
spec = importlib.util.spec_from_file_location("rs", os.path.join(os.path.dirname(os.path.abspath(__file__)), "route_sim.py"))
rs = importlib.util.module_from_spec(spec); spec.loader.exec_module(rs)
n_exp, k, layers, recs = rs.read_trace(sys.argv[1])
first = min(layers)
seg, cur, ind = [], -1, False
for r in recs:
    if r[0] == first:
        if r[3] == 1 and (ind or cur < 0): cur += 1; ind = False
        elif r[3] == 0: ind = True
    seg.append(max(cur, 0))
cnt = defaultdict(Counter)
for r, s in zip(recs, seg):
    if r[3] == 0: cnt[(s, r[0])].update(r[4])
static = {l: {e for e in range(n_exp) if v[2][e] == 0} for l, v in layers.items()}
res = defaultdict(lambda: [0, 0, 0])
for r, s in zip(recs, seg):
    if r[3] != 0: continue
    nb = len(static[r[0]])
    orc = {e for e, _ in cnt[(s, r[0])].most_common(nb)}
    u = set(r[4]); a = res[s]
    a[0] += len(u); a[1] += sum(e in static[r[0]] for e in u); a[2] += sum(e in orc for e in u)
for s in sorted(res):
    a = res[s]; print(f"{s:3d} static {100*a[1]/a[0]:5.1f}%  oracle {100*a[2]/a[0]:5.1f}%")

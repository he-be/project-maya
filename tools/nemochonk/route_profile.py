#!/usr/bin/env python3
# expert profile (MAYA_NC_EXPERT_PROFILE format) from a route trace's decode steps: the experts this very text chose
#   route_profile.py TRACE OUT
import importlib.util, os, sys
from collections import Counter
spec = importlib.util.spec_from_file_location("rs", os.path.join(os.path.dirname(os.path.abspath(__file__)), "route_sim.py"))
rs = importlib.util.module_from_spec(spec); spec.loader.exec_module(rs)
n_exp, k, layers, recs = rs.read_trace(sys.argv[1])
c = Counter()
for li, d, T, kind, ids in recs:
    if kind == 0:
        for e in ids: c[(li, e)] += 1
nl = max(layers) + 1
with open(sys.argv[2], "w") as f:
    f.write(f"nc-expert-profile {nl} {n_exp}\n")
    for (li, e), v in sorted(c.items()):
        f.write(f"{li} {e} {v}\n")
print(f"{sys.argv[2]}: {len(c)} (layer, expert) counts over {len(layers)} layers")

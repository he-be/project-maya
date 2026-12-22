#!/usr/bin/env python3
# Replays a Maya route trace (MAYA_NC_ROUTE_TRACE, "MRT1") through VRAM expert placement policies:
#   static   : the tiers the engine had (tier 0 = VRAM), as recorded in the trace
#   freq     : the most chosen experts of the first part of the trace (decode steps), per device, tested on the rest
#   classlru : llama.cpp's MoE cache (src/llama-moe-cache.cpp moe_cache_lru, CRF half-life 128 tokens, 8 classes),
#              ported from llama.cpp scripts/moe-cache-tune.py (MIT); the slots start filled with the static set.
#              share F: once full, the misses with the lowest CRF (a share F of them) stay on the CPU, the others are
#              copied into the cache (counted as uploads). async: every miss is computed on the CPU this step, and the
#              copied ones are hits from the next step on (the copy runs in the background).
# Counts are on the decode/verify steps (kind 0) after --skip tokens; a step of T tokens counts each distinct expert
# once (the RAM read) and each (token, expert) pair (the CPU work).
#   route_sim.py TRACE [--skip N] [--train-frac 0.5] [--shares 0,0.5,0.8,0.9,0.95,0.98]
import argparse
import math
import struct
import sys
from collections import defaultdict


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def read_trace(path):
    data = open(path, "rb").read()
    if data[:4] != b"MRT1":
        sys.exit(f"{path}: not a route trace")
    n_exp, k = struct.unpack_from("<2I", data, 4)
    pos = 12
    layers = {}   # layer -> (device, expert bytes, tiers)
    recs = []     # (layer, device, T, kind, ids tuple)
    n = len(data)
    while pos + 16 <= n:
        a = struct.unpack_from("<i", data, pos)[0]
        if a == -1:
            if pos + 12 + 8 + n_exp > n:
                break
            _, li, dev = struct.unpack_from("<3i", data, pos)
            eb = struct.unpack_from("<Q", data, pos + 12)[0]
            tiers = data[pos + 20: pos + 20 + n_exp]
            layers[li] = (dev, eb, bytes(tiers))
            pos += 20 + n_exp
            continue
        li, dev, T, kind = struct.unpack_from("<4i", data, pos)
        m = T * k
        if pos + 16 + 4 * m > n:
            break
        ids = struct.unpack_from(f"<{m}i", data, pos + 16)
        recs.append((li, dev, T, kind, ids))
        pos += 16 + 4 * m
    return n_exp, k, layers, recs


class ClassLRU:
    """moe_cache_lru of llama.cpp, one per device over the layers of the device"""
    N_CLASS = 8
    CRF_HALF_LIFE = 128.0

    def __init__(self, layers, n_expert, n_slots):
        self.n_expert = n_expert
        self.n_slots = n_slots
        self.slot_map = {il: [n_slots] * n_expert for il in layers}
        self.key_of = [-1] * n_slots
        self.prev = [s - 1 for s in range(n_slots)]
        self.next = [s + 1 if s + 1 < n_slots else -1 for s in range(n_slots)]
        self.head = [0] + [-1] * (self.N_CLASS - 1)
        self.tail = [n_slots - 1] + [-1] * (self.N_CLASS - 1)
        self.list_of = [0] * n_slots
        self.n_filled = 0
        self.crf = {}
        self.last_use = {}
        self.clock = {il: 0 for il in layers}
        self.sel = set()
        self.sel_layer = -1

    def preload(self, keys):
        for key in keys[: self.n_slots]:
            s = self.n_filled
            self.key_of[s] = key
            self.slot_map[key // self.n_expert][key % self.n_expert] = s
            self.last_use[key] = 0
            self.n_filled += 1

    def move(self, s, c):
        frm = self.list_of[s]
        if frm == c and s == self.tail[frm]:
            return
        prev, nxt, head, tail = self.prev, self.next, self.head, self.tail
        if prev[s] >= 0:
            nxt[prev[s]] = nxt[s]
        else:
            head[frm] = nxt[s]
        if nxt[s] >= 0:
            prev[nxt[s]] = prev[s]
        else:
            tail[frm] = prev[s]
        prev[s] = tail[c]
        nxt[s] = -1
        if tail[c] >= 0:
            nxt[tail[c]] = s
        else:
            head[c] = s
        tail[c] = s
        self.list_of[s] = c

    def class_of(self, key):
        return min(self.N_CLASS - 1, int(math.log2(self.crf[key])))

    def use(self, il, key):
        crf = self.crf.get(key, 0.0)
        if crf:
            crf *= 2.0 ** (-(self.clock[il] - self.last_use[key]) / self.CRF_HALF_LIFE)
        self.crf[key] = crf + 1.0
        self.last_use[key] = self.clock[il]

    def victim(self, il):
        res, res_score = -1, -1.0
        for c in range(self.N_CLASS):
            s = self.head[c]
            while s >= 0:
                key = self.key_of[s]
                if not (key >= 0 and key // self.n_expert == il and (key % self.n_expert) in self.sel):
                    break
                s = self.next[s]
            if s < 0:
                continue
            key = self.key_of[s]
            if key < 0:
                return s
            score = math.ldexp(float(self.clock[key // self.n_expert] - self.last_use[key]), -c)
            if score > res_score:
                res, res_score = s, score
        return res

    def step(self, il, uniq, n_tokens, share, acc, async_copy):
        """returns (hits, misses computed on the CPU, uploads)"""
        slots = self.slot_map[il]
        n_slots = self.n_slots
        self.sel = set(uniq)
        hits, misses = 0, []
        for e in uniq:
            key = il * self.n_expert + e
            self.use(il, key)
            s = slots[e]
            if s < n_slots:
                hits += 1
                self.move(s, self.class_of(key))
            else:
                misses.append(e)
        n_cpu = 0
        if misses and share > 0.0 and self.n_filled == n_slots:
            v = len(misses) * share + acc[il]
            n_cpu = min(int(v), len(misses))
            acc[il] = v - int(v)
        misses.sort(key=lambda e: (self.crf[il * self.n_expert + e], e))
        cpu_only, copied = misses[:n_cpu], misses[n_cpu:]
        for e in sorted(copied):
            s = self.victim(il)
            if s < 0:
                cpu_only.append(e)
                continue
            key = self.key_of[s]
            if key >= 0:
                self.slot_map[key // self.n_expert][key % self.n_expert] = n_slots
            else:
                self.n_filled += 1
            key = il * self.n_expert + e
            self.key_of[s] = key
            slots[e] = s
            self.move(s, self.class_of(key))
        n_up = len(misses) - len(cpu_only)
        self.clock[il] += n_tokens
        # async: the copied experts are computed on the CPU this step too
        return hits, (len(misses) if async_copy else len(cpu_only)), n_up


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--skip", type=int, default=256, help="decode tokens not counted at the start")
    ap.add_argument("--train-frac", type=float, default=0.5)
    ap.add_argument("--shares", default="0,0.5,0.8,0.9,0.95,0.98")
    ap.add_argument("--names", default="", help="request names, comma separated")
    ap.add_argument("--prompt-crf", action="store_true", help="prompt steps also update the CRF (not counted)")
    args = ap.parse_args()

    n_exp, k, layers, recs = read_trace(args.trace)
    devs = sorted({d for d, _, _ in layers.values()})
    dev_layers = {d: sorted(l for l, v in layers.items() if v[0] == d) for d in devs}
    budget = {d: sum(layers[l][2].count(0) for l in dev_layers[d]) for d in devs}
    dec = [r for r in recs if r[3] == 0]
    first = min(dev_layers[d][0] for d in devs)
    # tokens: T of the first layer's decode records
    tok_total = sum(r[2] for r in dec if r[0] == first)
    print(f"trace {args.trace}: {len(layers)} layers, devices {devs}, experts {n_exp} x top-{k}, "
          f"{len(recs)} records ({len(dec)} decode), decode tokens {tok_total}, "
          f"steps {sum(1 for r in dec if r[0] == first)}")
    for d in devs:
        eb = layers[dev_layers[d][0]][1]
        print(f"  device {d}: layers {dev_layers[d][0]}..{dev_layers[d][-1]} ({len(dev_layers[d])}), VRAM experts "
              f"{budget[d]} of {len(dev_layers[d]) * n_exp} ({100.0 * budget[d] / (len(dev_layers[d]) * n_exp):.1f}%), "
              f"{eb / 2**20:.1f} MiB each")

    # token position of each record (by the first layer's decode records)
    pos, t = [], 0
    for r in recs:
        if r[3] == 0 and r[0] == first:
            t += r[2]
        pos.append(t)
    train_end = int(tok_total * args.train_frac)
    seg, cur, in_dec = [], -1, False
    for r in recs:
        if r[0] == first:
            if r[3] == 1 and (in_dec or cur < 0):
                cur += 1; in_dec = False
            elif r[3] == 0:
                in_dec = True
        seg.append(max(cur, 0))
    n_seg = max(seg) + 1
    names = args.names.split(",") if args.names else [str(i) for i in range(n_seg)]
    per_req = {}  # policy -> seg -> [uniq, hit]

    def counter():
        return defaultdict(lambda: [0, 0, 0, 0, 0])  # dev -> uniq, hit_uniq, pairs, hit_pairs, uploads

    def report(name, c, ntok, extra=""):
        parts = []
        for d in devs:
            u, hu, p, hp, up = c[d]
            parts.append(f"d{d} {100.0 * hu / max(u, 1):5.1f}% / {100.0 * hp / max(p, 1):5.1f}%"
                         + (f" up {up / max(ntok, 1):5.1f}/tok" if up else ""))
        u = sum(c[d][0] for d in devs); hu = sum(c[d][1] for d in devs)
        cpu_u = sum(c[d][0] - c[d][1] for d in devs)
        print(f"  {name:<26} all {100.0 * hu / max(u, 1):5.1f}%  CPU experts/tok {cpu_u / max(ntok, 1):6.1f}  | "
              + " | ".join(parts) + extra)

    def run_static(sets, lo, hi, name):
        c = counter(); ntok = 0
        for r, p in zip(recs, pos):
            li, d, T, kind, ids = r
            if kind != 0 or p <= lo or p > hi:
                continue
            if li == first:
                ntok += T
            s = sets[li]
            uniq = set(ids)
            cc = c[d]
            cc[0] += len(uniq); cc[1] += sum(1 for e in uniq if e in s)
            cc[2] += len(ids); cc[3] += sum(1 for e in ids if e in s)
        report(name, c, ntok)
        return c

    static_sets = {l: {e for e in range(n_exp) if v[2][e] == 0} for l, v in layers.items()}
    st = per_req.setdefault("static", defaultdict(lambda: [0, 0]))
    for r, sg in zip(recs, seg):
        if r[3] == 0:
            u = set(r[4]); st[sg][0] += len(u); st[sg][1] += sum(1 for e in u if e in static_sets[r[0]])
    print(f"\nall decode tokens after {args.skip} (hit rate: distinct experts per step / (token, expert) pairs)")
    run_static(static_sets, args.skip, 1 << 62, "static (engine)")

    # freq: train on [skip, train_end], test on (train_end, end]
    cnt = defaultdict(int)
    for r, p in zip(recs, pos):
        if r[3] == 0 and args.skip < p <= train_end:
            for e in r[4]:
                cnt[(r[0], e)] += 1

    def freq_sets(per_layer):
        sets = {l: set() for l in layers}
        for d in devs:
            if per_layer:
                for l in dev_layers[d]:
                    nb = layers[l][2].count(0)
                    top = sorted(range(n_exp), key=lambda e: -cnt[(l, e)])[:nb]
                    sets[l].update(top)
            else:
                keys = sorted(((l, e) for l in dev_layers[d] for e in range(n_exp)), key=lambda x: -cnt[x])
                for l, e in keys[: budget[d]]:
                    sets[l].add(e)
        return sets

    print(f"\ntest part: decode tokens {train_end}..{tok_total} (freq = counts of tokens {args.skip}..{train_end})")
    run_static(static_sets, train_end, 1 << 62, "static (engine)")
    run_static(freq_sets(True), train_end, 1 << 62, "freq, per layer as now")
    run_static(freq_sets(False), train_end, 1 << 62, "freq, pooled per device")

    print(f"\nclassLRU (llama.cpp), starts with the static set, counted after {args.skip} tokens")
    for async_copy in (False, True):
        for share in [float(x) for x in args.shares.split(",")]:
            caches = {}
            for d in devs:
                cl = ClassLRU(dev_layers[d], n_exp, budget[d])
                cl.preload([l * n_exp + e for l in dev_layers[d] for e in sorted(static_sets[l])])
                caches[d] = cl
            acc = defaultdict(float)
            c = counter(); ntok = 0; c_test = counter(); ntok_test = 0
            pr = per_req.setdefault(f"{'async' if async_copy else 'sync'} {share:.2f}", defaultdict(lambda: [0, 0]))
            for r, p, sg in zip(recs, pos, seg):
                li, d, T, kind, ids = r
                cl = caches[d]
                if kind != 0:
                    if args.prompt_crf:
                        for e in set(ids):
                            cl.use(li, li * n_exp + e)
                        cl.clock[li] += T
                    continue
                uniq = list(dict.fromkeys(ids))
                slots = cl.slot_map[li]
                hit_pairs = sum(1 for e in ids if slots[e] < cl.n_slots)
                h, ncpu, nup = cl.step(li, uniq, T, share, acc, async_copy)
                if async_copy:
                    h_eff = h
                else:
                    h_eff = len(uniq) - ncpu   # uploaded misses run on the GPU after the copy
                pr[sg][0] += len(uniq); pr[sg][1] += h_eff
                for cc, cond in ((c, p > args.skip), (c_test, p > train_end)):
                    if cond:
                        cc[d][0] += len(uniq); cc[d][1] += h_eff
                        cc[d][2] += len(ids); cc[d][3] += hit_pairs
                        cc[d][4] += nup
                if li == first:
                    if p > args.skip:
                        ntok += T
                    if p > train_end:
                        ntok_test += T
            tag = f"{'async' if async_copy else 'sync'} share {share:.2f}"
            report(tag, c, ntok)
            report("  (test part)", c_test, ntok_test)

    print("\nper request, hit % of distinct experts (all decode steps, cache state carried over)")
    keys = list(per_req)
    print("  " + f"{'':<6}" + "".join(f"{k:>12}" for k in keys))
    for sg in range(n_seg):
        nm = names[sg] if sg < len(names) else str(sg)
        print("  " + f"{nm:<6}" + "".join(f"{100.0 * per_req[k][sg][1] / max(per_req[k][sg][0], 1):12.1f}" for k in keys))


if __name__ == "__main__":
    main()

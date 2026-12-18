#!/usr/bin/env python3
"""Slice a (possibly multi-shard) GGUF to the trunk layers one process of a network layer split needs.

  slice_gguf.py <shard-00001.gguf> <lo> <hi> <out.gguf | ->  [--no-globals]

Keeps every non-"blk." tensor (embedding, head) unless --no-globals, and blk.<i>.* for lo <= i < hi; drops the rest
(including the MTP block). Metadata is copied as is, except the split.* keys (the output is one file). Standard
library only; "-" writes to stdout so the slice can be streamed to the other machine.
"""
import os
import re
import struct
import sys

T_STRING, T_ARRAY = 8, 9
SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


class Reader:
    def __init__(self, f):
        self.f = f

    def u32(self):
        return struct.unpack("<I", self.f.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.f.read(8))[0]

    def raw(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError
        return b

    def string(self):
        n = self.u64()
        return self.raw(n)

    def value_raw(self, t):
        """The value's bytes as stored (for copying)."""
        if t in SCALAR:
            return self.raw(SCALAR[t])
        if t == T_STRING:
            s = self.string()
            return struct.pack("<Q", len(s)) + s
        if t == T_ARRAY:
            et = self.u32()
            n = self.u64()
            out = [struct.pack("<IQ", et, n)]
            if et in SCALAR:
                out.append(self.raw(SCALAR[et] * n))
            else:
                for _ in range(n):
                    out.append(self.value_raw(et))
            return b"".join(out)
        raise ValueError(f"unknown GGUF value type {t}")


def read_shard(path):
    f = open(path, "rb")
    r = Reader(f)
    if r.raw(4) != b"GGUF":
        raise ValueError(f"{path}: not a GGUF file")
    version = r.u32()
    n_tensors = r.u64()
    n_kv = r.u64()
    kvs = []
    align = 32
    for _ in range(n_kv):
        key = r.string()
        t = r.u32()
        val = r.value_raw(t)
        if key == b"general.alignment":
            align = struct.unpack("<I", val[:4])[0]
        kvs.append((key, t, val))
    tensors = []
    for _ in range(n_tensors):
        name = r.string()
        nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        typ = r.u32()
        off = r.u64()
        tensors.append([name, dims, typ, off, 0])
    pos = f.tell()
    data_start = (pos + align - 1) // align * align
    size = os.path.getsize(path)
    order = sorted(range(len(tensors)), key=lambda i: tensors[i][3])
    for k, i in enumerate(order):
        end = tensors[order[k + 1]][3] if k + 1 < len(order) else size - data_start
        tensors[i][4] = end - tensors[i][3]
    f.close()
    return version, kvs, tensors, data_start, align


def shard_paths(first):
    m = re.match(r"(.*)-00001-of-(\d{5})\.gguf$", first)
    if not m:
        return [first]
    n = int(m.group(2))
    return [f"{m.group(1)}-{i:05d}-of-{n:05d}.gguf" for i in range(1, n + 1)]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    no_globals = "--no-globals" in sys.argv
    if len(args) != 4:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    first, lo, hi, out = args[0], int(args[1]), int(args[2]), args[3]
    paths = shard_paths(first)
    version, kvs, _, _, align = read_shard(paths[0])
    keep = []  # (shard index, name, dims, type, src offset, padded size, data_start)
    for si, p in enumerate(paths):
        _, _, tensors, data_start, a = read_shard(p)
        if a != align:
            raise ValueError("shards disagree on alignment")
        for name, dims, typ, off, size in tensors:
            n = name.decode()
            mm = re.match(r"blk\.(\d+)\.", n)
            if mm:
                if not (lo <= int(mm.group(1)) < hi):
                    continue
            elif no_globals:
                continue
            keep.append((si, name, dims, typ, off, size, data_start))
    kvs = [kv for kv in kvs if not kv[0].startswith(b"split.")]

    head = [b"GGUF", struct.pack("<IQQ", version, len(keep), len(kvs))]
    for key, t, val in kvs:
        head += [struct.pack("<Q", len(key)), key, struct.pack("<I", t), val]
    new_off = 0
    for si, name, dims, typ, off, size, ds in keep:
        head += [struct.pack("<Q", len(name)), name, struct.pack("<I", len(dims))]
        head += [struct.pack("<Q", d) for d in dims]
        head += [struct.pack("<IQ", typ, new_off)]
        new_off += size  # padded sizes are multiples of the alignment
    hb = b"".join(head)
    pad = (-len(hb)) % align
    total = len(hb) + pad + new_off
    print(f"slice_gguf: {len(keep)} tensors, layers {lo}-{hi - 1}, {total / 2**30:.2f} GiB", file=sys.stderr)

    dst = sys.stdout.buffer if out == "-" else open(out, "wb")
    dst.write(hb + b"\0" * pad)
    files = [open(p, "rb") for p in paths]
    chunk = 64 << 20
    done = 0
    for si, name, dims, typ, off, size, ds in keep:
        src = files[si]
        src.seek(ds + off)
        left = size
        while left > 0:
            b = src.read(min(chunk, left))
            if not b:
                raise EOFError(f"short read in {name.decode()}")
            dst.write(b)
            left -= len(b)
        done += size
    dst.flush()
    if out != "-":
        dst.close()
    print(f"slice_gguf: wrote {(len(hb) + pad + done) / 2**30:.2f} GiB", file=sys.stderr)


if __name__ == "__main__":
    main()

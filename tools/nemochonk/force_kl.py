#!/usr/bin/env python3
# KL(a || b) between two MAYA_NC_FORCE_DUMP files (float32 logits rows of n_vocab), and the share of equal argmax
#   force_kl.py A B [n_vocab]
import sys
import numpy as np
nv = int(sys.argv[3]) if len(sys.argv) > 3 else 262144
a = np.fromfile(sys.argv[1], dtype=np.float32); b = np.fromfile(sys.argv[2], dtype=np.float32)
n = min(a.size, b.size) // nv
a = a[: n * nv].reshape(n, nv).astype(np.float64); b = b[: n * nv].reshape(n, nv).astype(np.float64)
def lsm(x):
    m = x.max(1, keepdims=True); return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))
la, lb = lsm(a), lsm(b)
kl = (np.exp(la) * (la - lb)).sum(1)
print(f"rows {n}: KL mean {kl.mean():.5f} max {kl.max():.4f}, top-1 equal {100.0 * (a.argmax(1) == b.argmax(1)).mean():.1f}%")

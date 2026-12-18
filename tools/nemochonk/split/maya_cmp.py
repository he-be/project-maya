"""Maya teacher-forced dumps (MAYA_NC_DUMP_ALL=1 --dump-logits) against each other, over the second half of the chunk
(as llama-perplexity does).
  python maya_cmp.py <ids> <ref.bin> [<other.bin>] [seg=N]
-> PPL of each; with other: KL(ref||other) mean / p99 / max and top-1 agreement. seg=N: the ids are chunks of N tokens
run as one sequence; report each chunk's second half on its own."""
import sys
import numpy as np


def load(path, n):
    with open(path, "rb") as f:
        nv, _ = np.frombuffer(f.read(8), dtype=np.uint32)
        d = np.fromfile(f, dtype=np.float32)
    return d[: (n - 1) * int(nv)].reshape(n - 1, int(nv))


def logsm(x):
    x = x.astype(np.float64)
    m = x.max(1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))


args = [x for x in sys.argv[1:] if not x.startswith("seg=")]
seg = next((int(x[4:]) for x in sys.argv[1:] if x.startswith("seg=")), 0)
ids = np.array([int(t) for t in open(args[0]).read().replace(",", " ").split()])
n = len(ids)
A = load(args[1], n)
B = load(args[2], n) if len(args) > 2 else None
spans = [(s0 + seg // 2, s0 + seg - 1) for s0 in range(0, n, seg)] if seg else [(n // 2, n - 1)]
for lo, hi in spans:  # rows lo..hi-1 predict ids lo+1..hi
    tgt = ids[lo + 1:hi + 1]
    r = np.arange(len(tgt))
    a = logsm(A[lo:hi])
    line = f"[{lo}:{hi}] ref PPL {np.exp(-a[r, tgt].mean()):.4f}"
    if B is not None:
        b = logsm(B[lo:hi])
        kl = (np.exp(a) * (a - b)).sum(1)
        line += (f"  other PPL {np.exp(-b[r, tgt].mean()):.4f}  KL mean {kl.mean():.6f} p99 {np.percentile(kl, 99):.6f}"
                 f" max {kl.max():.6f}  top1 {(a.argmax(1) == b.argmax(1)).mean() * 100:.2f}%")
    print(line)

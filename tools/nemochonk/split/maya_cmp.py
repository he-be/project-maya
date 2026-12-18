"""Maya teacher-forced dumps (MAYA_NC_DUMP_ALL=1 --dump-logits) against each other, over the second half of the chunk
(as llama-perplexity does).
  python maya_cmp.py <ids> <ref.bin> [<other.bin>]
-> PPL of each; with other: KL(ref||other) mean / p99 / max and top-1 agreement."""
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


ids = np.array([int(t) for t in open(sys.argv[1]).read().replace(",", " ").split()])
n = len(ids)
lo = n // 2
tgt = ids[lo + 1:]
r = np.arange(len(tgt))
a = logsm(load(sys.argv[2], n)[lo:])
print(f"ref   PPL {np.exp(-a[r, tgt].mean()):.4f}  ({len(tgt)} tokens)")
if len(sys.argv) > 3:
    b = logsm(load(sys.argv[3], n)[lo:])
    kl = (np.exp(a) * (a - b)).sum(1)
    print(f"other PPL {np.exp(-b[r, tgt].mean()):.4f}")
    print(f"KL mean {kl.mean():.6f}  p99 {np.percentile(kl, 99):.6f}  max {kl.max():.6f}  "
          f"top1 {(a.argmax(1) == b.argmax(1)).mean() * 100:.2f}%")

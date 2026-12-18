"""Compare Maya's teacher-forced logits against a llama-perplexity --kl-divergence-base file.

  python kl_compare.py ids  <llama-base.bin> <out_prefix> [bos_id]   -> writes <out_prefix>-c<k>.ids (one per chunk)
  python kl_compare.py cmp  <llama-base.bin> <maya-c0.bin> [<maya-c1.bin> ...]

The llama file: "_logits_", int32 n_ctx, int32 n_vocab, int32 n_chunk, int32 tokens[n_chunk*n_ctx], then per chunk
(n_ctx-1-n_ctx/2) rows of nv = 2*((n_vocab+1)/2)+4 uint16: float scale, float min_log_prob, then quantized log-probs.
Row j of chunk c is the distribution after token (c*n_ctx + n_ctx/2 + j), predicting the next one.
Maya's dump (MAYA_NC_DUMP_ALL=1 --dump-logits): uint32 n_vocab, uint32 0, then float32 rows for positions 0..n-2 (all
prompt positions but the last), then the last prompt row and any generated rows.
"""
import sys
import numpy as np


def read_base(path):
    with open(path, "rb") as f:
        assert f.read(8) == b"_logits_"
        n_ctx, n_vocab, n_chunk = np.frombuffer(f.read(12), dtype=np.int32)
        toks = np.frombuffer(f.read(4 * n_chunk * n_ctx), dtype=np.int32).reshape(n_chunk, n_ctx)
        nv = 2 * ((n_vocab + 1) // 2) + 4
        rows = n_ctx - 1 - n_ctx // 2
        data = np.fromfile(f, dtype=np.uint16)
    data = data[: n_chunk * rows * nv].reshape(n_chunk, rows, nv)
    return int(n_ctx), int(n_vocab), int(n_chunk), toks, data


def base_logprobs(row, n_vocab):
    hdr = row[:4].copy().view(np.float32)
    scale, min_lp = float(hdr[0]), float(hdr[1])
    q = row[4 : 4 + n_vocab].astype(np.float32)
    lp = min_lp + scale * q
    # entries stored as 0 were clamped at (max logit - 16); counting all of them at that level puts several percent of
    # the mass on the tail, so drop them (p = 0) and renormalize
    lp[row[4 : 4 + n_vocab] == 0] = -np.inf
    return lp


def maya_rows(path, n_vocab, first, count):
    with open(path, "rb") as f:
        hdr = np.frombuffer(f.read(8), dtype=np.uint32)
        assert int(hdr[0]) == n_vocab, (hdr, n_vocab)
        f.seek(8 + 4 * n_vocab * first)
        a = np.fromfile(f, dtype=np.float32, count=n_vocab * count)
    return a.reshape(count, n_vocab)


def log_softmax(x):
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))


def main():
    mode = sys.argv[1]
    n_ctx, n_vocab, n_chunk, toks, data = read_base(sys.argv[2])
    if mode == "ids":
        bos = int(sys.argv[4]) if len(sys.argv) > 4 else None
        for c in range(n_chunk):
            t = toks[c].copy()
            if bos is not None:
                t[0] = bos
            with open(f"{sys.argv[3]}-c{c}.ids", "w") as f:
                f.write(",".join(str(int(x)) for x in t))
        print(f"n_ctx {n_ctx} n_vocab {n_vocab} n_chunk {n_chunk}")
        return
    first = n_ctx // 2
    rows = n_ctx - 1 - first
    kls, top1, nll_b, nll_m = [], [], [], []
    for c, mp in enumerate(sys.argv[3:]):
        m = log_softmax(maya_rows(mp, n_vocab, first, rows).astype(np.float64))
        for j in range(rows):
            b = base_logprobs(data[c, j], n_vocab).astype(np.float64)
            b = b - np.log(np.exp(b - b.max()).sum()) - b.max()  # renormalize after dequantization
            pb = np.exp(b)
            ok = pb > 0
            kls.append(float((pb[ok] * (b[ok] - m[j][ok])).sum()))
            top1.append(int(b.argmax()) == int(m[j].argmax()))
            nxt = int(toks[c, first + j + 1])
            nll_b.append(-b[nxt])
            nll_m.append(-m[j, nxt])
    kls = np.array(kls)
    print(f"positions {len(kls)}  KL(llama||maya) mean {kls.mean():.5f}  median {np.median(kls):.5f}  "
          f"p99 {np.percentile(kls, 99):.4f}  max {kls.max():.4f}")
    print(f"top-1 agreement {100 * np.mean(top1):.2f}%")
    print(f"PPL llama {np.exp(np.mean(nll_b)):.4f}  maya {np.exp(np.mean(nll_m)):.4f}")


if __name__ == "__main__":
    main()

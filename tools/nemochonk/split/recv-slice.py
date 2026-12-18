# PC side of send-slice.sh: receive a sliced GGUF over the 5GbE link from llm-server (10.0.0.3:5153).
#   python recv-slice.py <out.gguf> [host] [port]
import socket, sys, time

out = sys.argv[1]
host = sys.argv[2] if len(sys.argv) > 2 else "10.0.0.3"
port = int(sys.argv[3]) if len(sys.argv) > 3 else 5153
s = socket.create_connection((host, port))
s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
n, t0 = 0, time.time()
with open(out, "wb", buffering=64 << 20) as f:
    while True:
        b = s.recv(16 << 20)
        if not b:
            break
        f.write(b)
        n += len(b)
dt = time.time() - t0
print(f"received {n} bytes ({n / 2**30:.2f} GiB) in {dt:.0f} s, {n / dt / 1e6:.0f} MB/s")

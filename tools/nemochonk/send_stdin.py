# send stdin to the first client that connects (bind address and port as arguments); for streaming a slice over the 5GbE link
import socket, sys
s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind((sys.argv[1], int(sys.argv[2]))); s.listen(1)
c, peer = s.accept(); n = 0
while True:
    b = sys.stdin.buffer.read(16 << 20)
    if not b: break
    c.sendall(b); n += len(b)
c.close(); print(f"sent {n} bytes to {peer}", file=sys.stderr)

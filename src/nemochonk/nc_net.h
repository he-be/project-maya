// flash-local: a minimal blocking TCP channel for the network layer split (one front process, one back process).
// Linux and Windows (Winsock). Every message is a fixed header plus an optional payload.
#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <winsock2.h>
#    include <ws2tcpip.h>
#    pragma comment(lib, "ws2_32.lib")
#else
#    include <arpa/inet.h>
#    include <netdb.h>
#    include <netinet/in.h>
#    include <netinet/tcp.h>
#    include <sys/socket.h>
#    include <unistd.h>
#endif

namespace nc {
namespace net {

#if defined(_WIN32)
using sock_t = SOCKET;
static constexpr sock_t kBad = INVALID_SOCKET;
inline void close_sock(sock_t s) { closesocket(s); }
inline void net_init() {
    static bool done = false;
    if (!done) {
        WSADATA w;
        if (WSAStartup(MAKEWORD(2, 2), &w) != 0) { throw std::runtime_error("net: WSAStartup failed"); }
        done = true;
    }
}
#else
using sock_t = int;
static constexpr sock_t kBad = -1;
inline void close_sock(sock_t s) { ::close(s); }
inline void net_init() {}
#endif

enum class op : uint32_t {
    hello = 0x4e434831u,  // 'NCH1'
    seq_new = 1,
    seq_free,
    seq_clear,
    seq_copy,
    rp_take,
    rp_free,
    seq_restore,
    window_keep,
    run,
    bye,
    seq_save,   // flash-local: the back keeps its part of a sequence's state under a handle (reply: 8-byte handle)
    seq_load,   // a: seq, pos: handle
    rp_save,    // b: the front's rp id (reply: 8-byte handle)
    rp_load,    // b: the front's new rp id, pos: handle
};

#pragma pack(push, 1)
struct msg_head {
    uint32_t op = 0;
    int32_t a = 0;    // seq / src
    int32_t b = 0;    // dst / rp / T
    int32_t c = 0;    // flags
    int64_t pos = 0;  // pos0 / keep_len
    uint64_t n = 0;   // payload bytes
};
struct reply_head {
    int32_t status = 0;  // 0 ok; otherwise the payload is an error message
    int32_t a = 0;
    int64_t pos = 0;
    uint64_t n = 0;
};
struct hello_body {
    uint32_t split_lo = 0, split_hi = 0, split_total = 0;
    uint32_t n_embd = 0, hc_mult = 0, n_vocab = 0;
    uint32_t batch_max = 0, reserved = 0;
};
#pragma pack(pop)

class channel {
  public:
    channel() = default;
    channel(const channel &) = delete;
    channel & operator=(const channel &) = delete;
    ~channel() { close(); }

    bool open() const { return s_ != kBad; }
    void close() {
        if (s_ != kBad) { close_sock(s_); s_ = kBad; }
    }

    // Front: listen on port and wait for the back to connect.
    void accept_one(int port) {
        net_init();
        sock_t ls = ::socket(AF_INET, SOCK_STREAM, 0);
        if (ls == kBad) { throw std::runtime_error("net: socket failed"); }
        int one = 1;
        setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char *>(&one), sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
        addr.sin_port = htons((uint16_t) port);
        if (::bind(ls, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 || ::listen(ls, 1) != 0) {
            close_sock(ls);
            throw std::runtime_error("net: cannot listen on port " + std::to_string(port));
        }
        sockaddr_in peer{};
        socklen_t pl = sizeof(peer);
        s_ = ::accept(ls, reinterpret_cast<sockaddr *>(&peer), &pl);
        close_sock(ls);
        if (s_ == kBad) { throw std::runtime_error("net: accept failed"); }
        char ip[64] = {0};
        inet_ntop(AF_INET, &peer.sin_addr, ip, sizeof(ip));
        peer_ = std::string(ip) + ":" + std::to_string(ntohs(peer.sin_port));
        tune();
    }

    // Back: connect to host:port.
    void connect_to(const std::string & hostport) {
        net_init();
        const size_t c = hostport.rfind(':');
        if (c == std::string::npos) { throw std::runtime_error("net: expected host:port, got " + hostport); }
        const std::string host = hostport.substr(0, c), port = hostport.substr(c + 1);
        addrinfo hints{};
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        addrinfo * res = nullptr;
        if (getaddrinfo(host.c_str(), port.c_str(), &hints, &res) != 0 || !res) {
            throw std::runtime_error("net: cannot resolve " + hostport);
        }
        s_ = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
        if (s_ == kBad || ::connect(s_, res->ai_addr, (int) res->ai_addrlen) != 0) {
            freeaddrinfo(res);
            close();
            throw std::runtime_error("net: cannot connect to " + hostport);
        }
        freeaddrinfo(res);
        peer_ = hostport;
        tune();
    }

    const std::string & peer() const { return peer_; }

    void send_all(const void * p, size_t n) {
        const char * c = static_cast<const char *>(p);
        while (n > 0) {
            const int chunk = (int) (n > (1u << 30) ? (1u << 30) : n);
            const auto k = ::send(s_, c, chunk, 0);
            if (k <= 0) { throw std::runtime_error("net: send failed (peer " + peer_ + ")"); }
            c += k;
            n -= (size_t) k;
        }
    }
    void recv_all(void * p, size_t n) {
        char * c = static_cast<char *>(p);
        while (n > 0) {
            const int chunk = (int) (n > (1u << 30) ? (1u << 30) : n);
            const auto k = ::recv(s_, c, chunk, 0);
            if (k <= 0) { throw std::runtime_error("net: connection closed (peer " + peer_ + ")"); }
            c += k;
            n -= (size_t) k;
        }
    }

  private:
    void tune() {
        int one = 1;
        setsockopt(s_, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char *>(&one), sizeof(one));
        int buf = 8 << 20;
        setsockopt(s_, SOL_SOCKET, SO_SNDBUF, reinterpret_cast<const char *>(&buf), sizeof(buf));
        setsockopt(s_, SOL_SOCKET, SO_RCVBUF, reinterpret_cast<const char *>(&buf), sizeof(buf));
    }

    sock_t s_ = kBad;
    std::string peer_;
};

}  // namespace net
}  // namespace nc

// The worker's control plane: the JSON-RPC protocol, the reports and the
// shutdown hook.
//
// No GPU and no model: the control server takes its report from a callback,
// so it can be exercised on its own.

#include "control.h"

#include "jsonrpc.h"

#include <arpa/inet.h>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace si;
using json = nlohmann::json;

namespace {

int g_fail = 0;

#define CHECK(cond, ...)                                                                                               \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                                                      \
            fprintf(stderr, __VA_ARGS__);                                                                              \
            fprintf(stderr, "\n");                                                                                     \
            g_fail++;                                                                                                  \
        }                                                                                                              \
    } while (0)

int connect_to(int port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        return -1;
    }
    struct sockaddr_in addr;
    std::memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    addr.sin_addr.s_addr = inet_addr("127.0.0.1");
    if (::connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

// One request, one reply.
json call(int fd, const json & req) {
    const std::string out = rpc::frame(req);
    if (::send(fd, out.data(), out.size(), MSG_NOSIGNAL) < 0) {
        return json();
    }
    std::string buf;
    char tmp[4096];
    for (;;) {
        const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) {
            return json();
        }
        buf.append(tmp, (size_t)n);
        const size_t nl = buf.find('\n');
        if (nl != std::string::npos) {
            try {
                return json::parse(buf.substr(0, nl));
            } catch (...) {
                return json();
            }
        }
    }
}

control_report sample_report() {
    control_report r;
    control_report::device_t d;
    d.index = 0;
    d.name = "fake-gpu";
    d.total_vram_bytes = 2000ull * 1024 * 1024;
    d.free_vram_bytes = 1000ull * 1024 * 1024;
    d.kv_bytes = 42;
    r.devices.push_back(d);
    r.kv_used_bytes = 42;
    r.kv_cap_bytes = 84;
    r.kv_pool_blocks = 10;
    r.kv_pool_cap = 20;
    r.kv_used_blocks = 3;
    r.pc_vram_bytes = 7;
    r.pc_ram_records = 1;
    r.pc_disk_records = 2;
    r.host_rss_bytes = 1234;
    r.inflight = 5;
    control_report::sequence_t s;
    s.id = 7;
    s.tag = "ui-00000007";
    s.slot = 1;
    s.prompt_tokens = 1024;
    s.prefill_done = 512;
    s.generated = 3;
    s.cached = 128;
    s.phase = "prefill";
    s.age_ms = 42.5;
    r.sequences.push_back(s);
    r.uptime_s = 42;
    r.model_id = "fake-model";
    r.max_seq = 4096;
    r.n_vocab = 1000;
    r.n_layer = 24;
    return r;
}

void test_protocol() {
    std::atomic<bool> terminated{false};
    control_server ctl([]() { return sample_report(); }, [&terminated]() { terminated.store(true); });
    std::string err;
    CHECK(ctl.start("127.0.0.1", 0, err), "the control server must start: %s", err.c_str());
    const int port = ctl.port();
    CHECK(port > 0, "the port must be known: %d", port);

    const int fd = connect_to(port);
    CHECK(fd >= 0, "connect");
    if (fd < 0) {
        ctl.stop();
        return;
    }

    // hello: the handshake, with the protocol version.
    json reply = call(fd, rpc::make_request(1, rpc::kHello, json{{"protocol", rpc::kProtocolVersion}}));
    CHECK(reply.value("id", (int64_t)0) == 1, "the reply must carry the id");
    CHECK(reply.contains("result"), "hello must succeed");
    if (reply.contains("result")) {
        const json & w = reply["result"]["worker"];
        CHECK(w["devices"].is_array() && w["devices"].size() == 1, "the report must carry the devices");
        CHECK(w["devices"][0].value("free_vram_bytes", (uint64_t)0) == 1000ull * 1024 * 1024,
              "the free VRAM must be reported");
        CHECK(w["devices"][0].value("name", std::string()) == "fake-gpu", "the device name must be reported");
        CHECK(w["kv"].value("used_blocks", 0) == 3, "the KV pool must be reported");
        CHECK(w["model"].value("id", std::string()) == "fake-model", "the model must be reported");
        CHECK(w["host"].value("rss_bytes", (uint64_t)0) == 1234, "the host RSS must be reported");
    }

    // stats: the same report without the handshake.
    reply = call(fd, rpc::make_request(2, rpc::kStats));
    CHECK(reply.contains("result"), "stats must succeed");
    if (reply.contains("result")) {
        CHECK(reply["result"].value("inflight", 0) == 5, "the inflight count must be reported");
        // Per-sequence progress: the front end joins on `tag` and draws the
        // prefill bar from done/total and the generated count.
        const json & seqs = reply["result"]["sequences"];
        CHECK(seqs.is_array() && seqs.size() == 1, "the live sequences must be reported");
        if (seqs.is_array() && seqs.size() == 1) {
            const json & s = seqs[0];
            CHECK(s.value("tag", std::string()) == "ui-00000007", "the request tag must round-trip");
            CHECK(s.value("prompt_tokens", 0) == 1024 && s.value("prefill_done", 0) == 512,
                  "prompt and prefill progress must be reported");
            CHECK(s.value("generated", 0) == 3 && s.value("cached", 0) == 128,
                  "generated and cached tokens must be reported");
            CHECK(s.value("phase", std::string()) == "prefill", "the phase must be reported");
            CHECK(s.value("age_ms", 0.0) == 42.5, "the age must be reported");
        }
    }

    // health
    reply = call(fd, rpc::make_request(3, rpc::kHealth));
    CHECK(reply.contains("result"), "health must succeed");
    if (reply.contains("result")) {
        CHECK(reply["result"].value("ready", false), "health must report ready");
    }

    // a wrong protocol version is refused, not misread.
    reply = call(fd, rpc::make_request(4, rpc::kHello, json{{"protocol", 999}}));
    CHECK(reply.contains("error"), "a wrong protocol version must be an error");
    if (reply.contains("error")) {
        CHECK(reply["error"].value("code", 0) == rpc::kInvalidParams, "the error code must be the params one");
    }

    // an unknown method
    reply = call(fd, rpc::make_request(5, "nonsense"));
    CHECK(reply.contains("error"), "an unknown method must be an error");
    if (reply.contains("error")) {
        CHECK(reply["error"].value("code", 0) == rpc::kMethodNotFound, "the error code must be the method one");
    }

    // garbage: a parse error, and the connection survives it.
    const std::string junk = "{not json\n";
    ::send(fd, junk.data(), junk.size(), MSG_NOSIGNAL);
    std::string buf;
    char tmp[4096];
    const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
    if (n > 0) {
        buf.assign(tmp, (size_t)n);
        const size_t nl = buf.find('\n');
        if (nl != std::string::npos) {
            try {
                const json e = json::parse(buf.substr(0, nl));
                CHECK(e.contains("error"), "garbage must produce an error reply");
            } catch (...) {
                CHECK(false, "the error reply must be JSON");
            }
        }
    }

    // shutdown: the hook must fire (the worker takes the SIGTERM path).
    reply = call(fd, rpc::make_request(6, rpc::kShutdown));
    CHECK(reply.contains("result"), "shutdown must succeed");
    CHECK(terminated.load(), "shutdown must ask the worker to unwind");

    ::close(fd);
    ctl.stop();
}

void test_authentication() {
    // A control server with a token: the handshake must present it, and every
    // other method needs the handshake first.
    std::atomic<bool> terminated{false};
    control_server ctl([]() { return sample_report(); }, [&terminated]() { terminated.store(true); }, "s3cret");
    std::string err;
    CHECK(ctl.start("127.0.0.1", 0, err), "the control server must start: %s", err.c_str());
    CHECK(ctl.needs_token(), "a token was configured");

    // 1. no token at all -> refused
    int fd = connect_to(ctl.port());
    CHECK(fd >= 0, "connect");
    json reply = call(fd, rpc::make_request(1, rpc::kHello, json{{"protocol", rpc::kProtocolVersion}}));
    CHECK(reply.contains("error"), "a handshake without a token must be refused");
    if (reply.contains("error")) {
        CHECK(reply["error"].value("code", 0) == rpc::kUnauthorized, "the error code must be the auth one");
    }
    // ... and the connection stays unauthenticated
    reply = call(fd, rpc::make_request(2, rpc::kStats));
    CHECK(reply.contains("error"), "an unauthenticated connection must not read the report");
    ::close(fd);

    // 2. the wrong token -> refused
    fd = connect_to(ctl.port());
    reply = call(fd, rpc::make_request(3, rpc::kHello,
                                       json{{"protocol", rpc::kProtocolVersion}, {"token", "wrong"}}));
    CHECK(reply.contains("error"), "a wrong token must be refused");
    ::close(fd);

    // 3. the right token -> accepted, and the connection is authenticated
    fd = connect_to(ctl.port());
    reply = call(fd, rpc::make_request(4, rpc::kHello,
                                       json{{"protocol", rpc::kProtocolVersion}, {"token", "s3cret"}}));
    CHECK(reply.contains("result"), "the right token must be accepted");
    reply = call(fd, rpc::make_request(5, rpc::kStats));
    CHECK(reply.contains("result"), "an authenticated connection must be able to read the report");
    reply = call(fd, rpc::make_request(6, rpc::kHealth));
    CHECK(reply.contains("result"), "an authenticated connection must be able to ask for health");
    ::close(fd);

    // 4. a fresh connection that skips the handshake -> refused
    fd = connect_to(ctl.port());
    reply = call(fd, rpc::make_request(7, rpc::kStats));
    CHECK(reply.contains("error"), "a connection that skips the handshake must be refused");
    ::close(fd);

    ctl.stop();
}

// Without a token the control plane is open (the loopback default).
void test_no_token_is_open() {
    std::atomic<bool> terminated{false};
    control_server ctl([]() { return sample_report(); }, [&terminated]() { terminated.store(true); });
    std::string err;
    CHECK(ctl.start("127.0.0.1", 0, err), "the control server must start: %s", err.c_str());
    CHECK(!ctl.needs_token(), "no token was configured");
    const int fd = connect_to(ctl.port());
    CHECK(fd >= 0, "connect");
    if (fd >= 0) {
        json reply = call(fd, rpc::make_request(1, rpc::kHello, json{{"protocol", rpc::kProtocolVersion}}));
        CHECK(reply.contains("result"), "the handshake must work without a token");
        reply = call(fd, rpc::make_request(2, rpc::kStats));
        CHECK(reply.contains("result"), "the report must be readable without a token");
        ::close(fd);
    }
    ctl.stop();
}

// The reader must say WHY it stopped.  EOF is not a timeout: poll() keeps
// reporting a hung-up peer immediately, so a caller that conflates the two
// loops for ever (see test_closed_connection_is_reaped).
void test_reader_status() {
    int sv[2];
    CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair");
    rpc::line_reader r;
    std::string line;
    // Nothing written yet: a timeout, not an error or EOF.
    CHECK(r.next(sv[0], line, 50) == rpc::read_status::timeout, "an idle socket must time out");
    // Two complete frames, then EOF.  The buffered frames must still be
    // delivered, and the EOF must be reported once they are gone.
    const char frames[] = "a\nb\n";
    CHECK(::send(sv[1], frames, sizeof(frames) - 1, MSG_NOSIGNAL) == (ssize_t)(sizeof(frames) - 1), "send");
    CHECK(r.next(sv[0], line, 1000) == rpc::read_status::line && line == "a", "the first frame");
    CHECK(r.next(sv[0], line, 1000) == rpc::read_status::line && line == "b", "the second frame");
    ::close(sv[1]);
    CHECK(r.next(sv[0], line, 1000) == rpc::read_status::closed, "a closed peer must be reported as closed");
    ::close(sv[0]);
}

// Regression: a control connection whose peer went away used to leave a
// thread spinning in poll(2) at 100% CPU for the rest of the process (the
// router reconnects after a stats timeout, so this accumulated with every
// long request).  The accept loop must reap the finished connection.
void test_closed_connection_is_reaped() {
    std::atomic<bool> terminated{false};
    control_server ctl([]() { return sample_report(); }, [&terminated]() { terminated.store(true); });
    std::string err;
    CHECK(ctl.start("127.0.0.1", 0, err), "the control server must start: %s", err.c_str());
    const int fd = connect_to(ctl.port());
    CHECK(fd >= 0, "connect");
    if (fd >= 0) {
        ::close(fd);
        // The accept loop reaps once per 200 ms poll.
        bool reaped = false;
        for (int i = 0; i < 100 && !reaped; i++) {
            ::usleep(20 * 1000);
            reaped = ctl.open_connections() == 0;
        }
        CHECK(reaped, "a closed control connection must be reaped, not left spinning in poll(2)");
    }
    ctl.stop();
}

} // namespace

int main() {
    test_protocol();
    test_authentication();
    test_no_token_is_open();
    test_reader_status();
    test_closed_connection_is_reaped();
    if (g_fail) {
        fprintf(stderr, "%d check(s) failed\n", g_fail);
        return 1;
    }
    printf("test_control: OK\n");
    return 0;
}

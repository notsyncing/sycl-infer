// The C API plane: a JSON-RPC channel into the worker that owns the model.
//
// The OpenAI API serves tokens, the control plane reports memory and stops the
// worker, and neither exposes what the Python binding (python/sycl_infer) can
// call.  This is a third listener for exactly that surface: tokenize,
// detokenize, render_chat, generate/chat (streaming or not), batched generate,
// model info/stats and the research probes - all on the model this process has
// already loaded, so a hook in front of the router reuses it instead of
// loading a second copy.
//
// Same framing as the control plane (JSON-RPC 2.0, NDJSON over TCP), but a
// different port, token, protocol version and dispatch: the two planes never
// share a method or a secret.
#pragma once

#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "json.hpp"

namespace si {

struct engine;
struct scheduler;

namespace server {

struct capi_rpc_config {
    std::string host = "127.0.0.1";
    int port = 0; // 0 = disabled
    // Shared secret for the handshake; empty = open (loopback only, like the
    // control plane's default).
    std::string token;
    // Advertised in the handshake so a client can tell which model answered.
    std::string model_id;
    // One request line may carry a whole activation tensor.
    size_t max_frame_bytes = 64u << 20;
    // capture probes need the worker idle (they reset per-slot state): how
    // long to wait for in-flight requests by default.
    int default_wait_ms = 5000;
};

class capi_server {
public:
    capi_server(engine & e, scheduler * sched, capi_rpc_config cfg);
    ~capi_server();
    capi_server(const capi_server &) = delete;
    capi_server & operator=(const capi_server &) = delete;

    // Bind and start serving.  `port` may be 0: the kernel picks one, read it
    // back with port().
    bool start(std::string & err);
    void stop();
    int port() const { return port_; }
    bool needs_token() const { return !cfg_.token.empty(); }

private:
    struct conn {
        std::thread th;
        std::atomic<bool> done{false};
    };

    void accept_loop();
    void serve_conn(int fd);
    // One reply; a streaming method writes its own frames and returns null.
    nlohmann::json dispatch(const nlohmann::json & req, bool & authenticated, int fd);
    nlohmann::json model_info() const;
    nlohmann::json model_stats() const;

    nlohmann::json tokenize(const nlohmann::json & params);
    nlohmann::json detokenize(const nlohmann::json & params);
    nlohmann::json render_chat(const nlohmann::json & params);
    nlohmann::json generate(const nlohmann::json & params, int fd, int64_t id);
    nlohmann::json generate_batch(const nlohmann::json & params);

    nlohmann::json capture_ffn(const nlohmann::json & params);
    nlohmann::json capture_hidden(const nlohmann::json & params);
    nlohmann::json embedding(const nlohmann::json & params);
    nlohmann::json pattern_top(const nlohmann::json & params);
    nlohmann::json similarity(const nlohmann::json & params);
    nlohmann::json shared_concepts(const nlohmann::json & params);
    nlohmann::json verify_candidates(const nlohmann::json & params);

    engine & e_;
    scheduler * sched_;
    capi_rpc_config cfg_;
    int listen_fd_ = -1;
    int port_ = 0;
    std::atomic<bool> stopping_{false};
    std::thread accept_thread_;
    std::mutex conn_mtx_;
    std::vector<std::shared_ptr<conn>> conns_;
    // A capture resets engine-wide per-slot state; run one at a time.
    std::mutex capture_mtx_;
};

} // namespace server
} // namespace si

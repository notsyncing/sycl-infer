#include "capi_rpc.h"

#include "chat.h"
#include "engine.h"
#include "ffn_capture.h"
#include "ffn_concepts_internal.h"
#include "ffn_pattern_internal.h"
#include "jsonrpc.h"
#include "request.h"
#include "sampler.h"
#include "scheduler.h"

#include "common/quant.h"

#include <sycl_infer/sycl_infer.h>
#include <sycl_infer/sycl_infer_research.h>

#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace si {
namespace server {

namespace {

using json = nlohmann::json;

// The research layer lives in si::research (research/); this file is
// si::server and only borrows its types and helpers.
using research::build_concepts;
using research::capture_ffn_activations;
using research::capture_hidden_activations;
using research::destroy_concepts;
using research::FFNActivations;
using research::FfnConcepts;
using research::shared;
using research::SharedResult;
using research::verify_members;

// The C API plane's own protocol, independent of the control plane's.
constexpr int kCapiProtocolVersion = 1;

// A capture resets engine-wide per-slot state, so the worker must be idle.
// A request line can carry a whole activation tensor; the response can too.
constexpr size_t kMaxTexts = 1024;
constexpr size_t kMaxTensorFloats = 32u << 20; // 128 MiB per tensor

// ---------------------------------------------------------------- base64
// Tensors travel as base64 of their little-endian in-memory bytes.  JSON
// numbers would be ~10x larger and lose float32 exactness; a binary frame
// would need a second protocol next to NDJSON.

std::string b64_encode(const void * data, size_t n) {
    static const char tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const unsigned char * p = (const unsigned char *)data;
    std::string out;
    out.reserve((n + 2) / 3 * 4);
    for (size_t i = 0; i < n; i += 3) {
        const unsigned v = ((unsigned)p[i] << 16) | (i + 1 < n ? ((unsigned)p[i + 1] << 8) : 0u) |
                           (i + 2 < n ? (unsigned)p[i + 2] : 0u);
        out.push_back(tbl[(v >> 18) & 63]);
        out.push_back(tbl[(v >> 12) & 63]);
        out.push_back(i + 1 < n ? tbl[(v >> 6) & 63] : '=');
        out.push_back(i + 2 < n ? tbl[v & 63] : '=');
    }
    return out;
}

int b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

bool b64_decode(const std::string & s, std::vector<uint8_t> & out) {
    out.clear();
    out.reserve(s.size() / 4 * 3);
    int val = 0, bits = 0;
    for (unsigned char c : s) {
        if (c == '=') {
            break;
        }
        if (c == '\n' || c == '\r' || c == ' ') {
            continue;
        }
        const int v = b64_val(c);
        if (v < 0) {
            return false;
        }
        val = (val << 6) | v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back((uint8_t)(val >> bits));
        }
    }
    return true;
}

// ------------------------------------------------------------ json helpers

const json & need(const json & p, const char * key) {
    const auto it = p.find(key);
    if (it == p.end()) {
        throw std::invalid_argument(std::string("missing '") + key + "'");
    }
    return *it;
}

size_t get_size(const json & p, const char * key, size_t min, size_t max) {
    const json & v = need(p, key);
    if (!v.is_number_unsigned() && !v.is_number_integer()) {
        throw std::invalid_argument(std::string("'") + key + "' must be an integer");
    }
    const int64_t n = v.get<int64_t>();
    if (n < (int64_t)min || n > (int64_t)max) {
        throw std::invalid_argument(std::string("'") + key + "' out of range");
    }
    return (size_t)n;
}

std::vector<std::string> read_strings(const json & p, const char * key, bool required) {
    const auto it = p.find(key);
    if (it == p.end() || it->is_null()) {
        if (required) {
            throw std::invalid_argument(std::string("missing '") + key + "'");
        }
        return {};
    }
    if (!it->is_array()) {
        throw std::invalid_argument(std::string("'") + key + "' must be an array of strings");
    }
    std::vector<std::string> out;
    out.reserve(it->size());
    for (const json & v : *it) {
        if (!v.is_string()) {
            throw std::invalid_argument(std::string("'") + key + "' must be an array of strings");
        }
        out.push_back(v.get<std::string>());
    }
    return out;
}

std::vector<int32_t> read_i32_list(const json & p, const char * key) {
    const auto it = p.find(key);
    if (it == p.end() || it->is_null()) {
        return {};
    }
    if (!it->is_array()) {
        throw std::invalid_argument(std::string("'") + key + "' must be an array of integers");
    }
    std::vector<int32_t> out;
    out.reserve(it->size());
    for (const json & v : *it) {
        if (!v.is_number_integer()) {
            throw std::invalid_argument(std::string("'") + key + "' must be an array of integers");
        }
        out.push_back(v.get<int32_t>());
    }
    return out;
}

// Decode `count` values of T from the base64 field `key`.
template <typename T>
void read_raw(const json & p, const char * key, size_t count, std::vector<T> & out) {
    if (count > kMaxTensorFloats) {
        throw std::invalid_argument(std::string("'") + key + "' is too large");
    }
    const json & v = need(p, key);
    if (!v.is_string()) {
        throw std::invalid_argument(std::string("'") + key + "' must be a base64 string");
    }
    std::vector<uint8_t> raw;
    if (!b64_decode(v.get<std::string>(), raw)) {
        throw std::invalid_argument(std::string("'") + key + "' is not valid base64");
    }
    if (raw.size() != count * sizeof(T)) {
        throw std::invalid_argument(std::string("'") + key + "' has the wrong byte size");
    }
    out.resize(count);
    if (count) {
        std::memcpy(out.data(), raw.data(), raw.size());
    }
}

template <typename T>
std::string encode_raw(const std::vector<T> & v) {
    return b64_encode(v.data(), v.size() * sizeof(T));
}

struct ffn_tensor {
    std::vector<float> data;
    size_t n_texts = 0, n_layers = 0, n_ff = 0;
};

ffn_tensor read_ffn_tensor(const json & j) {
    if (!j.is_object()) {
        throw std::invalid_argument("an activation tensor must be an object");
    }
    ffn_tensor t;
    t.n_texts = get_size(j, "n_texts", 1, kMaxTexts);
    t.n_layers = get_size(j, "n_layers", 1, 4096);
    t.n_ff = get_size(j, "n_ff", 1, 1u << 20);
    const size_t count = t.n_texts * t.n_layers * 2 * t.n_ff;
    if (count > kMaxTensorFloats) {
        throw std::invalid_argument("the activation tensor is too large");
    }
    read_raw(j, "data", count, t.data);
    return t;
}

json ffn_tensor_json(const std::vector<float> & data, size_t n_texts, size_t n_layers, size_t n_ff) {
    json j;
    j["n_texts"] = n_texts;
    j["n_layers"] = n_layers;
    j["n_ff"] = n_ff;
    j["data"] = encode_raw(data);
    return j;
}

FFNActivations to_activations(ffn_tensor && t) {
    FFNActivations a;
    a.data = std::move(t.data);
    a.n_texts = t.n_texts;
    a.n_layers = t.n_layers;
    a.n_ff = t.n_ff;
    return a;
}

std::string status_message(const char * what) {
    const char * last = syi_last_error();
    return std::string(what) + ": " + (last && *last ? last : syi_status_string(SYI_INTERNAL));
}

// The capture helpers reset the engine's per-slot state; pairing the pause
// with a scope keeps the scheduler resuming on every error path.
class quiesce_guard {
public:
    quiesce_guard(scheduler * s, int wait_ms) : s_(s) {
        held_ = s_ ? s_->quiesce(wait_ms) : true;
    }
    ~quiesce_guard() {
        if (held_ && s_) {
            s_->unquiesce();
        }
    }
    quiesce_guard(const quiesce_guard &) = delete;
    quiesce_guard & operator=(const quiesce_guard &) = delete;
    bool held() const { return held_; }

private:
    scheduler * s_;
    bool held_ = false;
};

struct pattern_deleter {
    void operator()(syi_ffn_pattern * p) const {
        if (p) {
            syi_ffn_pattern_destroy(p);
        }
    }
};

syi_ffn_pattern * make_pattern(const ffn_tensor & a, const json & opts) {
    syi_ffn_pattern_options o;
    syi_ffn_pattern_options_init(&o);
    o.top_k = opts.value("top_k", 0);
    o.half = opts.value("half", 0);
    o.zscore = opts.value("zscore", true) ? 1 : 0;
    syi_ffn_pattern * pat = nullptr;
    if (syi_ffn_pattern_create(a.data.data(), a.n_texts, a.n_layers, a.n_ff, &o, &pat) != SYI_OK) {
        throw std::runtime_error(status_message("pattern"));
    }
    return pat;
}

// A pattern rebuilt from the wire form (ids/z of a previous pattern_top), so a
// similarity step does not have to re-upload the activation tensor.
struct wire_pattern {
    syi_ffn_pattern p;
    std::vector<int32_t> ids;
    std::vector<float> z;
};

wire_pattern read_pattern(const json & j) {
    if (!j.is_object()) {
        throw std::invalid_argument("'pattern' must be an object");
    }
    wire_pattern w;
    w.p.n_texts = get_size(j, "n_texts", 1, kMaxTexts);
    w.p.n_layers = get_size(j, "n_layers", 1, 4096);
    w.p.top_k = get_size(j, "top_k", 1, 1u << 20);
    w.p.dim = get_size(j, "dim", 1, 1u << 21);
    read_raw(j, "ids", w.p.n_texts * w.p.n_layers * w.p.top_k, w.ids);
    if (j.contains("z") && j["z"].is_string() && !j["z"].get<std::string>().empty()) {
        read_raw(j, "z", w.p.n_texts * w.p.n_layers * w.p.top_k, w.z);
        w.p.has_z = true;
    }
    w.p.ids = w.ids;
    w.p.z = w.z;
    return w;
}

std::vector<int> read_layers(const json & j) {
    std::vector<int32_t> raw = read_i32_list(j, "layers");
    std::vector<int> out;
    out.reserve(raw.size());
    for (int32_t v : raw) {
        if (v < 0) {
            throw std::invalid_argument("a layer index must be >= 0");
        }
        out.push_back(v);
    }
    return out;
}

// -------------------------------------------------------- generation

struct plane_gen {
    std::vector<int> prompt;
    gen_params gp;
    std::vector<std::string> stops;
    int64_t timeout_ms = 0;
    bool stream = false;
};

// Mirrors syi_request_create: an options object is explicit by construction
// (the profile must not override it); without one the model card's preset
// applies, with the thinking mode read from the rendered prompt.
gen_params read_options(const json & options, bool present, engine & e, bool thinking,
                        std::vector<std::string> & stops, int64_t & timeout_ms) {
    gen_params gp;
    if (!present) {
        if (e.m.prof) {
            apply_profile_sampling(gp, *e.m.prof, thinking);
        }
        return gp;
    }
    if (!options.is_object()) {
        throw std::invalid_argument("'options' must be an object");
    }
    gp.max_tokens = options.value("max_tokens", 256);
    gp.ignore_eos = options.value("ignore_eos", false);
    gp.temperature = options.value("temperature", 0.7f);
    gp.top_p = options.value("top_p", 0.95f);
    gp.top_k = options.value("top_k", 40);
    gp.min_p = options.value("min_p", 0.0f);
    gp.repeat_penalty = options.value("repeat_penalty", 1.0f);
    gp.repeat_last_n = options.value("repeat_last_n", 64);
    gp.presence_penalty = options.value("presence_penalty", 0.0f);
    gp.frequency_penalty = options.value("frequency_penalty", 0.0f);
    gp.seed = options.value("seed", (uint64_t)0);
    gp.logprobs = options.value("logprobs", false);
    gp.top_logprobs = options.value("top_logprobs", 0);
    timeout_ms = (int64_t)(options.value("timeout_s", 0.0) * 1000.0);
    if (gp.max_tokens < 1 || gp.top_k < 0 || gp.repeat_last_n < 0 || gp.top_logprobs < 0 ||
        gp.top_logprobs > 20) {
        throw std::invalid_argument("invalid generation option");
    }
    if (options.contains("logit_bias") && options["logit_bias"].is_object()) {
        for (const auto & [k, v] : options["logit_bias"].items()) {
            gp.logit_bias[std::atoi(k.c_str())] = v.get<float>();
        }
    }
    if (options.contains("stop") && !options["stop"].is_null()) {
        const json & st = options["stop"];
        if (st.is_string()) {
            stops.push_back(st.get<std::string>());
        } else if (st.is_array()) {
            for (const json & x : st) {
                if (!x.is_string()) {
                    throw std::invalid_argument("'stop' must be a string or an array of strings");
                }
                stops.push_back(x.get<std::string>());
            }
        } else {
            throw std::invalid_argument("'stop' must be a string or an array of strings");
        }
    }
    if (stops.size() > 32) {
        throw std::invalid_argument("at most 32 stop strings");
    }
    for (const std::string & s : stops) {
        if (s.size() > 256) {
            throw std::invalid_argument("a stop string is longer than 256 bytes");
        }
    }
    gp.sampling_set = ~0u;
    return gp;
}

bool peer_gone(int fd) {
    if (fd < 0) {
        return false;
    }
    char c;
    const ssize_t n = ::recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
    return n == 0;
}

json token_json(const sequence::token_out & t, size_t index) {
    json j;
    j["id"] = t.id;
    j["text"] = t.text;
    j["logprob"] = t.logprob;
    j["index"] = index;
    if (!t.top.empty()) {
        j["top"] = json::array();
        for (const auto & [id, lp] : t.top) {
            j["top"].push_back({{"id", id}, {"logprob", lp}});
        }
    }
    return j;
}

json generation_json(const sequence & s, bool with_tokens) {
    json g;
    g["text"] = s.text;
    g["finish_reason"] = s.finish_reason;
    g["prompt_tokens"] = s.prompt_tokens;
    g["completion_tokens"] = s.n_generated;
    g["timed_out"] = s.timed_out;
    g["cancelled"] = s.cancelled.load(std::memory_order_relaxed);
    if (s.failed) {
        g["error"] = s.error;
    }
    if (with_tokens) {
        g["tokens"] = json::array();
        for (size_t i = 0; i < s.tokens.size(); ++i) {
            g["tokens"].push_back(token_json(s.tokens[i], i));
        }
    }
    return g;
}

} // namespace

// ============================================================== the server

capi_server::capi_server(engine & e, scheduler * sched, capi_rpc_config cfg)
    : e_(e), sched_(sched), cfg_(std::move(cfg)) {
}

capi_server::~capi_server() {
    stop();
}

bool capi_server::start(std::string & err) {
    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        err = std::string("capi: socket failed: ") + std::strerror(errno);
        return false;
    }
    int one = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in addr;
    std::memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)cfg_.port);
    if (cfg_.host == "0.0.0.0" || cfg_.host.empty()) {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) != 1) {
        err = "capi: '" + cfg_.host + "' is not an IPv4 address";
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }
    if (::bind(listen_fd_, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        err = std::string("capi: bind failed: ") + std::strerror(errno);
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }
    if (::listen(listen_fd_, 8) != 0) {
        err = std::string("capi: listen failed: ") + std::strerror(errno);
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }
    struct sockaddr_in bound;
    socklen_t blen = sizeof(bound);
    port_ = ::getsockname(listen_fd_, (struct sockaddr *)&bound, &blen) == 0 ? ntohs(bound.sin_port)
                                                                           : cfg_.port;
    accept_thread_ = std::thread([this] { accept_loop(); });
    return true;
}

void capi_server::stop() {
    if (stopping_.exchange(true)) {
        return;
    }
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }
    std::vector<std::shared_ptr<conn>> conns;
    {
        std::lock_guard<std::mutex> lk(conn_mtx_);
        conns.swap(conns_);
    }
    for (const auto & c : conns) {
        if (c->th.joinable()) {
            c->th.join();
        }
    }
}

void capi_server::accept_loop() {
    while (!stopping_.load()) {
        struct pollfd pfd;
        pfd.fd = listen_fd_;
        pfd.events = POLLIN;
        pfd.revents = 0;
        const int pr = ::poll(&pfd, 1, 200);
        {
            std::lock_guard<std::mutex> lk(conn_mtx_);
            for (size_t i = 0; i < conns_.size();) {
                if (conns_[i]->done.load()) {
                    if (conns_[i]->th.joinable()) {
                        conns_[i]->th.join();
                    }
                    conns_.erase(conns_.begin() + (long)i);
                    continue;
                }
                ++i;
            }
        }
        if (pr <= 0) {
            continue;
        }
        const int fd = ::accept(listen_fd_, nullptr, nullptr);
        if (fd < 0) {
            if (errno == EINTR || errno == EAGAIN) {
                continue;
            }
            break;
        }
        int one = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        auto c = std::make_shared<conn>();
        c->th = std::thread([this, fd, c]() {
            serve_conn(fd);
            c->done.store(true);
        });
        std::lock_guard<std::mutex> lk(conn_mtx_);
        conns_.push_back(c);
    }
}

void capi_server::serve_conn(int fd) {
    rpc::line_reader reader;
    bool authenticated = false;
    for (;;) {
        std::string line;
        const rpc::read_status st = reader.next(fd, line, 1000, cfg_.max_frame_bytes);
        if (st != rpc::read_status::line) {
            if (st == rpc::read_status::timeout && !stopping_.load()) {
                continue;
            }
            break;
        }
        json reply;
        try {
            const json req = json::parse(line);
            reply = dispatch(req, authenticated, fd);
        } catch (const std::exception & ex) {
            reply = rpc::make_error(0, rpc::kParseError, ex.what());
        }
        // A streaming method has already written its frames.
        if (!reply.is_null() && !rpc::write_all(fd, rpc::frame(reply))) {
            break;
        }
    }
    ::close(fd);
}

json capi_server::model_info() const {
    json j;
    j["model_id"] = cfg_.model_id;
    j["n_layer"] = e_.m.hp.n_layer;
    j["n_ff"] = e_.m.hp.n_ff;
    j["n_embd"] = e_.m.hp.n_embd;
    j["n_vocab"] = e_.m.hp.n_vocab;
    j["max_seq"] = e_.max_seq;
    j["max_slots"] = e_.max_slots;
    j["prefill_chunk"] = kMaxT;
    return j;
}

json capi_server::model_stats() const {
    json j;
    j["model_id"] = cfg_.model_id;
    j["inflight"] = sched_ ? sched_->inflight() : 0;
    j["waiting"] = sched_ ? sched_->waiting_count() : 0;
    j["kv"] = {{"used_blocks", e_.pool_used_blocks()},
               {"pool_blocks", e_.pool_blocks},
               {"pool_cap", e_.pool_cap},
               {"used_bytes", e_.kv_bytes_total()},
               {"cap_bytes", e_.kv_bytes_cap()}};
    j["prefix_cache"] = {{"vram_bytes", e_.pc_vram_bytes},
                         {"ram_records", e_.pc_ram_records()},
                         {"disk_records", e_.pc_disk_records()}};
    return j;
}

json capi_server::dispatch(const json & req, bool & authenticated, int fd) {
    const int64_t id = req.value("id", (int64_t)0);
    const std::string method = req.value("method", std::string());
    const json params = req.value("params", json::object());
    if (method.empty()) {
        return rpc::make_error(id, rpc::kInvalidRequest, "no method");
    }
    if (method == "hello") {
        if (params.value("protocol", (int64_t)-1) != kCapiProtocolVersion) {
            return rpc::make_error(id, rpc::kInvalidParams, "unsupported C API plane protocol version");
        }
        if (!cfg_.token.empty()) {
            authenticated = rpc::secret_equal(params.value("token", std::string()), cfg_.token);
            if (!authenticated) {
                return rpc::make_error(id, rpc::kUnauthorized, "bad or missing token");
            }
        } else {
            authenticated = true;
        }
        json result;
        result["protocol"] = kCapiProtocolVersion;
        result["worker"] = model_info();
        return rpc::make_result(id, result);
    }
    if (!authenticated && !cfg_.token.empty()) {
        return rpc::make_error(id, rpc::kUnauthorized, "the handshake must come first");
    }
    if (!params.is_object()) {
        return rpc::make_error(id, rpc::kInvalidParams, "params must be an object");
    }
    try {
        if (method == "info") {
            return rpc::make_result(id, model_info());
        }
        if (method == "stats") {
            return rpc::make_result(id, model_stats());
        }
        if (method == "tokenize") {
            return rpc::make_result(id, tokenize(params));
        }
        if (method == "detokenize") {
            return rpc::make_result(id, detokenize(params));
        }
        if (method == "render_chat") {
            return rpc::make_result(id, render_chat(params));
        }
        if (method == "generate" || method == "chat") {
            return generate(params, fd, id);
        }
        if (method == "generate_batch") {
            return rpc::make_result(id, generate_batch(params));
        }
        if (method == "research.capture_ffn") {
            return rpc::make_result(id, capture_ffn(params));
        }
        if (method == "research.capture_hidden") {
            return rpc::make_result(id, capture_hidden(params));
        }
        if (method == "research.embedding") {
            return rpc::make_result(id, embedding(params));
        }
        if (method == "research.pattern_top") {
            return rpc::make_result(id, pattern_top(params));
        }
        if (method == "research.similarity") {
            return rpc::make_result(id, similarity(params));
        }
        if (method == "research.shared_concepts") {
            return rpc::make_result(id, shared_concepts(params));
        }
        if (method == "research.verify_candidates") {
            return rpc::make_result(id, verify_candidates(params));
        }
    } catch (const std::invalid_argument & ex) {
        return rpc::make_error(id, rpc::kInvalidParams, ex.what());
    } catch (const std::exception & ex) {
        return rpc::make_error(id, rpc::kInternalError, ex.what());
    }
    return rpc::make_error(id, rpc::kMethodNotFound, "unknown method '" + method + "'");
}

// ------------------------------------------------------- model methods

json capi_server::tokenize(const json & params) {
    const json & t = need(params, "text");
    if (!t.is_string()) {
        throw std::invalid_argument("'text' must be a string");
    }
    json j;
    j["ids"] = e_.tk.encode(t.get<std::string>(), params.value("parse_special", true));
    return j;
}

json capi_server::detokenize(const json & params) {
    const std::vector<int32_t> raw = read_i32_list(params, "ids");
    std::vector<int> ids(raw.begin(), raw.end());
    json j;
    j["text"] = e_.tk.decode(ids);
    return j;
}

json capi_server::render_chat(const json & params) {
    std::vector<media_part> media;
    const std::vector<chat_msg> msgs = parse_messages(params, media);
    if (msgs.empty()) {
        throw std::invalid_argument("'messages' is required");
    }
    if (!media.empty()) {
        throw std::invalid_argument("the C API plane does not carry media parts");
    }
    std::optional<bool> thinking;
    if (params.contains("enable_thinking") && !params["enable_thinking"].is_null()) {
        thinking = params["enable_thinking"].get<bool>();
    }
    const std::string tools = params.contains("tools")
                                      ? params["tools"].dump()
                                      : params.value("tools_json", std::string());
    const std::string text = si::render_chat(e_.m.chat_template, msgs,
                                        params.value("add_generation_prompt", true), thinking, tools);
    json j;
    j["text"] = text;
    j["ids"] = e_.tk.encode(text, true);
    return j;
}

json capi_server::generate(const json & params, int fd, int64_t id) {
    plane_gen g;
    g.stream = params.value("stream", false);
    bool have_messages = false;
    std::string prompt_text;
    if (params.contains("tokens")) {
        g.prompt = read_i32_list(params, "tokens");
    } else if (params.contains("messages")) {
        std::vector<media_part> media;
        const std::vector<chat_msg> msgs = parse_messages(params, media);
        if (msgs.empty()) {
            throw std::invalid_argument("'messages' is empty");
        }
        if (!media.empty()) {
            throw std::invalid_argument("the C API plane does not carry media parts");
        }
        std::optional<bool> thinking;
        if (params.contains("enable_thinking") && !params["enable_thinking"].is_null()) {
            thinking = params["enable_thinking"].get<bool>();
        }
        const std::string tools = params.contains("tools")
                                          ? params["tools"].dump()
                                          : params.value("tools_json", std::string());
        prompt_text = si::render_chat(e_.m.chat_template, msgs, true, thinking, tools);
        g.prompt = e_.tk.encode(prompt_text, true);
        have_messages = true;
    } else if (params.contains("prompt")) {
        if (!params["prompt"].is_string()) {
            throw std::invalid_argument("'prompt' must be a string");
        }
        prompt_text = params["prompt"].get<std::string>();
        g.prompt = e_.tk.encode(prompt_text, true);
    } else {
        throw std::invalid_argument("one of 'prompt', 'messages' or 'tokens' is required");
    }
    if (g.prompt.empty()) {
        throw std::invalid_argument("the prompt is empty");
    }
    if ((int)g.prompt.size() > e_.max_seq) {
        throw std::invalid_argument("the prompt is longer than max_seq");
    }
    const bool thinking = have_messages ? prompt_opens_thinking(prompt_text) : false;
    const bool has_options = params.contains("options") && !params["options"].is_null();
    int64_t options_timeout = 0;
    g.gp = read_options(params.value("options", json::object()), has_options, e_, thinking,
                        g.stops, options_timeout);
    g.timeout_ms = options_timeout;
    if (!sched_) {
        throw std::runtime_error("no scheduler");
    }
    auto seq = sched_->submit(g.prompt, g.gp, g.stops, g.timeout_ms, /*api_mode=*/true);
    const bool with_tokens = g.gp.logprobs;

    if (!g.stream) {
        std::unique_lock<std::mutex> lk(seq->m);
        while (!seq->finished.load(std::memory_order_acquire)) {
            seq->cv.wait_for(lk, std::chrono::milliseconds(200));
            if (!seq->finished.load(std::memory_order_acquire) && peer_gone(fd)) {
                lk.unlock();
                seq->cancel();
                lk.lock();
            }
        }
        lk.unlock();
        return rpc::make_result(id, generation_json(*seq, with_tokens));
    }

    size_t sent = 0;
    for (;;) {
        std::vector<sequence::token_out> batch;
        size_t first = 0;
        bool finished = false;
        {
            std::unique_lock<std::mutex> lk(seq->m);
            seq->cv.wait(lk, [&] {
                return seq->tokens.size() > sent || seq->finished.load(std::memory_order_acquire);
            });
            first = sent;
            for (; sent < seq->tokens.size(); ++sent) {
                batch.push_back(seq->tokens[sent]);
            }
            finished = seq->finished.load(std::memory_order_acquire);
        }
        for (size_t i = 0; i < batch.size(); ++i) {
            const json frame = {{"jsonrpc", "2.0"},
                                {"id", id},
                                {"result", {{"token", token_json(batch[i], first + i)}}}};
            if (!rpc::write_all(fd, rpc::frame(frame))) {
                seq->cancel();
                return json();
            }
        }
        if (peer_gone(fd)) {
            seq->cancel();
            return json();
        }
        if (finished) {
            break;
        }
    }
    const json frame = {{"jsonrpc", "2.0"}, {"id", id},
                        {"result", {{"generation", generation_json(*seq, with_tokens)}}}};
    rpc::write_all(fd, rpc::frame(frame));
    return json();
}

json capi_server::generate_batch(const json & params) {
    const std::vector<std::string> prompts = read_strings(params, "prompts", true);
    if (prompts.empty()) {
        throw std::invalid_argument("'prompts' is empty");
    }
    const bool has_options = params.contains("options") && !params["options"].is_null();
    std::vector<std::string> stops;
    int64_t timeout_ms = 0;
    const gen_params gp = read_options(params.value("options", json::object()), has_options, e_,
                                       false, stops, timeout_ms);
    if (!sched_) {
        throw std::runtime_error("no scheduler");
    }
    std::vector<std::shared_ptr<sequence>> seqs;
    seqs.reserve(prompts.size());
    for (const std::string & text : prompts) {
        std::vector<int> ids = e_.tk.encode(text, true);
        if (ids.empty()) {
            throw std::invalid_argument("an empty prompt");
        }
        seqs.push_back(sched_->submit(std::move(ids), gp, stops, timeout_ms, /*api_mode=*/true));
    }
    json out = json::array();
    for (const auto & seq : seqs) {
        std::unique_lock<std::mutex> lk(seq->m);
        seq->cv.wait(lk, [&] { return seq->finished.load(std::memory_order_acquire); });
        out.push_back(generation_json(*seq, gp.logprobs));
    }
    return out;
}

// ----------------------------------------------------------- the probes

json capi_server::capture_ffn(const json & params) {
    const std::vector<std::string> texts = read_strings(params, "texts", true);
    if (texts.empty() || texts.size() > kMaxTexts) {
        throw std::invalid_argument("'texts' must have 1.." + std::to_string(kMaxTexts) + " entries");
    }
    const int layer = params.value("layer", -1);
    const int slot = params.value("token_slot", -1);
    const int wait_ms = params.value("wait_ms", cfg_.default_wait_ms);
    if (layer < -1 || layer >= e_.m.hp.n_layer) {
        throw std::invalid_argument("'layer' out of range");
    }
    if (slot < -1) {
        throw std::invalid_argument("'token_slot' out of range");
    }
    std::vector<std::vector<int>> prompts;
    prompts.reserve(texts.size());
    for (const std::string & t : texts) {
        std::vector<int> ids = e_.tk.encode(t, /*parse_special=*/false);
        if (ids.empty()) {
            throw std::invalid_argument("empty tokenization");
        }
        prompts.push_back(std::move(ids));
    }
    const size_t n_layers = layer < 0 ? (size_t)e_.m.hp.n_layer : 1;
    const size_t expected = prompts.size() * n_layers * 2 * (size_t)e_.m.hp.n_ff;
    if (expected > kMaxTensorFloats) {
        throw std::invalid_argument("the capture would exceed the tensor limit; ask for one layer");
    }
    std::lock_guard<std::mutex> lk(capture_mtx_);
    quiesce_guard q(sched_, wait_ms);
    if (!q.held()) {
        throw std::runtime_error("the worker is busy; retry with a larger wait_ms");
    }
    std::vector<float> out;
    if (capture_ffn_activations(e_, prompts, layer, slot, out) != 0) {
        throw std::invalid_argument(
                "a prompt exceeds the prefill chunk, or layer/token_slot is out of range");
    }
    return ffn_tensor_json(out, prompts.size(), n_layers, (size_t)e_.m.hp.n_ff);
}

json capi_server::capture_hidden(const json & params) {
    const std::vector<std::string> texts = read_strings(params, "texts", true);
    if (texts.empty() || texts.size() > kMaxTexts) {
        throw std::invalid_argument("'texts' must have 1.." + std::to_string(kMaxTexts) + " entries");
    }
    const int wait_ms = params.value("wait_ms", cfg_.default_wait_ms);
    std::vector<std::vector<int>> prompts;
    prompts.reserve(texts.size());
    for (const std::string & t : texts) {
        std::vector<int> ids = e_.tk.encode(t, /*parse_special=*/false);
        if (ids.empty()) {
            throw std::invalid_argument("empty tokenization");
        }
        prompts.push_back(std::move(ids));
    }
    std::lock_guard<std::mutex> lk(capture_mtx_);
    quiesce_guard q(sched_, wait_ms);
    if (!q.held()) {
        throw std::runtime_error("the worker is busy; retry with a larger wait_ms");
    }
    std::vector<float> out;
    size_t n_tokens = 0;
    if (capture_hidden_activations(e_, prompts, out, n_tokens) != 0) {
        throw std::invalid_argument(
                "all prompts must have the same token count, at most one prefill chunk");
    }
    json j;
    j["n_texts"] = prompts.size();
    j["n_layers"] = (size_t)e_.m.hp.n_layer;
    j["n_tokens"] = n_tokens;
    j["n_embd"] = (size_t)e_.m.hp.n_embd;
    j["data"] = encode_raw(out);
    return j;
}

json capi_server::embedding(const json & params) {
    const std::vector<std::string> texts = read_strings(params, "texts", true);
    if (texts.empty() || texts.size() > kMaxTexts) {
        throw std::invalid_argument("'texts' must have 1.." + std::to_string(kMaxTexts) + " entries");
    }
    const auto & emb = e_.m.tok_embd;
    if (!emb.data || emb.K <= 0 || e_.m.tok_embd_row_bytes == 0) {
        throw std::runtime_error("this model has no token embedding");
    }
    const size_t dim = (size_t)emb.K;
    std::vector<float> out(texts.size() * dim);
    std::vector<float> row(dim);
    for (size_t i = 0; i < texts.size(); ++i) {
        const std::vector<int> ids = e_.tk.encode(texts[i], /*parse_special=*/false);
        if (ids.empty()) {
            throw std::invalid_argument("empty tokenization");
        }
        const char * src = (const char *)emb.data + (size_t)ids[0] * e_.m.tok_embd_row_bytes;
        dequantize_row(emb.type, src, row.data(), (int64_t)dim);
        std::memcpy(out.data() + i * dim, row.data(), dim * sizeof(float));
    }
    json j;
    j["n_texts"] = texts.size();
    j["n_embd"] = dim;
    j["data"] = encode_raw(out);
    return j;
}

json capi_server::pattern_top(const json & params) {
    ffn_tensor a = read_ffn_tensor(need(params, "activations"));
    std::unique_ptr<syi_ffn_pattern, pattern_deleter> pat(
            make_pattern(a, params.value("options", json::object())));
    int32_t * ids = nullptr;
    float * z = nullptr;
    size_t n_texts = 0, n_layers = 0, top_k = 0, dim = 0;
    if (syi_ffn_pattern_top(pat.get(), &ids, &z, &n_texts, &n_layers, &top_k, &dim) != SYI_OK) {
        throw std::runtime_error(status_message("pattern_top"));
    }
    json j;
    j["ids"] = ids ? b64_encode(ids, n_texts * n_layers * top_k * sizeof(int32_t)) : "";
    j["z"] = z ? b64_encode(z, n_texts * n_layers * top_k * sizeof(float)) : "";
    j["n_texts"] = n_texts;
    j["n_layers"] = n_layers;
    j["top_k"] = top_k;
    j["dim"] = dim;
    syi_free(ids);
    syi_free(z);
    return j;
}

json capi_server::similarity(const json & params) {
    ffn_tensor a;
    std::unique_ptr<syi_ffn_pattern, pattern_deleter> owned;
    wire_pattern wire;
    const syi_ffn_pattern * pat = nullptr;
    if (params.contains("pattern") && params["pattern"].is_object() &&
        params["pattern"].contains("ids")) {
        wire = read_pattern(params["pattern"]);
        pat = &wire.p;
    } else {
        a = read_ffn_tensor(need(params, "activations"));
        owned.reset(make_pattern(a, params.value("options", json::object())));
        pat = owned.get();
    }
    syi_ffn_similarity_options o;
    syi_ffn_similarity_options_init(&o);
    const std::vector<int> layers = read_layers(params);
    o.layers = layers.empty() ? nullptr : layers.data();
    o.n_layers = layers.size();
    o.chance_baseline = params.value("chance_baseline", 0.0);
    double * matrix = nullptr;
    size_t n = 0;
    if (syi_ffn_similarity(pat, &o, &matrix, &n) != SYI_OK) {
        throw std::runtime_error(status_message("similarity"));
    }
    json j;
    j["n"] = n;
    j["matrix"] = json::array();
    for (size_t i = 0; i < n; ++i) {
        for (size_t k = 0; k < n; ++k) {
            j["matrix"].push_back(matrix[i * n + k]);
        }
    }
    syi_free(matrix);
    return j;
}

json capi_server::shared_concepts(const json & params) {
    ffn_tensor bg = read_ffn_tensor(need(params, "background"));
    ffn_tensor q = read_ffn_tensor(need(params, "query"));
    const std::vector<std::string> words = read_strings(params, "words", true);
    const std::vector<std::string> labels = read_strings(params, "labels", false);
    if (words.size() != bg.n_texts) {
        throw std::invalid_argument("'words' must have one entry per background text");
    }
    if (!labels.empty() && labels.size() != bg.n_texts) {
        throw std::invalid_argument("'labels' must have one entry per background text or be omitted");
    }
    if (q.n_layers != bg.n_layers || q.n_ff != bg.n_ff) {
        throw std::invalid_argument("query and background activation geometry differ");
    }
    const json co = params.value("concepts", json::object());
    const int n_concepts = co.value("n_concepts", 0);
    const std::vector<int> layers = read_layers(co);
    const unsigned seed = co.value("seed", 0u);
    std::unique_ptr<FfnConcepts, decltype(&destroy_concepts)> concepts(
            build_concepts(to_activations(std::move(bg)), words, labels, n_concepts, layers, seed),
            &destroy_concepts);
    if (!concepts) {
        throw std::runtime_error("concept fit failed");
    }
    const std::vector<int32_t> raw_idx = read_i32_list(params, "indices");
    if (raw_idx.size() < 2) {
        throw std::invalid_argument("'indices' needs at least two entries");
    }
    std::vector<size_t> indices;
    for (int32_t v : raw_idx) {
        if (v < 0 || (size_t)v >= q.n_texts) {
            throw std::invalid_argument("input index out of range");
        }
        indices.push_back((size_t)v);
    }
    const int top = params.value("top", 8);
    const std::vector<SharedResult> res = shared(*concepts, to_activations(std::move(q)), indices, top);
    if (res.empty()) {
        throw std::runtime_error("could not compute shared concepts");
    }
    json j;
    j["n"] = res.size();
    j["results"] = json::array();
    for (const SharedResult & r : res) {
        j["results"].push_back({{"index", r.index},
                                {"probability", r.probability},
                                {"overlap", r.overlap},
                                {"overlap_z", r.overlap_z},
                                {"excess", r.excess},
                                {"label", r.label},
                                {"top_words", r.top_words}});
    }
    j["overlap"] = res[0].overlap;
    j["overlap_z"] = res[0].overlap_z;
    j["shared_total"] = res[0].shared_total;
    return j;
}

json capi_server::verify_candidates(const json & params) {
    ffn_tensor bg = read_ffn_tensor(need(params, "background"));
    ffn_tensor q = read_ffn_tensor(need(params, "query"));
    const std::vector<std::string> words = read_strings(params, "words", true);
    const std::vector<std::string> labels = read_strings(params, "labels", false);
    if (words.size() != bg.n_texts) {
        throw std::invalid_argument("'words' must have one entry per background text");
    }
    if (!labels.empty() && labels.size() != bg.n_texts) {
        throw std::invalid_argument("'labels' must have one entry per background text or be omitted");
    }
    if (q.n_layers != bg.n_layers || q.n_ff != bg.n_ff) {
        throw std::invalid_argument("query and background activation geometry differ");
    }
    const json co = params.value("concepts", json::object());
    const int n_concepts = co.value("n_concepts", 0);
    const std::vector<int> layers = read_layers(co);
    const unsigned seed = co.value("seed", 0u);
    std::unique_ptr<FfnConcepts, decltype(&destroy_concepts)> concepts(
            build_concepts(to_activations(std::move(bg)), words, labels, n_concepts, layers, seed),
            &destroy_concepts);
    if (!concepts) {
        throw std::runtime_error("concept fit failed");
    }
    const std::vector<int32_t> member_indices = read_i32_list(params, "member_indices");
    const std::vector<int32_t> member_counts = read_i32_list(params, "member_counts");
    const std::vector<int32_t> pair_indices = read_i32_list(params, "pair_indices");
    if (member_indices.empty() || member_counts.empty()) {
        throw std::invalid_argument("'member_indices' and 'member_counts' are required");
    }
    if (pair_indices.size() < 2 || pair_indices.size() % 2 != 0) {
        throw std::invalid_argument("'pair_indices' must be a flat array of index pairs");
    }
    auto check_index = [&](int32_t v) {
        if (v < 0 || (size_t)v >= q.n_texts) {
            throw std::invalid_argument("input index out of range");
        }
    };
    std::vector<std::vector<size_t>> groups;
    size_t off = 0;
    for (int32_t cnt : member_counts) {
        if (cnt <= 0 || off + (size_t)cnt > member_indices.size()) {
            throw std::invalid_argument("'member_counts' does not match 'member_indices'");
        }
        std::vector<size_t> g;
        for (int32_t k = 0; k < cnt; ++k) {
            const int32_t v = member_indices[off++];
            check_index(v);
            g.push_back((size_t)v);
        }
        groups.push_back(std::move(g));
    }
    if (off != member_indices.size()) {
        throw std::invalid_argument("'member_counts' does not cover 'member_indices'");
    }
    std::vector<std::pair<size_t, size_t>> pairs;
    for (size_t i = 0; i + 1 < pair_indices.size(); i += 2) {
        check_index(pair_indices[i]);
        check_index(pair_indices[i + 1]);
        pairs.emplace_back((size_t)pair_indices[i], (size_t)pair_indices[i + 1]);
    }
    std::vector<double> scores;
    if (verify_members(to_activations(std::move(q)), layers, groups, pairs, scores) != 0) {
        throw std::runtime_error("verify failed");
    }
    json j;
    j["n_pairs"] = pairs.size();
    j["n_groups"] = groups.size();
    j["scores"] = scores;
    return j;
}

} // namespace server
} // namespace si

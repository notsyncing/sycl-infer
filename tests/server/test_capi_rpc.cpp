// The C API plane: the JSON-RPC protocol, the handshake, generation and the
// research probes.  Model-backed (needs a GGUF), CPU backend, no HTTP:
//
//   ./build/test_capi_rpc /path/to/Qwen3.5-0.8B-Q4_K_M.gguf
//
// The calls are the same ones the Python binding makes in-process; what is new
// here is that they run on the worker's already-loaded engine over a separate
// listener, and that a capture waits for (or refuses) a busy worker.
#include <arpa/inet.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "capi_rpc.h"
#include "engine.h"
#include "jsonrpc.h"
#include "scheduler.h"

using namespace si;
using json = nlohmann::json;

static int g_fail = 0;
#define CHECK(cond, ...)                                                                                               \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                                                        \
            fprintf(stderr, __VA_ARGS__);                                                                               \
            fprintf(stderr, "\n");                                                                                     \
            g_fail++;                                                                                                  \
        }                                                                                                              \
    } while (0)

// A buffered NDJSON client: a streaming reply is several frames, so the test
// must not discard the bytes that arrived with the first one.
struct test_client {
    int fd = -1;
    std::string buf;
    int64_t next_id = 1;

    bool connect_to(int port) {
        fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) {
            return false;
        }
        struct sockaddr_in addr;
        std::memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        addr.sin_port = htons((uint16_t)port);
        addr.sin_addr.s_addr = inet_addr("127.0.0.1");
        if (::connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
            ::close(fd);
            fd = -1;
            return false;
        }
        return true;
    }
    bool send(const json & req) {
        const std::string out = rpc::frame(req);
        return ::send(fd, out.data(), out.size(), MSG_NOSIGNAL) == (ssize_t)out.size();
    }
    json recv() {
        char tmp[16384];
        for (;;) {
            const size_t nl = buf.find('\n');
            if (nl != std::string::npos) {
                const std::string line = buf.substr(0, nl);
                buf.erase(0, nl + 1);
                try {
                    return json::parse(line);
                } catch (...) {
                    return json();
                }
            }
            const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) {
                return json();
            }
            buf.append(tmp, (size_t)n);
        }
    }
    json ask(const std::string & method, const json & params = json::object()) {
        if (!send(rpc::make_request(next_id++, method, params))) {
            return json();
        }
        return recv();
    }
    void close() {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }
};

static bool ok(const json & reply) {
    return reply.contains("result") && !reply.contains("error");
}

static bool failed(const json & reply) {
    return reply.contains("error");
}

int main(int argc, char ** argv) {
    const char * model_path = argc > 1 ? argv[1] : "/path/to/Qwen3.5-0.8B-Q4_K_M.gguf";
    setenv("PF_DEVICE", "cpu", 1);
    try {
        engine_config ec;
        ec.model_path = model_path;
        ec.max_seq = 128;
        ec.n_blocks = 32;
        ec.max_slots = 2;
        engine e(ec);
        scheduler sched(e);
        sched.start();

        server::capi_rpc_config rc;
        rc.port = 0; // the kernel picks one
        rc.token = "sekrit";
        rc.model_id = "test-model";
        server::capi_server srv(e, &sched, rc);
        std::string err;
        CHECK(srv.start(err), "the C API server must start: %s", err.c_str());
        CHECK(srv.port() > 0, "the bound port must be readable");
        CHECK(srv.needs_token(), "a configured token must be required");

        test_client c;
        CHECK(c.connect_to(srv.port()), "connect");
        if (c.fd < 0) {
            srv.stop();
            sched.shutdown();
            return 1;
        }

        // ---- the handshake ----
        json r = c.ask("hello", {{"protocol", 1}});
        CHECK(failed(r), "a missing token must be refused");
        r = c.ask("hello", {{"protocol", 999}, {"token", "sekrit"}});
        CHECK(failed(r), "a wrong protocol version must be refused");
        r = c.ask("hello", {{"protocol", 1}, {"token", "sekrit"}});
        CHECK(ok(r), "the handshake must succeed");
        if (ok(r)) {
            const json & w = r["result"]["worker"];
            CHECK(w.value("model_id", std::string()) == "test-model", "the model id must be reported");
            CHECK(w.value("n_layer", 0) > 0, "the layer count must be reported");
            CHECK(w.value("n_ff", 0) > 0, "the FFN width must be reported");
            CHECK(w.value("n_embd", 0) > 0, "the embedding width must be reported");
            CHECK(w.value("prefill_chunk", 0) > 0, "the prefill chunk must be reported");
        }
        // a second connection starts unauthenticated again
        {
            test_client c2;
            CHECK(c2.connect_to(srv.port()), "second connect");
            if (c2.fd >= 0) {
                r = c2.ask("info");
                CHECK(failed(r), "a call before the handshake must be refused");
                c2.close();
            }
        }

        // ---- the model methods ----
        r = c.ask("info");
        CHECK(ok(r) && r["result"].value("model_id", std::string()) == "test-model", "info");
        r = c.ask("stats");
        CHECK(ok(r) && r["result"].contains("inflight"), "stats");
        r = c.ask("tokenize", {{"text", "hello world"}});
        CHECK(ok(r) && !r["result"]["ids"].empty(), "tokenize");
        const json ids = ok(r) ? r["result"]["ids"] : json::array();
        r = c.ask("detokenize", {{"ids", ids}});
        CHECK(ok(r) && r["result"].value("text", std::string()) == "hello world",
              "detokenize round trip");
        r = c.ask("render_chat", {{"messages", {{{"role", "user"}, {"content", "hi"}}}}});
        CHECK(ok(r) && !r["result"].value("text", std::string()).empty(), "render_chat");

        r = c.ask("generate", {{"prompt", "The capital of France is"},
                               {"options", {{"max_tokens", 8}, {"temperature", 0}}}});
        CHECK(ok(r), "generate: %s",
              r.value("error", json::object()).value("message", "").c_str());
        if (ok(r)) {
            CHECK(r["result"].value("completion_tokens", 0) > 0, "tokens generated");
            CHECK(!r["result"].value("text", std::string()).empty(), "text generated");
            CHECK(r["result"].value("prompt_tokens", 0) > 0, "the prompt was counted");
        }

        // streaming: token frames, then one generation frame
        {
            CHECK(c.send(rpc::make_request(c.next_id++, "chat",
                                           {{"messages", {{{"role", "user"}, {"content", "Say hi"}}}},
                                            {"stream", true},
                                            {"options", {{"max_tokens", 4}, {"temperature", 0}}}})),
                  "send the streaming request");
            int n_tokens = 0;
            bool done = false;
            for (int guard = 0; guard < 64 && !done; ++guard) {
                const json frame = c.recv();
                if (frame.contains("error")) {
                    CHECK(false, "streaming failed: %s", frame["error"].dump().c_str());
                    break;
                }
                const json & res = frame["result"];
                if (res.contains("token")) {
                    CHECK(res["token"].value("id", -1) >= 0, "a token id");
                    n_tokens++;
                } else if (res.contains("generation")) {
                    done = true;
                    CHECK(res["generation"].value("completion_tokens", 0) == n_tokens,
                          "the summary counts the streamed tokens (%d vs %d)", n_tokens,
                          res["generation"].value("completion_tokens", 0));
                } else {
                    CHECK(false, "unexpected stream frame");
                    break;
                }
            }
            CHECK(done && n_tokens > 0, "the stream must end with a generation frame");
        }

        r = c.ask("generate_batch", {{"prompts", {"one", "two"}},
                                     {"options", {{"max_tokens", 4}, {"temperature", 0}}}});
        CHECK(ok(r), "generate_batch");
        if (ok(r)) {
            CHECK(r["result"].is_array() && r["result"].size() == 2, "one result per prompt");
        }

        const std::vector<std::string> words = {"cat", "dog", "apple", "pear",
                                                "red", "blue", "table", "chair"};

        // ---- research.capture_ffn, one layer ----
        json params;
        params["texts"] = words;
        params["layer"] = 0;
        r = c.ask("research.capture_ffn", params);
        CHECK(ok(r), "research.capture_ffn must succeed: %s",
              r.value("error", json::object()).value("message", "").c_str());
        json act;
        if (ok(r)) {
            act = r["result"];
            CHECK(act.value("n_texts", (size_t)0) == words.size(), "one row per text");
            CHECK(act.value("n_layers", (size_t)0) == 1, "one layer");
            CHECK(act.value("n_ff", (size_t)0) == (size_t)e.m.hp.n_ff, "the FFN width");
            CHECK(!act.value("data", std::string()).empty(), "the tensor must be sent");
        }

        // ---- pattern + similarity ----
        if (!act.empty()) {
            r = c.ask("research.pattern_top", {{"activations", act}, {"options", {{"top_k", 16}}}});
            CHECK(ok(r), "research.pattern_top must succeed");
            json pat;
            if (ok(r)) {
                pat = r["result"];
                CHECK(pat.value("n_texts", (size_t)0) == words.size(), "pattern rows");
                CHECK(pat.value("top_k", (size_t)0) == 16, "pattern top-k");
                CHECK(!pat.value("ids", std::string()).empty(), "the ids must be sent");
            }
            if (!pat.empty()) {
                r = c.ask("research.similarity", {{"pattern", pat}});
                CHECK(ok(r), "similarity from a pattern must succeed");
                if (ok(r)) {
                    const json & sim = r["result"];
                    const size_t n = sim.value("n", (size_t)0);
                    CHECK(n == words.size(), "the matrix is n_texts x n_texts");
                    const json & mat = sim["matrix"];
                    CHECK(mat.is_array() && mat.size() == n * n, "the matrix is flat n*n");
                    for (size_t i = 0; i < n && mat.size() == n * n; ++i) {
                        CHECK(std::isfinite(mat[i * n + i].get<double>()), "the diagonal is finite");
                        CHECK(std::fabs(mat[i * n + i].get<double>() - 1.0) < 1e-9, "the diagonal is 1");
                        for (size_t k = 0; k < n; ++k) {
                            CHECK(std::isfinite(mat[i * n + k].get<double>()), "every score is finite");
                        }
                    }
                }
                // the activations form is the same computation
                r = c.ask("research.similarity", {{"activations", act}, {"options", {{"top_k", 16}}}});
                CHECK(ok(r), "similarity from activations must succeed");
            }
            // an invalid layer is an error, not a crash
            r = c.ask("research.similarity", {{"pattern", pat}, {"layers", {999}}});
            CHECK(failed(r), "an out-of-range layer must be refused");
        }

        // ---- capture_hidden (equal token counts) ----
        r = c.ask("research.capture_hidden", {{"texts", {"cat", "cat"}}});
        CHECK(ok(r), "research.capture_hidden must succeed");
        if (ok(r)) {
            CHECK(r["result"].value("n_texts", (size_t)0) == 2, "hidden rows");
            CHECK(r["result"].value("n_layers", (size_t)0) == (size_t)e.m.hp.n_layer, "hidden layers");
            CHECK(r["result"].value("n_embd", (size_t)0) == (size_t)e.m.hp.n_embd, "hidden width");
        }

        // ---- embedding ----
        r = c.ask("research.embedding", {{"texts", words}});
        CHECK(ok(r), "research.embedding must succeed");
        if (ok(r)) {
            CHECK(r["result"].value("n_texts", (size_t)0) == words.size(), "embedding rows");
            CHECK(r["result"].value("n_embd", (size_t)0) == (size_t)e.m.hp.n_embd, "embedding width");
        }

        // ---- shared concepts ----
        if (!act.empty()) {
            r = c.ask("research.shared_concepts",
                      {{"background", act},
                       {"words", words},
                       {"concepts", {{"n_concepts", 4}, {"layers", {0}}, {"seed", 7}}},
                       {"query", act},
                       {"indices", {0, 1}},
                       {"top", 3}});
            CHECK(ok(r), "research.shared_concepts must succeed");
            if (ok(r)) {
                CHECK(r["result"].value("n", (size_t)0) > 0, "at least one shared concept");
                CHECK(std::isfinite(r["result"].value("shared_total", -1.0)),
                      "shared_total is finite");
            }
            r = c.ask("research.verify_candidates",
                      {{"background", act},
                       {"words", words},
                       {"concepts", {{"n_concepts", 4}, {"layers", {0}}}},
                       {"query", act},
                       {"member_indices", {0, 2}},
                       {"member_counts", {2}},
                       {"pair_indices", {1, 3}}});
            CHECK(ok(r), "research.verify_candidates must succeed");
            if (ok(r)) {
                CHECK(r["result"].value("n_pairs", (size_t)0) == 1, "one pair");
                CHECK(r["result"].value("n_groups", (size_t)0) == 1, "one group");
                CHECK(r["result"]["scores"].size() == 1, "one score");
            }
        }

        // ---- quiesce: a busy worker refuses, an idle one captures ----
        {
            const std::vector<int> prompt = e.tk.encode("The quick brown fox", /*parse_special=*/true);
            gen_params gp;
            gp.max_tokens = 256;
            gp.temperature = 0.f;
            gp.top_p = 1.f;
            gp.top_k = 1;
            auto seq = sched.submit(prompt, gp, {});
            for (int i = 0; i < 200 && sched.inflight() == 0; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            r = c.ask("research.capture_ffn", {{"texts", {"cat"}}, {"layer", 0}, {"wait_ms", 0}});
            CHECK(failed(r), "a capture on a busy worker must be refused");
            seq->cancel();
            for (int i = 0; i < 400 && sched.inflight() > 0; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            CHECK(sched.inflight() == 0, "the cancelled request must retire");
            r = c.ask("research.capture_ffn", {{"texts", {"cat"}}, {"layer", 0}, {"wait_ms", 5000}});
            CHECK(ok(r), "a capture on an idle worker must succeed");
            // and admission resumes afterwards
            auto seq2 = sched.submit(prompt, gp, {});
            for (int i = 0; i < 200 && sched.inflight() == 0; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            CHECK(sched.inflight() > 0, "admission must resume after the quiesce");
            seq2->cancel();
        }

        // ---- unknown method / bad params ----
        r = c.ask("nope");
        CHECK(failed(r), "an unknown method must be an error");
        r = c.ask("research.capture_ffn", {{"texts", {"cat"}}, {"layer", 9999}});
        CHECK(failed(r), "an out-of-range layer must be refused");

        c.close();
        srv.stop();
        sched.shutdown();
    } catch (const std::exception & ex) {
        fprintf(stderr, "exception: %s\n", ex.what());
        return 1;
    }
    if (g_fail) {
        fprintf(stderr, "%d check(s) failed\n", g_fail);
        return 1;
    }
    printf("C API plane: all checks passed\n");
    return 0;
}

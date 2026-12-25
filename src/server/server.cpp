#include "log.h"

#include "server.h"

#include "control.h"
#include "capi_rpc.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <csignal>
#include <cstdlib>
#include <ctime>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <ratio>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include "chat.h"
#include "chat_util.h"
#include "engine.h"
#include "httplib.h"
#include "image.h"
#include "json_util.h"
#include "kernels.h"
#include "media_fetch.h"
#include "multimodal.h"
#include "pipeline/registry.h"
#include "pipeline_http.h"
#include "request.h"
#include "response.h"
#include "response_parser.h"
#include "sampler.h"
#include "sse.h"
#include "url_fetch.h"
#include "video.h"
#include "audio.h"
#include "audio_model.h"
#include "scheduler.h"
#include "vision.h"
#include "common/env.h"
#include "common/score_math.h"

using json = nlohmann::json;

namespace si {

namespace {

json with_server_timing(json body, double prefill_ms, long long prompt_tokens, long long cached_tokens) {
    body["system_fingerprint"] = server_build_fingerprint();
    json tj = prefill_timings_json(prompt_tokens - cached_tokens, cached_tokens, prefill_ms);
    if (!tj.is_null()) {
        body["timings"] = std::move(tj);
    }
    return body;
}

int64_t wall_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::system_clock::now().time_since_epoch())
            .count();
}

// Optional per-request terminal trace for external verification harnesses
// (vLLM scheduler-trace schema).  Disabled unless PF_SERVER_TRACE_FILE is set;
// emitted only from the streaming producers, which own the request id, model,
// start time and terminal finish reason.
void emit_server_trace(const sse_session & sc, int64_t started_ns, const char * finish_reason, long long completion_tokens) {
    const char * path = std::getenv("PF_SERVER_TRACE_FILE");
    if (!path || !*path) {
        return;
    }
    json row = {{"schema_version", 1},
                {"source", "vllm::scheduler"},
                {"request_id", sc.id},
                {"model", sc.model},
                {"finish_reasons", json::array({finish_reason})},
                {"started_at_ns", started_ns},
                {"finished_at_ns", wall_ns()},
                {"completion_tokens", completion_tokens}};
    row["received_at_ns"] = wall_ns();
    std::string line = row.dump();
    line.push_back('\n');
    static std::mutex trace_mu;
    std::lock_guard<std::mutex> lk(trace_mu);
    int fd = ::open(path, O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd < 0) {
        return;
    }
    const char * p = line.data();
    size_t left = line.size();
    while (left > 0) {
        ssize_t n = ::write(fd, p, left);
        if (n <= 0) {
            break;
        }
        p += n;
        left -= (size_t)n;
    }
    ::close(fd);
}

// A request may be prepared on the HTTP worker and finished on an SSE producer
// thread.  std::mutex ownership cannot cross that boundary; this permit holds
// only a logical busy flag, taking its internal mutex separately on acquire and
// release, so its last owner may safely be either thread.
struct media_gate {
    std::mutex m;
    std::condition_variable cv;
    bool busy = false;

    void acquire() {
        std::unique_lock<std::mutex> lk(m);
        cv.wait(lk, [&] { return !busy; });
        busy = true;
    }
    void release() {
        {
            std::lock_guard<std::mutex> lk(m);
            busy = false;
        }
        cv.notify_one();
    }
};

struct media_permit {
    std::shared_ptr<media_gate> gate;
    explicit media_permit(std::shared_ptr<media_gate> g) : gate(std::move(g)) {
        gate->acquire();
    }
    ~media_permit() {
        gate->release();
    }
    media_permit(const media_permit &) = delete;
    media_permit & operator=(const media_permit &) = delete;
};




// SIGINT/SIGTERM only set this flag (async-signal-safe); a watchdog thread in
// serve() turns it into srv.stop() so the process unwinds normally (scheduler
// shutdown, then the engine destructor flushes the prefix cache).
std::atomic<bool> g_term_requested{false};
void on_term_signal(int) {
    g_term_requested.store(true);
}

// The control plane's `shutdown` takes exactly the same path as a signal:
// that is the path that flushes the prefix cache, so the router's graceful
// stop must not be a different thing.
void request_terminate() {
    g_term_requested.store(true);
}

// ---------------------------------------------------------------- vision input
// Loaded once at startup; the vision forward runs on the host and reads only
// the (immutable) mmproj weights, so the mutex serializes preprocessing/encode
// against other concurrent multimodal requests.
struct mm_server {
    vision_model vm;
    image_preproc_cfg cfg;
    bool ready = false;
    // audio tower (a separate mmproj GGUF); audio input requires it
    audio_model am;
    audio_preproc_cfg acfg;
    bool audio_ready = false;
    // video decode limits (server-configurable)
    int max_video_frames = 16;
    int max_video_side = 768;
    std::mutex m;
};
// ----------------------------------------------------------------- generation

// Holds back up to (longest stop - 1) bytes so a stop string split across token
// pieces is still detected before its prefix is streamed to the client.
struct stop_filter {
    const std::vector<std::string> & stops;
    std::string buf;
    size_t keep = 0;
    bool stopped = false;

    explicit stop_filter(const std::vector<std::string> & s) : stops(s) {
        for (const std::string & x : stops) {
            keep = std::max(keep, x.size());
        }
        keep = keep > 0 ? keep - 1 : 0;
    }
    std::string feed(const std::string & piece) {
        if (stopped) {
            return {};
        }
        buf += piece;
        size_t cut = std::string::npos;
        for (const std::string & s : stops) {
            if (s.empty()) {
                continue;
            }
            const size_t p = buf.find(s);
            if (p != std::string::npos) {
                cut = std::min(cut, p);
            }
        }
        if (cut != std::string::npos) {
            std::string out = buf.substr(0, cut);
            buf.clear();
            stopped = true;
            return out;
        }
        if (buf.size() > keep) {
            std::string out = buf.substr(0, buf.size() - keep);
            buf.erase(0, buf.size() - keep);
            return out;
        }
        return {};
    }
    std::string flush() {
        std::string out = buf;
        buf.clear();
        return out;
    }
};


gen_params gp_for_choice(const gen_params & gp, int c) {
    gen_params g = gp;
    if (gp.seed != 0) {
        g.seed = gp.seed + (uint64_t)c;
    }
    return g;
}

// The client's request id, echoed in the control report so a front end (the UI
// sends its own as X-Request-Id) can join its in-flight view with this worker's
// sequence.  It is client input and travels in every control report, so it is
// bounded and reduced to printable ASCII here: a raw header byte sequence could
// be invalid UTF-8, and nlohmann's dump() throws on that - which would kill the
// control connection thread, not just the report.
std::string request_tag(const httplib::Request & req) {
    const std::string raw = req.get_header_value("X-Request-Id");
    std::string tag;
    tag.reserve(std::min<size_t>(raw.size(), 128));
    for (const char ch : raw) {
        if (tag.size() >= 128) {
            break;
        }
        const unsigned char c = (unsigned char)ch;
        tag.push_back((c >= 0x20 && c < 0x7f) ? ch : '_');
    }
    return tag;
}

// Run one text sequence to completion, splitting the reply into reasoning /
// content / tool calls when `chat`.  For the plain completions endpoint the raw
// text lands in `out.content`.  When the request asks for logprobs (or best_of
// scoring) the per-token sampled details are collected too; otherwise the hot
// loop is exactly the pre-logprobs one.
void run_text_choice(scheduler & sched, const gen_params & gp, const std::vector<std::string> & stops,
                     std::vector<int> prompt, bool chat, bool thinking, bool parse_tools, choice_out & out,
                     const std::string & tag) {
    auto seq = sched.submit(std::move(prompt), gp, stops, 0, false, tag);
    stop_filter sf(stops);
    const bool collect = gp.wants_logprobs();
    const bool want_lp = gp.logprobs;
    lp_tracker lp_t;
    response_parser parser(thinking, parse_tools, [&](const response_piece & p) {
        if (p.kind == response_piece_kind::reasoning) {
            out.reasoning_tokens++;
            return;
        }
        if (p.kind != response_piece_kind::content || !want_lp) {
            return;
        }
        lp_fragment f;
        f.text = p.text;
        lp_t.attach(f);
        out.chat_lp.push_back(std::move(f));
    });
    sequence::token_out t;
    while (!sf.stopped && seq->pop_token(t)) {
        std::string emit = sf.feed(t.text);
        if (!emit.empty()) {
            if (chat) {
                if (want_lp) {
                    lp_t.on_token(t.id, t.logprob, t.top);
                }
                parser.feed(emit);
            } else {
                out.content += emit;
            }
        }
        if (collect) {
            if (t.id >= 0) {
                out.score += t.logprob;
            }
            out.tokens.push_back(std::move(t));
        }
    }
    if (!sf.stopped) {
        std::string tail = sf.flush();
        if (!tail.empty()) {
            if (chat) {
                parser.feed(tail);
            } else {
                out.content += tail;
            }
        }
    }
    if (chat) {
        parser.finish();
        out.reasoning = parser.reasoning();
        out.content = parser.content();
        out.tools = parser.tool_calls();
    }
    out.n_gen = seq->n_generated;
    out.prompt_tokens = seq->prompt_tokens;
    out.cached_tokens = seq->reused;
    out.prefill_ms = seq->pf_ms;
    if (chat && !out.tools.empty()) {
        out.finish = "tool_calls";
    } else {
        out.finish = sf.stopped ? "stop" : seq->finish_reason;
    }
}

void mm_piece(const std::string & piece, stop_filter & sf, response_parser * parser, choice_out & out, bool chat) {
    const std::string emit = sf.feed(piece);
    if (emit.empty()) {
        return;
    }
    if (chat) {
        const size_t before = parser->reasoning().size();
        parser->feed(emit);
        if (parser->reasoning().size() > before) {
            out.reasoning_tokens++;
        }
    } else {
        out.content += emit;
    }
}

// Run one multimodal prompt (single-sequence engine path, no scheduler).
// MTP is a *single-sequence* loop: it owns its sequence's block table and
// recurrent state, so it cannot join the scheduler and running it here means
// taking the engine for the whole generation.  That is the right trade for one
// request and the wrong one for many: measured on the 27B with 8 concurrent
// greedy 128-token requests, the scheduler's batched decode reaches 55.0 tok/s
// while this path serialises to 17.5 tok/s.  Worse, batching and MTP do not
// compose - the batched decode step is `59.0 + 10.7 ms per row`, and MTP spends
// k+1 = 5 rows per 2.49 emitted tokens (2.0 rows/token) against the plain
// decode's 1.0, so a hypothetical batched MTP loses to plain batching for S>=4
// (S=8: 25.1 vs 18.1 ms/token).  The server therefore defaults to the
// scheduler; set PF_MTP_SERVER=1 to route greedy requests through MTP instead
// (only worth it for a strictly single-request workload).
bool mtp_direct(const engine & e, const gen_params & gp, int n, bool logprobs) {
    // DeepSeek-V4.1-Flash has no batched/scheduler forward: its model-owned walk
    // owns the per-sequence window + compressed caches.  Route it through the
    // same direct generate() path MTP uses (one sequence, no logprobs).
    if (e.owns_request_path()) {
        // All ds41 requests take the direct path: the scheduler's batched
        // paged-KV forward does not exist for this model, so falling through
        // would corrupt/crash.  The callers loop `n` choices; logprobs are
        // reported as null (the model-owned sampler does not produce them).
        return true;
    }
    static const bool on = [] {
        const char * v = si::env::str("PF_MTP_SERVER");
        return v && atoi(v) != 0;
    }();
    return on && e.mtp.mtp_on && n == 1 && !logprobs && gp.speculative_greedy();
}

static void run_choice_engine(engine & e, const mm_prompt * mp, const std::vector<int> & prompt, const gen_params & gp,
                              const std::vector<std::string> & stops, bool chat, bool thinking, bool parse_tools,
                              choice_out & out, bool spec = false) {
    stop_filter sf(stops);
    response_parser parser(thinking, parse_tools, [](const response_piece &) {});
    utf8_stream_buffer ub;
    auto cb = [&](int tok) -> bool {
        const std::string piece = ub.push(e.tk.token_piece(tok));
        if (piece.empty()) {
            return true;
        }
        out.n_gen++;
        mm_piece(piece, sf, &parser, out, chat);
        return !sf.stopped;
    };
    if (mp) {
        e.generate_mm(*mp, gp, cb);
    } else if (spec) {
        // The direct MTP branch: the architecture's own draft/verify loop when
        // it has one (qwen4exp's NextN), else the generic spec loop.
        e.generate_spec(prompt, gp, cb);
    } else {
        e.generate(prompt, gp, cb);
    }
    // The direct path bypasses the scheduler (and therefore sequence::reused);
    // a model-owned forward reports its own prefix-cache hit here.
    out.cached_tokens = (int)e.last_cached_tokens();
    const std::string tail = ub.flush();
    if (!tail.empty() && !sf.stopped) {
        mm_piece(tail, sf, &parser, out, chat);
    }
    if (!sf.stopped) {
        const std::string rest = sf.flush();
        if (!rest.empty()) {
            mm_piece(rest, sf, &parser, out, chat);
        }
    }
    if (chat) {
        parser.finish();
        out.reasoning = parser.reasoning();
        out.content = parser.content();
        out.tools = parser.tool_calls();
    }
    out.prompt_tokens = mp ? (int)mp->tokens.size() : (int)prompt.size();
    if (chat && !out.tools.empty()) {
        out.finish = "tool_calls";
    } else {
        out.finish = sf.stopped ? "stop" : "length";
    }
}

void run_mm_choice(engine & e, const mm_prompt & mp, const gen_params & gp, const std::vector<std::string> & stops,
                   bool chat, bool thinking, bool parse_tools, choice_out & out) {
    run_choice_engine(e, &mp, {}, gp, stops, chat, thinking, parse_tools, out);
}

void run_mtp_choice(engine & e, const std::vector<int> & prompt, const gen_params & gp,
                    const std::vector<std::string> & stops, bool chat, bool thinking, bool parse_tools,
                    choice_out & out) {
    // The HTTP layer turns an escaping exception into an empty 500; say what it
    // was in the worker log before rethrowing.
    try {
        run_choice_engine(e, nullptr, prompt, gp, stops, chat, thinking, parse_tools, out, /*spec=*/true);
    } catch (const std::exception & ex) {
        si::logf("[mtp] direct generation failed: %s\n", ex.what());
        throw;
    }
}
void stream_chat_text_choice(std::shared_ptr<sse_session> sc, scheduler & sched, int index, std::vector<int> prompt,
                             const gen_params & gp, const std::vector<std::string> & stops, bool thinking,
                             bool parse_tools, const std::string & tag) {
    const int64_t trace_start = wall_ns();
    try {
        auto seq = sched.submit(std::move(prompt), gp, stops, 0, false, tag);
        sc->track(seq); // a client disconnect must free the slot too
        sc->q->push(
            "data: " + dump_json(chat_chunk(sc->id, sc->model, sc->created, index, {{"role", "assistant"}}, nullptr))
            + "\n\n");
        int tool_index = 0;
        long long reasoning_tokens = 0;
        const bool want_lp = gp.logprobs;
        lp_tracker lp_t;
        response_parser parser(thinking, parse_tools, [&](const response_piece & p) {
            json delta;
            json lpj;
            if (p.kind == response_piece_kind::reasoning) {
                reasoning_tokens++;
                delta = {{"reasoning_content", p.text}};
            } else if (p.kind == response_piece_kind::content) {
                delta = {{"content", p.text}};
                if (want_lp) {
                    lp_fragment f;
                    f.text = p.text;
                    lp_t.attach(f);
                    lpj = chat_logprobs_json(std::vector<lp_fragment>{std::move(f)}, sched.e.tk);
                }
            } else {
                json call = {{"index", tool_index},
                             {"id", p.call.id},
                             {"type", "function"},
                             {"function", {{"name", p.call.name}, {"arguments", p.call.arguments}}}};
                delta = {{"tool_calls", json::array({call})}};
                tool_index++;
            }
            sc->q->push("data: "
                        + dump_json(chat_chunk(sc->id, sc->model, sc->created, index, delta, nullptr, lpj)) + "\n\n");
        });
        stop_filter sf(stops);
        sequence::token_out t;
        while (!sf.stopped && seq->pop_token(t)) {
            const std::string emit = sf.feed(t.text);
            if (!emit.empty()) {
                if (want_lp) {
                    lp_t.on_token(t.id, t.logprob, t.top);
                }
                parser.feed(emit);
            }
        }
        if (!sf.stopped) {
            const std::string tail = sf.flush();
            if (!tail.empty()) {
                parser.feed(tail);
            }
        }
        parser.finish();
        const std::string finish = sf.stopped ? "stop"
                                              : (parser.tool_calls().empty() ? seq->finish_reason : "tool_calls");
        json final_chunk = chat_chunk(sc->id, sc->model, sc->created, index, json::object(), finish);
        json tj = prefill_timings_json(seq->prompt_tokens - seq->reused, seq->reused, seq->pf_ms);
        if (!tj.is_null()) {
            final_chunk["timings"] = std::move(tj);
        }
        sc->q->push("data: " + dump_json(final_chunk) + "\n\n");
        const bool aborted = sc->cancelled();
        const char * trace_reason =
                aborted ? "abort" : (finish == "length" ? "length" : "stop");
        emit_server_trace(*sc, trace_start, trace_reason, seq->n_generated);
        sc->choice_done(seq->prompt_tokens, seq->n_generated, reasoning_tokens, seq->reused, seq->pf_ms);
    } catch (const std::exception &) {
        sse_error(sc, index, "generation failed");
        emit_server_trace(*sc, trace_start, sc->cancelled() ? "abort" : "stop", 0);
        sc->choice_done(0, 0);
    }
}

void stream_chat_mm_choices(std::shared_ptr<sse_session> sc, engine & e, const mm_prompt & mp, const gen_params & gp,
                            const std::vector<std::string> & stops, int n, bool thinking, bool parse_tools) {
    for (int c = 0; c < n; c++) {
        try {
            sc->q->push("data: "
                        + dump_json(chat_chunk(sc->id, sc->model, sc->created, c, {{"role", "assistant"}}, nullptr))
                        + "\n\n");
            int tool_index = 0;
            long long reasoning_tokens = 0;
            response_parser parser(thinking, parse_tools, [&](const response_piece & p) {
                json delta = chat_delta_json(p, tool_index, reasoning_tokens);
                sc->q->push("data: " + dump_json(chat_chunk(sc->id, sc->model, sc->created, c, delta, nullptr))
                            + "\n\n");
            });
            stop_filter sf(stops);
            utf8_stream_buffer ub;
            int n_gen = 0;
            auto cb = [&](int tok) -> bool {
                const std::string piece = ub.push(e.tk.token_piece(tok));
                if (piece.empty()) {
                    return true;
                }
                n_gen++;
                const std::string emit = sf.feed(piece);
                if (!emit.empty()) {
                    parser.feed(emit);
                }
                return !sf.stopped && !sc->cancelled();
            };
            e.generate_mm(mp, gp_for_choice(gp, c), cb);
            const std::string tail = ub.flush();
            if (!tail.empty() && !sf.stopped) {
                const std::string emit = sf.feed(tail);
                if (!emit.empty()) {
                    parser.feed(emit);
                }
            }
            if (!sf.stopped) {
                const std::string rest = sf.flush();
                if (!rest.empty()) {
                    parser.feed(rest);
                }
            }
            parser.finish();
            const std::string finish =
                sf.stopped ? "stop" : (parser.tool_calls().empty() ? std::string("length") : std::string("tool_calls"));
            sc->q->push(
                "data: " + dump_json(chat_chunk(sc->id, sc->model, sc->created, c, json::object(), finish)) + "\n\n");
            sc->choice_done((int)mp.tokens.size(), n_gen, reasoning_tokens, 0);
        } catch (const std::exception &) {
            sse_error(sc, c, "multimodal generation failed");
            sc->choice_done(0, 0);
        }
    }
}

// SSE variant of run_mtp_choice: the streaming skeleton is the multimodal one
// (the scheduler is not involved), only the generator call differs.
void stream_chat_mtp_choices(std::shared_ptr<sse_session> sc, engine & e, std::vector<int> prompt,
                             const gen_params & gp, const std::vector<std::string> & stops, int n, bool thinking,
                             bool parse_tools) {
    for (int c = 0; c < n; c++) {
        try {
            sc->q->push("data: "
                        + dump_json(chat_chunk(sc->id, sc->model, sc->created, c, {{"role", "assistant"}}, nullptr))
                        + "\n\n");
            int tool_index = 0;
            long long reasoning_tokens = 0;
            response_parser parser(thinking, parse_tools, [&](const response_piece & p) {
                json delta = chat_delta_json(p, tool_index, reasoning_tokens);
                sc->q->push("data: " + dump_json(chat_chunk(sc->id, sc->model, sc->created, c, delta, nullptr))
                            + "\n\n");
            });
            stop_filter sf(stops);
            utf8_stream_buffer ub;
            int n_gen = 0;
            auto cb = [&](int tok) -> bool {
                const std::string piece = ub.push(e.tk.token_piece(tok));
                if (piece.empty()) {
                    return true;
                }
                n_gen++;
                const std::string emit = sf.feed(piece);
                if (!emit.empty()) {
                    parser.feed(emit);
                }
                return !sf.stopped && !sc->cancelled();
            };
            e.generate(prompt, gp_for_choice(gp, c), cb);
            const int cached_tokens = (int)e.last_cached_tokens();
            const std::string tail = ub.flush();
            if (!tail.empty() && !sf.stopped) {
                const std::string emit = sf.feed(tail);
                if (!emit.empty()) {
                    parser.feed(emit);
                }
            }
            if (!sf.stopped) {
                const std::string rest = sf.flush();
                if (!rest.empty()) {
                    parser.feed(rest);
                }
            }
            parser.finish();
            const std::string finish =
                sf.stopped ? "stop" : (parser.tool_calls().empty() ? std::string("length") : std::string("tool_calls"));
            sc->q->push("data: " + dump_json(chat_chunk(sc->id, sc->model, sc->created, c, json::object(), finish))
                        + "\n\n");
            sc->choice_done((int)prompt.size(), n_gen, reasoning_tokens, cached_tokens);
        } catch (const std::exception &) {
            sse_error(sc, c, "mtp generation failed");
            sc->choice_done(0, 0);
        }
    }
}

void stream_completion_text_choice(std::shared_ptr<sse_session> sc, scheduler & sched, int index,
                                   std::vector<int> prompt, const gen_params & gp,
                                   const std::vector<std::string> & stops, bool echo, const std::string & prompt_text,
                                   const std::string & suffix, const std::string & tag) {
    const int64_t trace_start = wall_ns();
    try {
        auto send = [&](const std::string & t) {
            if (t.empty()) {
                return;
            }
            sc->q->push("data: " + dump_json(text_chunk(sc->id, sc->model, sc->created, index, t, nullptr)) + "\n\n");
        };
        if (echo) {
            send(prompt_text);
        }
        auto seq = sched.submit(std::move(prompt), gp, stops, 0, false, tag);
        sc->track(seq); // a client disconnect must free the slot too
        stop_filter sf(stops);
        sequence::token_out t;
        while (!sf.stopped && seq->pop_token(t)) {
            const std::string emit = sf.feed(t.text);
            json lpj;
            if (gp.logprobs && t.id >= 0) {
                lpj = completion_logprobs_json(std::vector<sequence::token_out>{t}, sched.e.tk);
            }
            if (!emit.empty() || !lpj.is_null()) {
                sc->q->push("data: "
                            + dump_json(text_chunk(sc->id, sc->model, sc->created, index, emit, nullptr, lpj))
                            + "\n\n");
            }
        }
        if (!sf.stopped) {
            send(sf.flush());
        }
        send(suffix);
        const std::string finish = sf.stopped ? "stop" : seq->finish_reason;
        json final_chunk = text_chunk(sc->id, sc->model, sc->created, index, "", finish);
        json tj = prefill_timings_json(seq->prompt_tokens - seq->reused, seq->reused, seq->pf_ms);
        if (!tj.is_null()) {
            final_chunk["timings"] = std::move(tj);
        }
        sc->q->push("data: " + dump_json(final_chunk) + "\n\n");
        const bool aborted = sc->cancelled();
        const char * trace_reason = aborted ? "abort" : (finish == "length" ? "length" : "stop");
        emit_server_trace(*sc, trace_start, trace_reason, seq->n_generated);
        sc->choice_done(seq->prompt_tokens, seq->n_generated, 0, seq->reused, seq->pf_ms);
    } catch (const std::exception &) {
        emit_server_trace(*sc, trace_start, sc->cancelled() ? "abort" : "stop", 0);
        sc->choice_done(0, 0);
    }
}
} // namespace

// Run a multimodal prompt on the single-sequence path, forwarding decoded text
// pieces to `on_piece` (return false to stop early).
int serve(engine & e, const server_config & cfg) {
    scheduler sched(e);
    sched.start();

    // ---- the control plane -------------------------------------------------
    // The router's channel for everything the OpenAI API does not carry: the
    // model's identity, the device memory it occupies (which is what drives
    // the router's VRAM admission), and a graceful stop.
    const auto start_time = std::chrono::steady_clock::now();
    auto make_report = [&]() -> control_report {
        control_report r;
        for (const engine::device_mem_info & d : e.device_memory()) {
            control_report::device_t dd;
            dd.index = d.index;
            dd.name = d.name;
            dd.total_vram_bytes = d.total_vram_bytes;
            dd.free_vram_bytes = d.free_vram_bytes;
            dd.driver_free_vram_bytes = d.driver_free_vram_bytes;
            dd.used_bytes = d.used_bytes;
            dd.kv_bytes = d.kv_bytes;
            r.devices.push_back(dd);
        }
        r.kv_used_bytes = e.kv_bytes_total();
        r.kv_cap_bytes = e.kv_bytes_cap();
        r.kv_pool_blocks = e.pool_blocks;
        r.kv_pool_cap = e.pool_cap;
        r.kv_used_blocks = e.pool_used_blocks();
        r.pc_vram_bytes = e.pc_vram_bytes;
        r.pc_ram_records = e.pc_ram_records();
        r.pc_disk_records = e.pc_disk_records();
        r.host_rss_bytes = host_rss_bytes();
        r.inflight = sched.inflight();
        for (const scheduler::progress_row & p : sched.progress()) {
            control_report::sequence_t sq;
            sq.id = p.id;
            sq.tag = p.tag;
            sq.slot = p.slot;
            sq.prompt_tokens = p.prompt_tokens;
            sq.prefill_done = p.prefill_done;
            sq.generated = p.generated;
            sq.cached = p.cached;
            sq.phase = p.phase;
            sq.age_ms = p.age_ms;
            r.sequences.push_back(std::move(sq));
        }
        r.uptime_s = (int64_t)std::chrono::duration_cast<std::chrono::seconds>(
                         std::chrono::steady_clock::now() - start_time)
                         .count();
        if (const std::string * name = e.m.gguf.get_str("general.name"); name && !name->empty()) {
            r.model_id = *name;
        }
        r.max_seq = e.max_seq;
        r.n_vocab = e.m.hp.n_vocab;
        r.n_layer = e.m.hp.n_layer;
        return r;
    };
    control_server ctl(make_report, []() { request_terminate(); }, cfg.control_token);
    if (cfg.control_port > 0) {
        std::string err;
        if (!ctl.start(cfg.control_host, cfg.control_port, err)) {
            si::logf("[ctl] %s\n", err.c_str());
        } else {
            si::logf("[ctl] control plane on %s:%d%s\n", cfg.control_host.c_str(), ctl.port(),
                    ctl.needs_token() ? " (token required)" : " (NO token: loopback only)");
            if (cfg.control_host != "127.0.0.1" && cfg.control_host != "localhost" && !ctl.needs_token()) {
                si::logf(
                        "[ctl] bound to %s with NO token - anyone who can reach it can stop this worker and "
                        "read its device report; set --control-token or keep it on a private network\n",
                        cfg.control_host.c_str());
            }
        }
    }

    // ---- the C API plane ---------------------------------------------------
    // A third listener, only when asked for: the Python binding's whole
    // surface runs on this process's loaded model (the reason a UI hook can
    // reuse it instead of loading a second copy).  Its dispatch is
    // src/server/capi_rpc.cpp.
    server::capi_rpc_config ccfg;
    ccfg.host = cfg.capi_host;
    ccfg.port = cfg.capi_port;
    ccfg.token = cfg.capi_token;
    ccfg.model_id = cfg.model_id;
    server::capi_server capi_plane(e, &sched, std::move(ccfg));
    if (cfg.capi_port > 0) {
        std::string err;
        if (!capi_plane.start(err)) {
            si::logf("[capi] %s\n", err.c_str());
        } else {
            si::logf("[capi] C API plane on %s:%d%s\n", cfg.capi_host.c_str(), capi_plane.port(),
                    capi_plane.needs_token() ? " (token required)" : " (NO token: loopback only)");
            if (cfg.capi_host != "127.0.0.1" && cfg.capi_host != "localhost" &&
                !capi_plane.needs_token()) {
                si::logf(
                        "[capi] bound to %s with NO token - anyone who can reach it can generate, run "
                        "probes and reset this worker's state; set --capi-token or keep it on a private "
                        "network\n",
                        cfg.capi_host.c_str());
            }
        }
    }

    auto mm_req = std::make_shared<media_gate>();
    mm_server mm;
    if (!cfg.mmproj_path.empty()) {
        try {
            mm.vm.load(cfg.mmproj_path, e.m.prof ? e.m.prof->vision : model_profile::vision_kind::none);
            if (mm.vm.hp.proj_dim != e.m.hp.n_embd) {
                throw std::runtime_error("vision projector output width != text n_embd");
            }
            mm.cfg.patch_size = mm.vm.hp.patch_size;
            mm.cfg.merge = mm.vm.hp.merge;
            const int patch_area = mm.cfg.patch_size * mm.cfg.patch_size * mm.cfg.merge * mm.cfg.merge;
            mm.cfg.min_pixels = mm.vm.hp.min_pixels;
            mm.cfg.max_pixels = kMaxImgTokens * patch_area;
            for (int c = 0; c < 3; c++) {
                mm.cfg.mean[c] = mm.vm.hp.mean[c];
                mm.cfg.std[c] = mm.vm.hp.std[c];
            }
            mm.ready = true;
            si::logf("[mm] vision projector loaded: %s (%d layers, %dx%d patches, merge %d)\n",
                    cfg.mmproj_path.c_str(), mm.vm.hp.n_layer, mm.vm.hp.image_size, mm.vm.hp.image_size,
                    mm.vm.hp.merge);
        } catch (const std::exception & ex) {
            si::logf("[mm] cannot load mmproj %s: %s (image input disabled)\n", cfg.mmproj_path.c_str(),
                    ex.what());
        }
    }
    if (!cfg.audio_mmproj_path.empty()) {
        try {
            mm.am.load(cfg.audio_mmproj_path);
            mm.acfg.sample_rate = mm.am.hp.sample_rate;
            mm.acfg.n_fft = mm.am.hp.n_fft;
            mm.acfg.hop = mm.am.hp.hop;
            mm.acfg.n_mel = mm.am.hp.n_mel;
            mm.acfg.f_min = mm.am.hp.f_min;
            mm.acfg.f_max = mm.am.hp.f_max;
            mm.audio_ready = true;
            si::logf("[mm] audio projector loaded: %s (n_layer=%d, n_embd=%d, proj_dim=%d)\n",
                    cfg.audio_mmproj_path.c_str(), mm.am.hp.n_layer, mm.am.hp.n_embd, mm.am.hp.proj_dim);
        } catch (const std::exception & ex) {
            si::logf("[mm] cannot load audio mmproj %s: %s (audio input disabled)\n",
                    cfg.audio_mmproj_path.c_str(), ex.what());
        }
    }
    mm.max_video_frames = cfg.max_video_frames;
    mm.max_video_side = cfg.max_video_side;

    // model id / metadata advertised by /v1/models
    std::string model_id = cfg.model_id;
    if (const std::string * name = e.m.gguf.get_str("general.name"); name != nullptr && !name->empty()) {
        model_id = *name;
    }
    const uint64_t model_created = (uint64_t)time(nullptr);
    json model_entry = {{"id", model_id},
                        {"object", "model"},
                        {"created", model_created},
                        {"owned_by", "local"},
                        {"meta", {{"n_ctx", e.max_seq}, {"n_vocab", e.m.hp.n_vocab}, {"n_layer", e.m.hp.n_layer}}}};

    // Request-level pipelines are registered here, at startup, and only here.
    // The registry is empty by default: every pipeline has to pass the
    // admission rule in docs/design/22-pipelines.md before it belongs in the
    // worker process.
    pipeline_registry pipelines;

    httplib::Server srv;
    srv.set_read_timeout(3600, 0);
    srv.set_write_timeout(3600, 0);
    srv.set_payload_max_length(64 * 1024 * 1024);

    auto cors = [](httplib::Response & res) {
        res.set_header("Access-Control-Allow-Origin", "*");
        res.set_header("Access-Control-Allow-Headers", "*");
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    };
    srv.Options(".*", [=](const httplib::Request &, httplib::Response & res) {
        cors(res);
        res.status = 204;
    });

    auto set_json = [](httplib::Response & res, int status, const json & j) {
        res.status = status;
        res.set_content(dump_json(j), "application/json");
    };
    auto bad_request = [&](httplib::Response & res, const std::string & msg, const std::string & type) {
        set_json(res, 400, {{"error", {{"message", msg}, {"type", type}}}});
    };
    // A pipeline id must not become a model alias by accident: the worker has
    // always ignored the chat body's `model`, which made any string "work".
    // Accept the model's own id (or the configured fallback) and reject the
    // rest; the router rewrites the id before forwarding, so its clients are
    // unaffected.
    auto reject_model = [&](const json & body, httplib::Response & res) {
        if (!body.contains("model") || body["model"].is_null()) {
            return false;
        }
        if (!body["model"].is_string()) {
            bad_request(res, "'model' must be a string", "invalid_request_error");
            return true;
        }
        const std::string m = body["model"].get<std::string>();
        if (model_id_accepted(m, model_id, cfg.model_id)) {
            return false;
        }
        set_json(res, 404, {{"error", {{"message", "model '" + m + "' not found"}, {"type", "invalid_request_error"}}}});
        return true;
    };
    // The prompt-length/emptiness policy lives in request.cpp so it can be
    // asserted without a socket; only the status and content type are here.
    auto reject_prompt = [&](size_t n_tok, httplib::Response & res) {
        const prompt_verdict v = check_prompt(e.max_seq, n_tok);
        if (v.ok) {
            return false;
        }
        // the verdict distinguishes the two refusals so the log matches the body:
        // logging both as context_length_exceeded reported an empty prompt as
        // "0 tokens > max_seq=N"
        if (v.too_long) {
            si::logf("[http] 400 context_length_exceeded: prompt=%zu tokens > max_seq=%d\n", n_tok, e.max_seq);
        } else {
            si::logf("[http] 400 invalid_request_error: prompt is empty\n");
        }
        res.status = 400;
        res.set_content(v.body, "application/json"); // already serialized by request.cpp
        return true;
    };

    srv.Get("/health", [](const httplib::Request &, httplib::Response & res) {
        res.set_content("{\"status\":\"ok\"}", "application/json");
    });

    auto handle_tokenize = [&](const httplib::Request & req, httplib::Response & res) {
        cors(res);
        json body;
        try {
            body = json::parse(req.body);
        } catch (...) {
            bad_request(res, "invalid json", "invalid_request_error");
            return;
        }
        if (reject_model(body, res)) {
            return;
        }
        tokenize_request_body tr;
        std::string err;
        if (!parse_tokenize_request(body, tr, err)) {
            bad_request(res, err, "invalid_request_error");
            return;
        }
        const std::vector<int> ids = e.tk.encode(tr.prompt, /*parse_special=*/true);
        std::vector<std::string> pieces;
        if (tr.return_token_strs) {
            pieces.reserve(ids.size());
            for (int id : ids) {
                pieces.push_back(e.tk.token_piece(id));
            }
        }
        set_json(res, 200, tokenize_response_json(ids, tr.return_token_strs ? &pieces : nullptr, e.max_seq));
    };
    srv.Post("/tokenize", handle_tokenize);
    srv.Post("/v1/tokenize", handle_tokenize);

    // Model discovery stays models-only.  The pipeline table is a separate
    // endpoint; a pipeline id must never appear here or become a model alias.
    pipeline_http_config pcfg;
    pcfg.model_id = model_id;
    pcfg.fallback_model_id = cfg.model_id;
    pcfg.model_entry_json = dump_json(model_entry);
    register_model_list_http(srv, pcfg);
    register_pipeline_http(srv, pipelines, e.m.prof, model_id);

    auto cors_sse = [](httplib::Response & res) {
        res.set_header("Cache-Control", "no-cache");
        res.set_header("Connection", "keep-alive");
    };

    auto handle_chat = [&](const httplib::Request & req, httplib::Response & res) {
        cors(res);
        json body;
        try {
            body = json::parse(req.body);
        } catch (...) {
            bad_request(res, "invalid json", "invalid_request_error");
            return;
        }
        if (reject_model(body, res)) {
            return;
        }
        std::vector<media_part> media;
        auto msgs = parse_messages(body, media);
        std::optional<bool> thinking_req = parse_thinking(body);
        // The template's own default applies when the request did not choose;
        // the effective value is read back from the rendered prompt below.
        bool thinking = thinking_req.value_or(false);
        const std::string tools_json = parse_tools_json(body);
        const bool parse_tools = !tools_json.empty();
        gen_params gp = parse_params(body, e.max_seq);
        {
            std::string gerr;
            if (!parse_guided(body, e.tk, gp, gerr)) {
                bad_request(res, gerr, "invalid_request_error");
                return;
            }
        }
        if (gp.guided) {
            // A JSON document cannot be preceded by a reasoning block, so a
            // guided request always renders without one.
            thinking_req = false;
        }
        auto stops = parse_stop(body);
        const int n = parse_n(body);
        const bool stream = body.value("stream", false);
        const bool include_usage = parse_include_usage(body);
        const std::string id = gen_id();
        const std::string tag = request_tag(req);
        const uint64_t created = (uint64_t)time(nullptr);
        const std::string model = body.value("model", model_id);

        if (!media.empty()) {
            bool need_visual = false, need_audio = false;
            for (const media_part & p : media) {
                need_visual |= p.kind == chat_part_kind::IMAGE || p.kind == chat_part_kind::VIDEO;
                need_audio |= p.kind == chat_part_kind::AUDIO;
            }
            if (need_visual && !mm.ready) {
                bad_request(res, "image/video input requires --mmproj", "invalid_request_error");
                return;
            }
            if (need_audio && !mm.audio_ready) {
                bad_request(res, "audio input requires --audio-mmproj", "invalid_request_error");
                return;
            }
            // multimodal requests share the engine's image-embedding buffer, so
            // they are serialized for their whole lifetime (build + generate)
            auto req_lk = std::make_shared<media_permit>(mm_req);
            mm_prompt mp;
            try {
                std::vector<mm_image> imgs;
                std::vector<mm_video> vids;
                std::vector<mm_audio> auds;
                std::vector<mm_media_ref> order;
                for (const media_part & p : media) {
                    std::vector<uint8_t> bytes;
                    std::string err;
                    if (!load_media_bytes(p, bytes, err)) {
                        throw std::runtime_error(err);
                    }
                    if (p.kind == chat_part_kind::IMAGE) {
                        std::vector<uint8_t> rgb;
                        int w = 0, h = 0;
                        if (!mm_image_decode_mem(bytes.data(), bytes.size(), rgb, w, h, &err)) {
                            throw std::runtime_error(err);
                        }
                        imgs.push_back(mm_image_preprocess_vision(mm.vm, rgb.data(), w, h, mm.cfg));
                        order.push_back({MM_KIND_IMAGE, (int)imgs.size() - 1});
                    } else if (p.kind == chat_part_kind::VIDEO) {
                        mm_video vid;
                        const mm_video_fmt vfmt = {mm.max_video_frames, mm.max_video_side};
                        if (!mm_video_decode_mem(bytes.data(), bytes.size(), vfmt, vid, &err)) {
                            throw std::runtime_error(err);
                        }
                        vids.push_back(std::move(vid));
                        order.push_back({MM_KIND_VIDEO, (int)vids.size() - 1});
                    } else if (p.kind == chat_part_kind::AUDIO) {
                        mm_audio aud;
                        if (!mm_audio_decode_bytes(bytes.data(), bytes.size(), mm.acfg, aud, &err)) {
                            throw std::runtime_error(err);
                        }
                        auds.push_back(std::move(aud));
                        order.push_back({MM_KIND_AUDIO, (int)auds.size() - 1});
                    }
                }
                const std::string rendered = render_chat(e.m.chat_template, msgs, true, thinking_req, tools_json);
                thinking = prompt_opens_thinking(rendered);
                // The request's own sampling fields win; everything else takes
                // the model card's preset for the mode this prompt really opens.
                if (e.m.prof) {
                    apply_profile_sampling(gp, *e.m.prof, thinking);
                }
                // Vision/audio encoding shares the engine queue and embedding
                // buffer with generation; do not enqueue it alongside a
                // scheduler forward even though only MM requests use that buffer.
                std::lock_guard<std::mutex> engine_lk(e.mtx);
                mp = mm_build_prompt_mixed_device(mm.vm, mm.am, e.q, e.tk, rendered, imgs, vids, auds, order,
                                                  e.m.hp.n_embd, e.d_img_embd, mm.max_video_frames);
            } catch (const std::exception & ex) {
                bad_request(res, ex.what(), "invalid_request_error");
                return;
            }
            if (reject_prompt(mp.tokens.size(), res)) {
                return;
            }

            if (!stream) {
                json choices = json::array();
                long long pu = 0, cu = 0, ru = 0, ca = 0;
                for (int c = 0; c < n; c++) {
                    choice_out out;
                    run_mm_choice(e, mp, gp_for_choice(gp, c), stops, true, thinking, parse_tools, out);
                    choices.push_back({{"index", c},
                                       {"message", chat_message_json(out, thinking)},
                                       {"finish_reason", out.finish},
                                       {"logprobs", nullptr}});
                    pu += out.prompt_tokens;
                    cu += out.n_gen;
                    ru += out.reasoning_tokens;
                    ca += out.cached_tokens;
                }
                set_json(res, 200,
                         with_server_timing({{"id", id},
                                             {"object", "chat.completion"},
                                             {"created", created},
                                             {"model", model},
                                             {"choices", choices},
                                             {"usage", usage_json(pu, cu, ru, ca)}},
                                            0.0, pu, ca));
                return;
            }

            auto sc = std::make_shared<sse_session>();
            sc->q = std::make_shared<sse_queue>();
            sc->remaining = n;
            sc->include_usage = include_usage;
            sc->usage_emitter = [](const sse_session & sc2) { sc2.q->push(sse_usage_frame(sc2)); };
            sc->chat = true;
            sc->id = id;
            sc->model = model;
            sc->created = created;
            sc->ths.emplace_back([&e, mp, gp, stops, n, thinking, parse_tools, sc, req_lk]() {
                stream_chat_mm_choices(sc, e, mp, gp, stops, n, thinking, parse_tools);
            });
            cors_sse(res);
            serve_sse_chunked(res, sc);
            return;
        }

        std::string text = render_chat(e.m.chat_template, msgs, true, thinking_req, tools_json);
        thinking = prompt_opens_thinking(text);
        // The request's own sampling fields win; everything else takes the
        // model card's preset for the mode this prompt really opens.
        if (e.m.prof) {
            apply_profile_sampling(gp, *e.m.prof, thinking);
        }
        static const bool srv_t = si::env::flag("PF_SRV_TIME");
        const auto t_tok0 = std::chrono::steady_clock::now();
        auto prompt = e.tk.encode(text);
        if (srv_t) {
            si::logf("[http] tokenize=%.2f ms chars=%zu tokens=%zu\n",
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tok0).count(),
                    text.size(), prompt.size());
        }
        if (reject_prompt(prompt.size(), res)) {
            return;
        }

        if (mtp_direct(e, gp, n, gp.logprobs)) {
            if (!stream) {
                choice_out out;
                run_mtp_choice(e, prompt, gp, stops, true, thinking, parse_tools, out);
                set_json(res, 200,
                         with_server_timing({{"id", id},
                                             {"object", "chat.completion"},
                                             {"created", created},
                                             {"model", model},
                                             {"choices", json::array({{{"index", 0},
                                                                       {"message", chat_message_json(out, thinking)},
                                                                       {"finish_reason", out.finish},
                                                                       {"logprobs", nullptr}}})},
                                             {"usage",
                                              usage_json(out.prompt_tokens, out.n_gen, out.reasoning_tokens, out.cached_tokens)}},
                                            0.0, out.prompt_tokens, out.cached_tokens));
                return;
            }
            auto sc = std::make_shared<sse_session>();
            sc->q = std::make_shared<sse_queue>();
            sc->remaining = n;
            sc->include_usage = include_usage;
            sc->usage_emitter = [](const sse_session & sc2) { sc2.q->push(sse_usage_frame(sc2)); };
            sc->chat = true;
            sc->id = id;
            sc->model = model;
            sc->created = created;
            sc->ths.emplace_back([&e, prompt, gp, stops, thinking, parse_tools, sc]() {
                stream_chat_mtp_choices(sc, e, prompt, gp, stops, 1, thinking, parse_tools);
            });
            cors_sse(res);
            serve_sse_chunked(res, sc);
            return;
        }

        if (!stream) {
            json choices = json::array();
            long long pu = 0, cu = 0, ru = 0, ca = 0;
            double pf_ms = 0.0;
            for (int c = 0; c < n; c++) {
                choice_out out;
                run_text_choice(sched, gp_for_choice(gp, c), stops, prompt, true, thinking, parse_tools, out, tag);
                json logprobs = gp.logprobs ? chat_logprobs_json(out.chat_lp, e.tk) : json();
                choices.push_back({{"index", c},
                                   {"message", chat_message_json(out, thinking)},
                                   {"finish_reason", out.finish},
                                   {"logprobs", logprobs}});
                pu += out.prompt_tokens;
                cu += out.n_gen;
                ru += out.reasoning_tokens;
                ca += out.cached_tokens;
                pf_ms += out.prefill_ms;
            }
            set_json(res, 200,
                     with_server_timing({{"id", id},
                                         {"object", "chat.completion"},
                                         {"created", created},
                                         {"model", model},
                                         {"choices", choices},
                                         {"usage", usage_json(pu, cu, ru, ca)}},
                                        pf_ms, pu, ca));
            return;
        }

        auto sc = std::make_shared<sse_session>();
        sc->q = std::make_shared<sse_queue>();
        sc->remaining = n;
        sc->include_usage = include_usage;
        sc->usage_emitter = [](const sse_session & sc2) { sc2.q->push(sse_usage_frame(sc2)); };
        sc->chat = true;
        sc->id = id;
        sc->model = model;
        sc->created = created;
        for (int c = 0; c < n; c++) {
            sc->ths.emplace_back([&sched, sc, c, prompt, gp, stops, thinking, parse_tools, tag]() {
                stream_chat_text_choice(sc, sched, c, prompt, gp_for_choice(gp, c), stops, thinking, parse_tools,
                                        tag);
            });
        }
        cors_sse(res);
        serve_sse_chunked(res, sc);
    };
    srv.Post("/v1/chat/completions", handle_chat);

    auto handle_completion = [&](const httplib::Request & req, httplib::Response & res) {
        cors(res);
        json body;
        try {
            body = json::parse(req.body);
        } catch (...) {
            bad_request(res, "invalid json", "invalid_request_error");
            return;
        }
        if (reject_model(body, res)) {
            return;
        }
        static const bool srv_t = si::env::flag("PF_SRV_TIME");
        const auto t_tok0 = std::chrono::steady_clock::now();
        completion_prompts cp = parse_completion_prompts(e.tk, body);
        if (srv_t) {
            size_t chars = 0;
            for (const std::string & t : cp.texts) {
                chars += t.size();
            }
            si::logf("[http] tokenize=%.2f ms chars=%zu prompts=%zu\n",
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tok0).count(),
                    chars, cp.tokens.size());
        }
        gen_params gp = parse_params(body, e.max_seq);
        // The completions endpoint has no chat template, so there is no
        // thinking mode to open: the instruct preset is the applicable one.
        if (e.m.prof) {
            apply_profile_sampling(gp, *e.m.prof, /*thinking=*/false);
        }
        {
            std::string gerr;
            if (!parse_guided(body, e.tk, gp, gerr)) {
                bad_request(res, gerr, "invalid_request_error");
                return;
            }
        }
        auto stops = parse_stop(body);
        const int n = parse_n(body);
        const bool stream = body.value("stream", false);
        const bool include_usage = parse_include_usage(body);
        const bool echo = body.value("echo", false);
        const std::string suffix = body.value("suffix", std::string());
        const std::string id = gen_id();
        const std::string tag = request_tag(req);
        const uint64_t created = (uint64_t)time(nullptr);
        const std::string model = body.value("model", model_id);

        for (const std::vector<int> & p : cp.tokens) {
            if (reject_prompt(p.size(), res)) {
                return;
            }
        }
        const int best_of = parse_best_of(body, n);
        if (best_of < n) {
            bad_request(res, "best_of must be >= n", "invalid_request_error");
            return;
        }
        if (stream && best_of > 1) {
            bad_request(res, "best_of is not supported with stream", "invalid_request_error");
            return;
        }
        const long long jobs = (long long)cp.tokens.size() * (long long)std::max(n, best_of);
        if (jobs > kMaxJobs) {
            bad_request(res, "prompt count * n (or best_of) exceeds the server limit", "invalid_request_error");
            return;
        }

        prompt_logprob_request plp;
        {
            std::string plp_err;
            if (!parse_prompt_logprob_request(body, plp, plp_err)) {
                bad_request(res, plp_err, "invalid_request_error");
                return;
            }
        }
        if (plp.present) {
            // vLLM score-reply contract: prompt logprobs are a prompt-only
            // request (max_tokens=0, non-stream).  The engine's scoring path
            // needs the whole engine state for a deterministic reset, so the
            // scheduler is closed and drained for the duration of each prompt.
            if (stream) {
                bad_request(res, "stream is not supported with prompt_logprobs", "invalid_request_error");
                return;
            }
            if (!completion_zero_max_tokens(body)) {
                bad_request(res, "prompt_logprobs requires max_tokens=0", "invalid_request_error");
                return;
            }
            if (best_of > n) {
                bad_request(res, "best_of is not supported with prompt_logprobs", "invalid_request_error");
                return;
            }
            if (!sched.quiesce(30000)) {
                set_json(res, 503,
                         {{"error", {{"message", "worker busy: cannot score prompt_logprobs while requests are active"},
                                     {"type", "server_error"}}}});
                return;
            }
            struct quiesce_guard {
                scheduler & s;
                ~quiesce_guard() {
                    s.unquiesce();
                }
            } qguard{sched};
            json choices = json::array();
            long long pu = 0, cu = 0, ca = 0;
            double pf_ms_total = 0.0;
            int index = 0;
            try {
                for (const std::vector<int> & ptoks : cp.tokens) {
                    const int L = (int)ptoks.size();
                    const int vocab = e.m.hp.n_vocab;
                    std::vector<json> rows((size_t)L, json(nullptr));
                    const auto t0 = std::chrono::steady_clock::now();
                    e.score_tokens(ptoks, 32, [&](int pos0, int nrows, const float * logits, int v) {
                        if (v != vocab) {
                            throw std::runtime_error("prompt_logprobs: vocab mismatch");
                        }
                        for (int r = 0; r < nrows; r++) {
                            const int p = pos0 + r;
                            if (p + 1 >= L) {
                                continue;
                            }
                            const int target = ptoks[(size_t)p + 1];
                            const score::row_stats st =
                                score::analyze_row(logits + (size_t)r * (size_t)vocab, vocab, target, plp.top_n);
                            if (!std::isfinite(st.target_logprob)) {
                                throw std::runtime_error("prompt_logprobs: non-finite target logprob");
                            }
                            std::vector<prompt_logprob_entry> top;
                            top.reserve(st.topk.size());
                            for (size_t i = 0; i < st.topk.size(); i++) {
                                top.push_back({st.topk[i].id, st.topk[i].logprob, (int)i + 1});
                            }
                            rows[(size_t)p + 1] = prompt_logprob_row_json(
                                target, st.target_logprob, st.target_rank, top, &e.tk);
                        }
                    });
                    pf_ms_total +=
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    for (int j = 0; j < n; j++) {
                        json choice = {{"index", index++},
                                       {"text", ""},
                                       {"finish_reason", "length"},
                                       {"logprobs", nullptr}};
                        json row_arr = json::array();
                        for (const json & r : rows) {
                            row_arr.push_back(r);
                        }
                        choice["prompt_logprobs"] = std::move(row_arr);
                        if (plp.return_token_ids) {
                            choice["prompt_token_ids"] = ptoks;
                            choice["token_ids"] = json::array();
                        }
                        if (plp.return_token_strs) {
                            std::vector<std::string> strs;
                            strs.reserve(ptoks.size());
                            for (int id : ptoks) {
                                strs.push_back(e.tk.token_piece(id));
                            }
                            choice["prompt_token_strs"] = std::move(strs);
                        }
                        choices.push_back(std::move(choice));
                        pu += L;
                    }
                }
            } catch (const std::exception & ex) {
                bad_request(res, ex.what(), "invalid_request_error");
                return;
            }
            set_json(res, 200,
                     with_server_timing({{"id", id},
                                         {"object", "text_completion"},
                                         {"created", created},
                                         {"model", model},
                                         {"choices", choices},
                                         {"usage", usage_json(pu, cu, 0, ca)}},
                                        pf_ms_total, pu, ca));
            return;
        }

        if (!stream) {
            json choices = json::array();
            long long pu = 0, cu = 0, ca = 0;
            double pf_ms_total = 0.0;
            int index = 0;
            const bool score = best_of > n;
            for (size_t pi = 0; pi < cp.tokens.size(); pi++) {
                std::vector<choice_out> outs;
                const int gen = score ? best_of : n;
                for (int j = 0; j < gen; j++) {
                    gen_params g = gp_for_choice(gp, j);
                    if (score) {
                        g.need_score = true;
                    }
                    choice_out out;
                    run_text_choice(sched, g, stops, cp.tokens[pi], false, false, false, out, tag);
                    pf_ms_total += out.prefill_ms;
                    outs.push_back(std::move(out));
                }
                if (score) {
                    std::stable_sort(outs.begin(), outs.end(),
                                     [](const choice_out & a, const choice_out & b) { return a.score > b.score; });
                    outs.resize(n);
                }
                for (int c = 0; c < n && c < (int)outs.size(); c++) {
                    choice_out & out = outs[c];
                    std::string text = (echo ? cp.texts[pi] : std::string()) + out.content;
                    text += suffix;
                    json lp = gp.logprobs ? completion_logprobs_json(out.tokens, e.tk) : json();
                    choices.push_back(
                        {{"index", index++}, {"text", text}, {"finish_reason", out.finish}, {"logprobs", lp}});
                    pu += out.prompt_tokens;
                    cu += out.n_gen;
                    ca += out.cached_tokens;
                }
            }
            set_json(res, 200,
                     with_server_timing({{"id", id},
                                         {"object", "text_completion"},
                                         {"created", created},
                                         {"model", model},
                                         {"choices", choices},
                                         {"usage", usage_json(pu, cu, 0, ca)}},
                                        pf_ms_total, pu, ca));
            return;
        }

        auto sc = std::make_shared<sse_session>();
        sc->q = std::make_shared<sse_queue>();
        sc->remaining = (int)jobs;
        sc->include_usage = include_usage;
        sc->usage_emitter = [](const sse_session & sc2) { sc2.q->push(sse_usage_frame(sc2)); };
        sc->chat = false;
        sc->id = id;
        sc->model = model;
        sc->created = created;
        int index = 0;
        for (size_t pi = 0; pi < cp.tokens.size(); pi++) {
            for (int c = 0; c < n; c++) {
                sc->ths.emplace_back([&sched, sc, index, c, prompt = cp.tokens[pi], gp, stops, echo,
                                      ptext = cp.texts[pi], suffix, tag]() {
                    stream_completion_text_choice(sc, sched, index, prompt, gp_for_choice(gp, c), stops, echo, ptext,
                                                  suffix, tag);
                });
                index++;
            }
        }
        cors_sse(res);
        serve_sse_chunked(res, sc);
    };
    srv.Post("/v1/completions", handle_completion);

    printf("server listening on %s:%d\n", cfg.host.c_str(), cfg.port);
    // State the two things an operator has to know are not on by default:
    // there is no authentication, and remote media fetches are off.
    switch (url_fetch_mode()) {
    case url_fetch_policy::disabled:
        si::logf("[http] remote media URLs are OFF (data: URLs still work);"
                        " set PF_MM_URL_FETCH=1 to allow http(s)\n");
        break;
    case url_fetch_policy::public_only:
        si::logf("[http] remote media URLs: publicly routable addresses only\n");
        break;
    case url_fetch_policy::allow_private:
        si::logf("[http] remote media URLs: PF_MM_URL_ALLOW_PRIVATE=1 -"
                        " private/loopback destinations reachable (SSRF exposure)\n");
        break;
    }
    if (cfg.host != "127.0.0.1" && cfg.host != "localhost") {
        si::logf("[http] bound to %s with NO authentication - put a reverse proxy in front\n",
                cfg.host.c_str());
    }
    fflush(stdout);
    std::signal(SIGINT, on_term_signal);
    std::signal(SIGTERM, on_term_signal);
    std::atomic<bool> listen_done{false};
    std::thread watchdog([&] {
        while (!g_term_requested.load() && !listen_done.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (g_term_requested.load()) {
            srv.stop();
        }
    });
    const bool listening = srv.listen(cfg.host.c_str(), cfg.port);
    listen_done.store(true);
    watchdog.join();
    g_term_requested.store(false);
    if (!listening) {
        si::logf("failed to listen on %s:%d\n", cfg.host.c_str(), cfg.port);
        return 1;
    }
    si::logf("[srv] shutting down, flushing prefix cache\n");
    return 0;
}

} // namespace si

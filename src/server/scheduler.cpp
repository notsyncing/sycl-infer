#include "log.h"

#include "scheduler.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <ratio>
#include <string>
#include <utility>
#include <vector>

#include "chat_util.h"
#include "kernels.h"
#include "model_profile.h"
#include "sampler.h"
#include "common/env.h"

namespace si {

static bool srv_time() {
    static const bool t = si::env::flag("PF_SRV_TIME");
    return t;
}

static double dms(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// Pure form of the PF_GREEDY_DEV_ARGMAX gate, shared with test_sampler so the
// default-on dispatch and the explicit "0" opt-out exercise the shipped logic
// rather than a copy.  `knob` is the raw env read (default 1 => on); `engine_ok`
// is engine::can_greedy_dev_argmax() and `dump_dec_logits` is set when
// PF_DUMP_DEC_LOGITS is present (which forces the host path).
bool greedy_dev_argmax_enabled(int knob, bool engine_ok, bool dump_dec_logits) {
    return knob > 0 && engine_ok && !dump_dec_logits;
}

void scheduler::start() {
    th = std::thread([this] { loop(); });
}

void scheduler::shutdown() {
    {
        std::lock_guard<std::mutex> lk(m);
        stopping = true;
    }
    cv.notify_all();
    if (th.joinable()) {
        th.join();
    }
}

int scheduler::inflight() {
    std::lock_guard<std::mutex> lk(m);
    return (int)active.size();
}

std::shared_ptr<sequence> scheduler::submit(std::vector<int> prompt, const gen_params & gp,
                                            std::vector<std::string> stops, int64_t timeout_ms, bool api_mode,
                                            std::string tag) {
    auto s = std::make_shared<sequence>();
    {
        std::lock_guard<std::mutex> lk(m);
        s->id = next_id++;
        s->prompt = std::move(prompt);
        s->gp = gp;
        s->stops = std::move(stops);
        s->tag = std::move(tag);
        s->api_mode = api_mode;
        s->collect_all = api_mode;
        s->apply_stops = !s->stops.empty();
        if (s->apply_stops) {
            s->sf.init(s->stops);
        }
        s->timeout_ms = timeout_ms;
        s->t_submit = std::chrono::steady_clock::now();
        if (timeout_ms > 0) {
            s->deadline = s->t_submit + std::chrono::milliseconds(timeout_ms);
        }
        s->prompt_tokens = (int)s->prompt.size();
        s->ss.seed(gp.seed ? gp.seed : (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count());
        waiting.push_back(s);
    }
    cv.notify_all();
    return s;
}

int scheduler::waiting_count() {
    std::lock_guard<std::mutex> lk(m);
    return (int)waiting.size();
}

std::vector<scheduler::progress_row> scheduler::progress() {
    // Bound the report: active is capped by max_slots, but the waiting queue is
    // not, and this frame travels on every control poll.  The first 64 rows
    // (running first, then queued in order) are what an operator can act on.
    constexpr size_t kMaxRows = 64;
    std::lock_guard<std::mutex> lk(m);
    const auto now = std::chrono::steady_clock::now();
    std::vector<progress_row> out;
    out.reserve(std::min(waiting.size() + active.size(), kMaxRows));
    auto add = [&](const std::shared_ptr<sequence> & s, const char * phase) {
        if (out.size() >= kMaxRows) {
            return;
        }
        progress_row p;
        p.id = s->id;
        p.tag = s->tag;
        p.slot = s->slot;
        p.prompt_tokens = (int)s->prompt.size();
        p.prefill_done = std::min(s->prompt_pos, p.prompt_tokens);
        if (std::string(phase) == "prefill") {
            // A whole-prompt forward chunks internally, so prompt_pos stays at
            // the chunk start until it returns; the engine's watch is the only
            // intra-call progress there is.
            const int watched = s->pf.done.load(std::memory_order_relaxed);
            p.prefill_done = std::max(p.prefill_done, std::min(watched, p.prompt_tokens));
        }
        p.generated = s->n_generated;
        p.cached = s->reused;
        p.phase = phase;
        p.age_ms = std::chrono::duration<double, std::milli>(now - s->t_submit).count();
        out.push_back(std::move(p));
    };
    for (const auto & s : active) {
        if (s->finished) {
            continue;
        }
        add(s, s->prompt_pos < (int)s->prompt.size() ? "prefill" : "decode");
    }
    for (const auto & s : waiting) {
        add(s, "waiting");
    }
    return out;
}

bool scheduler::quiesce(int timeout_ms) {
    std::unique_lock<std::mutex> lk(m);
    pause_depth++;
    cv.notify_all();
    auto drained = [&] { return active.empty(); };
    if (drained()) {
        return true;
    }
    if (timeout_ms <= 0) {
        pause_depth--;
        cv.notify_all();
        return false;
    }
    const bool ok = cv_idle.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                                    [&] { return active.empty() || stopping; });
    if (!ok || !active.empty()) {
        pause_depth--;
        cv.notify_all();
        return false;
    }
    return true;
}

void scheduler::unquiesce() {
    {
        std::lock_guard<std::mutex> lk(m);
        if (pause_depth > 0) {
            pause_depth--;
        }
    }
    cv.notify_all();
}

void scheduler::cancel_all() {
    std::vector<std::shared_ptr<sequence>> all;
    {
        std::lock_guard<std::mutex> lk(m);
        all.insert(all.end(), waiting.begin(), waiting.end());
        all.insert(all.end(), active.begin(), active.end());
    }
    for (auto & s : all) {
        s->cancel();
    }
    cv.notify_all();
}

bool scheduler::admit(std::shared_ptr<sequence> & s) {
    // the client disconnected before this sequence was admitted: retire it
    // instead of giving it a slot (and a prefix-cache admit) it will not use
    if (s->cancelled) {
        retire(s, "stop");
        return true;
    }
    // A direct scheduler caller may bypass HTTP validation.  Without this an
    // empty sequence is admitted but neither the prefill nor decode loop can
    // make progress, leaving its worker blocked in pop_token indefinitely.
    if (s->prompt.empty()) {
        retire(s, "stop");
        return true;
    }
    // a prompt that does not fit the configured context cannot be prefilled
    // (its block table row is only max_seq/kBlockSize entries long): retire it
    // cleanly instead of writing KV through table entries that do not exist
    if ((int)s->prompt.size() > e.max_seq) {
        retire(s, "length");
        return true;
    }
    // find a free state slot
    // max_slots bounds the engine's recurrent state, so it bounds the slots we may
    // hand out (engine_config::max_slots; kMaxB by default).
    const int n_slots = e.max_slots;
    bool used[kMaxB] = {false};
    for (auto & a : active) {
        used[a->slot] = true;
    }
    int slot = -1;
    for (int i = 0; i < n_slots; i++) {
        if (!used[i]) {
            slot = i;
            break;
        }
    }
    if (slot < 0) {
        return false;
    }
    // prefix cache: attach cached KV blocks and restore the recurrent state of
    // the matched prefix; `matched` token positions are then already done
    std::vector<int> blocks;
    const int matched = e.pc_admit(slot, s->prompt, blocks);
    if (matched <= 0) {
        e.zero_slot(slot);
    }
    s->reused = matched;
    // allocate blocks for the first prefill chunk
    const int first_end = std::min<int>(matched + kMaxT, (int)s->prompt.size());
    const int need = std::min((std::max(first_end, 1) + kBlockSize - 1) / kBlockSize, e.kv_block_limit());
    for (int i = (int)blocks.size(); i < need; i++) {
        int b = e.alloc_block();
        if (b < 0) {
            e.pc_retire(slot, blocks);
            return false;
        }
        blocks.push_back(b);
    }
    s->slot = slot;
    s->prompt_pos = matched;
    s->blocks = std::move(blocks);
    e.set_table(slot, s->blocks);
    s->admitted = true;
    return true;
}

void scheduler::retire(std::shared_ptr<sequence> & s, const char * reason) {
    s->finish_reason = reason;
    // a pending pipelined prefill chunk (device 1 not yet run) must complete
    // before its blocks are freed
    try {
        e.prefill_flush();
        e.pc_retire(s->slot, s->blocks);
    } catch (...) {
        // The sequence must still reach a terminal state: a failure to flush
        // the pipeline or release the blocks is already being reported on the
        // request, and the engine is torn down with the model.
    }
    s->blocks.clear();
    int tg_n = 0;
    double tg_el = 0.0;
    bool tg_emit = false;
    {
        std::lock_guard<std::mutex> lk(s->m);
        s->finished = true;
        s->t_done = std::chrono::steady_clock::now();
        if (si::env::i32("PF_TG_PROGRESS", 1) != 0 && s->n_generated > 0
            && s->t_first.time_since_epoch().count() != 0 && s->tg_printed != s->n_generated) {
            tg_n = s->n_generated;
            tg_el = std::chrono::duration<double>(s->t_done - s->t_first).count();
            tg_emit = true;
        }
    }
    if (tg_emit) {
        si::logf("[tg] %d tokens, %.3f s, %.1f tok/s (seq=%d)\n", tg_n, tg_el,
                tg_el > 1e-9 ? (double)tg_n / tg_el : 0.0, s->id);
    }
    s->cv.notify_all();
}

static bool dbg() {
    static bool d = si::env::flag("SCHED_DEBUG");
    return d;
}

// Sample one token from `logits`, advance the sequence's state, and hand the
// caller the UTF-8 piece (empty for EOS, or while a token's bytes are still
// incomplete).  Shared by the two places a token is produced - the first one out
// of the head prefill, and each row of a decode batch - which previously carried
// two copies of the same sequence, including the two easy-to-diverge details:
// the control token is never streamed, and want_logprobs decides whether the
// piece is sent even when the UTF-8 buffer has nothing yet.
//
// `done` and `eos` are separate on purpose: `eos` says the sampled token was a
// control token, `done` says the sequence must now be retired.  Collapsing them
// is wrong, because the decode path's reason string tests `&& !eos` - a run that
// ends by reaching max_tokens must report "length", and reusing `done` for `eos`
// turns that into "stop".
struct sample_outcome {
    bool eos = false;  // the sampled token was EOS/EOT (never streamed)
    bool done = false; // eos, stop string, or max_tokens reached
    bool stop_hit = false;
};

static sample_outcome sample_and_emit(engine & e, std::shared_ptr<sequence> & s, utf8_stream_buffer & ub,
                                       const float * logits, int n_vocab, const int * dev_tok = nullptr) {
    const bool want_lp = s->gp.wants_logprobs();
    sample_logprobs lp;
    // A non-null `dev_tok` is an accepted device argmax from a
    // gen_params::device_argmax_ok() request.  Keep the sampler as the single
    // source of the contract: if anything in the request still needs the row,
    // ignore the device token and take the ordinary host path.
    const bool use_dev = dev_tok != nullptr && !want_lp && !s->gp.guided;
    const int tok = use_dev ? *dev_tok
                            : sample_token(logits, n_vocab, s->gp, s->recent, s->ss, want_lp ? &lp : nullptr);
    if (dbg()) {
        si::logf("[sched]   sampled seq=%d tok=%d\n", s->id, tok);
    }
    s->recent.push_back(tok);
    s->n_generated++;
    if (s->t_first.time_since_epoch().count() == 0) {
        s->t_first = std::chrono::steady_clock::now();
    }
    if (si::env::i32("PF_TG_PROGRESS", 1) != 0) {
        const int step = std::max(1, si::env::i32("PF_TG_PROGRESS_TOKENS", 32));
        if (s->n_generated > 0 && (s->n_generated % step) == 0 && s->tg_printed != s->n_generated) {
            const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - s->t_first).count();
            si::logf("[tg] %d tokens, %.3f s, %.1f tok/s (seq=%d)\n", s->n_generated, el,
                    el > 1e-9 ? (double)s->n_generated / el : 0.0, s->id);
            s->tg_printed = s->n_generated;
        }
    }
    // don't stream the EOS token itself: it is a control token, not content
    const bool eos = !s->gp.ignore_eos && (tok == e.tk.eos_id || tok == e.tk.eot_id);
    std::string piece;
    if (!eos) {
        piece = ub.push(e.tk.token_piece(tok));
    }

    // Stop-string filtering.  The server filters after out_q (its stop_filter
    // sees the stream); the C API asks the scheduler to do it here so a
    // collect-all request does not need a consumer to make progress.
    std::string out = piece;
    bool stop_hit = false;
    if (s->apply_stops && !eos) {
        out = s->sf.feed(piece);
        stop_hit = s->sf.stopped;
    }
    bool done = eos || s->n_generated >= s->gp.max_tokens || stop_hit;
    if (done && s->apply_stops && !stop_hit && !s->sf.stopped) {
        // End of stream: release the bytes held back for a possible stop
        // string.  They belong to the last sampled token's event.
        out += s->sf.flush();
    }

    if (s->api_mode) {
        sequence::token_out t;
        t.text = std::move(out);
        t.id = tok;
        t.logprob = want_lp ? lp.logprob : 0.f;
        if (want_lp) {
            t.top = std::move(lp.top);
        }
        if (s->collect_all) {
            std::lock_guard<std::mutex> lk(s->m);
            s->text += t.text;
            s->tokens.push_back(std::move(t));
            s->cv.notify_all();
        } else {
            s->push_token(std::move(t));
        }
    } else if (!eos) {
        // HTTP path: exactly the previous streaming rule.  With logprobs the
        // event is emitted even when the UTF-8 buffer has no new bytes yet.
        sequence::token_out t;
        t.text = std::move(out);
        t.id = tok;
        if (want_lp) {
            t.logprob = lp.logprob;
            t.top = std::move(lp.top);
            s->push_token(std::move(t));
        } else if (!t.text.empty()) {
            s->push(std::move(t.text));
        }
    }
    sample_outcome o;
    o.eos = eos;
    o.done = done;
    o.stop_hit = stop_hit;
    return o;
}

void scheduler::loop() {
    kv_scope kv_scope_(e.kv_k_, e.kv_v_);
    std::vector<int32_t> toks(kMaxB, 0), poss(kMaxB, 0), slots(kMaxB, 0);
    std::vector<float> logits(e.m.hp.n_vocab);
    std::vector<utf8_stream_buffer> ubs(kMaxB);
    // The model profile decides the prefill granularity and the decode row cap
    // (qwen4exp: whole prompt, one row).  Reading it once per loop is safe: the
    // engine is constructed before the scheduler starts and never changes model.
    const model_profile & mp = *e.mp_;
    const bool whole_prompt = mp.policy.prefill == model_profile::prefill_kind::whole_prompt;
    // PF_GREEDY_DEV_ARGMAX: default on, explicit "0" is the opt-out.  Read raw
    // with 1 as the default so unset enables it; the >0 gate makes a negative
    // value, or junk (std::atoi -> 0), fall back to the host path.  The
    // per-request pure-greedy test is gen_params::device_argmax_ok(), so every
    // guided/penalised/bias/logprobs/sampled request keeps the exact host D2H
    // path regardless of this knob.
    const int greedy_dev_val = si::env::i32("PF_GREEDY_DEV_ARGMAX", 1);
    const bool greedy_dev_argmax = greedy_dev_argmax_enabled(
        greedy_dev_val, e.can_greedy_dev_argmax(), si::env::str("PF_DUMP_DEC_LOGITS") != nullptr);

    while (true) {
        {
            std::lock_guard<std::mutex> lk(m);
            if (stopping && waiting.empty() && active.empty()) {
                break;
            }
        }
        bool did_work = false;

        // ---- admit waiting sequences ----
        {
            std::lock_guard<std::mutex> lk(e.mtx);
            // The sequence mutex is RELEASED across the engine calls below (a
            // ~300 ms prefill / ~65 ms decode).  Holding it through them and
            // immediately re-locking it in this loop starves
            // scheduler::submit(): requests were only admitted once the
            // previous generation had finished, so nothing ever batched.
            // e.mtx still serialises the engine itself.
            std::unique_lock<std::mutex> lk2(m);
            while (!waiting.empty() && pause_depth == 0) {
                auto s = waiting.front();
                const auto now = std::chrono::steady_clock::now();
                if (s->timeout_ms > 0 && now >= s->deadline) {
                    s->timed_out = true;
                    retire(s, "timeout");
                    waiting.erase(waiting.begin());
                    continue;
                }
                const auto t_a0 = std::chrono::steady_clock::now();
                try {
                    if (!admit(s)) {
                        break;
                    }
                } catch (const std::exception & ex) {
                    s->error = ex.what();
                    s->failed = true;
                    retire(s, "error");
                    waiting.erase(waiting.begin());
                    continue;
                } catch (...) {
                    s->error = "engine failure while admitting the request";
                    s->failed = true;
                    retire(s, "error");
                    waiting.erase(waiting.begin());
                    continue;
                }
                if (srv_time()) {
                    s->admit_ms = dms(t_a0, std::chrono::steady_clock::now());
                }
                waiting.erase(waiting.begin());
                active.push_back(s);
            }
            // ---- one chunked prefill step (round robin) ----
            for (auto & s : active) {
                if (s->finished) {
                    continue;
                }
                // client gone: hand the slot and blocks back now rather than
                // after the rest of max_tokens (retire is the only path that
                // runs pc_retire)
                if (s->cancelled) {
                    retire(s, "stop");
                    continue;
                }
                if (s->timeout_ms > 0 && std::chrono::steady_clock::now() >= s->deadline) {
                    s->timed_out = true;
                    retire(s, "timeout");
                    continue;
                }
                if (s->prompt_pos < (int)s->prompt.size()) {
                    const int rem = (int)s->prompt.size() - s->prompt_pos;
                    // chunk-batched prefill: one forward covers the whole batch
                    // (weights read ~once instead of once per 32-token chunk);
                    // pick the largest size that fits the remaining prompt and
                    // the block pool.  The tail used to fall back to mode 1
                    // because mode-2 was only trusted for >= 2*kMaxT; now that
                    // the fused-GDN mode-2 bug is fixed any M is correct, and
                    // mode-2 handles the tail too (a mode-1 chunk costs ~0.3 ms
                    // of handoff/sync per 32 tokens, so a 41-token tail was
                    // ~0.7 s of a 553-token prefill).
                    int n = 0;
                    bool batch_pf = false;
                    if (whole_prompt) {
                        // The model's forward has no generic mode-2
                        // prefill_batch and prefill_text() chunks internally at
                        // kMaxB*kMaxT and writes the last token's logits.
                        // One scheduler chunk.
                        n = rem;
                    } else {
                        for (int cand = e.batched_prefill_fit(rem); cand >= kMaxT; cand -= kMaxT) {
                            const int need = std::min((s->prompt_pos + cand + kBlockSize - 1) / kBlockSize,
                                                      e.kv_block_limit());
                            bool ok = true;
                            while ((int)s->blocks.size() < need) {
                                int b = e.alloc_block();
                                if (b < 0) {
                                    ok = false;
                                    break;
                                }
                                s->blocks.push_back(b);
                                e.set_table(s->slot, s->blocks);
                            }
                            if (ok) {
                                n = cand;
                                batch_pf = true;
                                break;
                            }
                        }
                    }
                    if (!batch_pf) {
                        if (!whole_prompt) {
                            n = std::min<int>(kMaxT, rem);
                        }
                        // ensure blocks for this chunk (the whole prompt for a
                        // whole_prompt profile, whose prefill_text call below
                        // prefills it)
                        const int end = s->prompt_pos + n;
                        const int need = std::min((end + kBlockSize - 1) / kBlockSize, e.kv_block_limit());
                        while ((int)s->blocks.size() < need) {
                            int b = e.alloc_block();
                            if (b < 0) {
                                break;
                            }
                            s->blocks.push_back(b);
                            e.set_table(s->slot, s->blocks);
                        }
                    }
                    // the pool (or another sequence) may have starved this chunk:
                    // prefill must not write through unallocated block-table slots
                    const int covered = s->prompt_pos + n;
                    if ((int)s->blocks.size() * kBlockSize < covered) {
                        retire(s, "length");
                        break;
                    }
                    // only the final prompt chunk needs the LM head
                    const bool last_chunk = (s->prompt_pos + n >= (int)s->prompt.size());
                    static const bool tdbg = srv_time();
                    const auto t_pf0 = std::chrono::steady_clock::now();
                    if (tdbg && s->n_chunks == 0) {
                        s->wait_ms = dms(s->t_submit, t_pf0);
                    }
                    lk2.unlock();
                    s->pf.cancel = &s->cancelled;
                    try {
                        if (whole_prompt) {
                            e.prefill_text(s->prompt, s->slot, n, s->prompt_pos, &s->pf);
                        } else if (batch_pf) {
                            e.prefill_batch(s->prompt, s->prompt_pos, n, s->slot, s->prompt_pos);
                        } else {
                            e.prefill_chunk(s->prompt, s->prompt_pos, n, s->slot, last_chunk);
                        }
                    } catch (const std::exception & ex) {
                        s->error = ex.what();
                        s->failed = true;
                        lk2.lock();
                        retire(s, "error");
                        break;
                    } catch (...) {
                        s->error = "engine failure during prefill";
                        s->failed = true;
                        lk2.lock();
                        retire(s, "error");
                        break;
                    }
                    lk2.lock();
                    if (s->cancelled.load(std::memory_order_relaxed)) {
                        retire(s, "stop");
                        break;
                    }
                    const auto t_pf1 = std::chrono::steady_clock::now();
                    s->pf_ms += dms(t_pf0, t_pf1);
                    if (tdbg) {
                        // Per-chunk prefill time: a single long prompt then yields
                        // the marginal prefill throughput at every depth (the
                        // chunk at pos P is pp<n>@P).  Host-only diagnostic.
                        si::logf("[srv] chunk pos=%d n=%d ms=%.2f\n", s->prompt_pos, n,
                                dms(t_pf0, t_pf1));
                    }
                    s->n_chunks++;
                    if (dbg()) {
                        si::logf("[sched] prefill seq=%d slot=%d chunk pos=%d n=%d (prompt %zu)\n", s->id,
                                s->slot, s->prompt_pos, n, s->prompt.size());
                    }
                    s->prompt_pos += n;
                    // prefix cache: turn the blocks just prefilled into cache
                    // nodes (and capture a state checkpoint on block boundaries)
                    e.pc_commit(s->slot, s->prompt, s->blocks, s->prompt_pos);
                    did_work = true;
                    // if this completes the prompt, fetch the first token's logits
                    if (s->prompt_pos >= (int)s->prompt.size()) {
                        // the prefill graph produced logits into d_logits row 0;
                        // the pipelined multi-device prefill still owes the last
                        // chunk's device-1 phase (and the head)
                        const auto t_fl0 = std::chrono::steady_clock::now();
                        int dev_tok = -1;
                        try {
                            e.prefill_flush();
                            if (greedy_dev_argmax && s->gp.device_argmax_ok()) {
                                dev_tok = e.fetch_greedy_argmax(0);
                            }
                            if (dev_tok < 0) {
                                e.fetch_logits(0, logits.data());
                            }
                            s->recent = s->prompt;
                        } catch (const std::exception & ex) {
                            s->error = ex.what();
                            s->failed = true;
                            retire(s, "error");
                            break;
                        } catch (...) {
                            s->error = "engine failure while reading the prefill head";
                            s->failed = true;
                            retire(s, "error");
                            break;
                        }
                        const auto t_sm0 = std::chrono::steady_clock::now();
                        if (tdbg) {
                            const auto t_now = std::chrono::steady_clock::now();
                            auto ms = [](auto a, auto b) {
                                return std::chrono::duration<double, std::milli>(b - a).count();
                            };
                            // `prefill` is the last chunk's forward; `prefill_total`
                            // sums all chunk forwards (the first token cannot be
                            // sampled before every prompt token has been prefilled)
                            si::logf(
                                    "[srv] prefill=%.1f fetch=%.2f sample=%.2f to_first_tok=%.1f ms "
                                    "(wait=%.2f admit=%.2f prefill_total=%.1f chunks=%d reused=%d total=%.1f)\n",
                                    ms(t_pf0, t_pf1), ms(t_fl0, t_sm0), ms(t_sm0, t_now), ms(t_pf0, t_now), s->wait_ms,
                                    s->admit_ms, s->pf_ms, s->n_chunks, s->reused, ms(s->t_submit, t_now));
                        }
                        // NB: this path's reason string differs from the decode one
                        // below on purpose (no `&& !eos`), as it did before both used
                        // their own copy of the rule.
                        sample_outcome o;
                        try {
                            o = sample_and_emit(e, s, ubs[0], logits.data(), e.m.hp.n_vocab,
                                                dev_tok >= 0 ? &dev_tok : nullptr);
                        } catch (const std::exception & ex) {
                            s->error = ex.what();
                            s->failed = true;
                            retire(s, "error");
                            break;
                        } catch (...) {
                            s->error = "engine failure while sampling";
                            s->failed = true;
                            retire(s, "error");
                            break;
                        }
                        if (o.done) {
                            retire(s, o.stop_hit ? "stop"
                                                 : (s->n_generated >= s->gp.max_tokens && !o.eos ? "length" : "stop"));
                        }
                    }
                    break; // one prefill chunk per iteration
                }
            }
        }

        // ---- batched decode ----
        {
            std::lock_guard<std::mutex> lk(e.mtx);
            std::unique_lock<std::mutex> lk2(m);
            int nb = 0;
            std::vector<std::shared_ptr<sequence>> batch;
            // PF_SCHED_MAX_DECODE overrides the cap for tests and A/B runs.
            // The profile's policy.max_decode_rows supplies the default (0 =
            // the engine ceiling, kMaxB).  qwen4exp's multi-row direct forward
            // uses nat_gemm for M>1 dense weights and the device PLE projections:
            // on 2x A770 (PC on, f16 KV, 35B full-resident bank) N=8 aggregate
            // tg is ~145 tok/s against ~58 serialized, N=4 ~89 vs ~58, while two
            // rows measured 35.8 ms/step against 34.6 ms for two one-row graph
            // steps.  policy.min_decode_batch=3 therefore keeps 1-2 ready rows on
            // the recorded one-row graph and batches three or more.
            static const int dbg_cap = si::env::i32("PF_SCHED_MAX_DECODE", 0);
            int row_cap = mp.policy.max_decode_rows > 0 ? mp.policy.max_decode_rows : kMaxB;
            if (decode_row_cap > 0) {
                row_cap = std::min(row_cap, decode_row_cap);
            }
            int dec_cap = dbg_cap > 0 ? dbg_cap : row_cap;
            const int min_batch = mp.policy.min_decode_batch > 1 ? mp.policy.min_decode_batch : 1;
            if (min_batch > 1) {
                int ready = 0;
                for (auto & s : active) {
                    if (s->finished || s->cancelled) {
                        continue;
                    }
                    if (s->out_queue_full() || s->prompt_pos < (int)s->prompt.size() || s->recent.empty()) {
                        continue;
                    }
                    ready++;
                }
                if (ready > 0 && ready < min_batch) {
                    dec_cap = std::min(dec_cap, 1);
                }
            }
            for (auto & s : active) {
                if (s->finished) {
                    continue;
                }
                // drop it from the batch: the KV write below would otherwise
                // run for a client that is not listening
                if (s->cancelled) {
                    retire(s, "stop");
                    continue;
                }
                if (s->timeout_ms > 0 && std::chrono::steady_clock::now() >= s->deadline) {
                    s->timed_out = true;
                    retire(s, "timeout");
                    continue;
                }
                // Backpressure, not a stall: a consumer that cannot keep up
                // pauses this sequence (it keeps its slot and KV, and resumes
                // once drained) instead of growing out_q without bound or
                // blocking the loop for every other sequence.  The 2 ms wait
                // fallback below is what re-checks it; that is negligible
                // against a ~65 ms decode step.
                if (s->out_queue_full()) {
                    if (dbg()) {
                        si::logf("[sched] seq=%d paused: out_q >= %zu\n", s->id,
                                sequence::kMaxOutQueue);
                    }
                    continue;
                }
                if (s->prompt_pos < (int)s->prompt.size()) {
                    continue; // still prefilling
                }
                if (s->recent.empty()) {
                    continue;
                }
                if (nb >= dec_cap) {
                    break;
                }
                // grow the block table if needed
                const int pos = (int)s->recent.size(); // next position to write
                const int need = std::min((pos + kBlockSize - 1) / kBlockSize, e.kv_block_limit());
                while ((int)s->blocks.size() < need) {
                    int b = e.alloc_block();
                    if (b < 0) {
                        break;
                    }
                    s->blocks.push_back(b);
                    e.set_table(s->slot, s->blocks);
                }
                // the decode writes the KV of recent.back() at position pos-1;
                // it must be below max_seq and backed by an allocated block
                const int wpos = pos - 1;
                const int store_cap = (int)s->blocks.size() * kBlockSize;
                if (wpos >= e.max_seq || wpos >= store_cap) {
                    retire(s, "length");
                    continue;
                }
                toks[nb] = s->recent.back();
                poss[nb] = pos - 1;
                slots[nb] = s->slot;
                batch.push_back(s);
                nb++;
            }
            if (nb > 0) {
                lk2.unlock();
                try {
                    e.decode_batch(toks.data(), poss.data(), slots.data(), nb);
                } catch (const std::exception & ex) {
                    lk2.lock();
                    for (auto & s : batch) {
                        s->error = ex.what();
                        s->failed = true;
                        retire(s, "error");
                    }
                    active.erase(std::remove_if(active.begin(), active.end(),
                                                [](const std::shared_ptr<sequence> & s) { return s->finished.load(); }),
                                 active.end());
                    continue;
                } catch (...) {
                    lk2.lock();
                    for (auto & s : batch) {
                        s->error = "engine failure during decode";
                        s->failed = true;
                        retire(s, "error");
                    }
                    active.erase(std::remove_if(active.begin(), active.end(),
                                                [](const std::shared_ptr<sequence> & s) { return s->finished.load(); }),
                                 active.end());
                    continue;
                }
                lk2.lock();
                if (dbg()) {
                    si::logf("[sched] decode nb=%d:", nb);
                    for (int r = 0; r < nb; r++) {
                        si::logf(" seq=%d slot=%d pos=%d tok=%d", batch[r]->id, slots[r], poss[r], toks[r]);
                    }
                    si::logf("\n");
                }
                did_work = true;
                for (int r = 0; r < nb; r++) {
                    auto & s = batch[r];
                    try {
                        int dev_tok = -1;
                        if (greedy_dev_argmax && s->gp.device_argmax_ok()) {
                            dev_tok = e.fetch_greedy_argmax(r);
                        }
                        if (dev_tok < 0) {
                            e.fetch_logits(r, logits.data());
                        }
                        // the same helper the prefill's first token uses
                        const sample_outcome o = sample_and_emit(e, s, ubs[r], logits.data(), e.m.hp.n_vocab,
                                                                dev_tok >= 0 ? &dev_tok : nullptr);
                        if (o.done) {
                            retire(s, o.stop_hit ? "stop"
                                                 : (s->n_generated >= s->gp.max_tokens && !o.eos ? "length" : "stop"));
                        }
                    } catch (const std::exception & ex) {
                        s->error = ex.what();
                        s->failed = true;
                        retire(s, "error");
                    } catch (...) {
                        s->error = "engine failure while sampling a decode row";
                        s->failed = true;
                        retire(s, "error");
                    }
                }
            }
            // remove finished
            active.erase(std::remove_if(active.begin(), active.end(),
                                        [](const std::shared_ptr<sequence> & s) { return s->finished.load(); }),
                         active.end());
        }

        // A research quiesce waits for this: notify whenever the active set may
        // have drained (the waiter re-checks the predicate, so no lock here).
        cv_idle.notify_all();

        if (!did_work) {
            // Wake on the next submit/shutdown instead of a fixed 2 ms poll: the
            // old sleep added 0-2 ms to every first token.  The timeout is only
            // a fallback.  While a research quiesce closes admission, a queued
            // request must not spin the loop: the predicate ignores it until
            // unquiesce() notifies.
            std::unique_lock<std::mutex> lk(m);
            cv.wait_for(lk, std::chrono::milliseconds(2),
                        [&] {
                            return stopping || !active.empty() ||
                                   (pause_depth == 0 && !waiting.empty());
                        });
        }
    }
}

} // namespace si

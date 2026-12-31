#pragma once

// llama.cpp-style text-generation progress on stderr.
//
// Decode has no known final length (EOS, stop string, max_tokens or context
// limit can end it), so this prints cumulative emitted tokens, elapsed time and
// average tok/s without a total/percentage:
//
//   [tg] 64 tokens, 1.34 s, 47.8 tok/s
//
// One line per PF_TG_PROGRESS_TOKENS (default 32) emitted tokens plus a final
// summary. PF_TG_PROGRESS=0 disables it. `si::logf` is async, so reporting is
// off the hot path; the caller should construct the object after prompt
// prefill so the rate reflects decode only.

#include <algorithm>
#include <chrono>

#include "common/env.h"
#include "common/log.h"

namespace si {

class tg_progress {
public:
    explicit tg_progress(bool enabled)
        : on_(enabled && si::env::i32("PF_TG_PROGRESS", 1) != 0) {
        step_ = std::max(1, si::env::i32("PF_TG_PROGRESS_TOKENS", 32));
        next_mark_ = step_;
        if (on_) {
            t0_ = std::chrono::steady_clock::now();
        }
    }

    // `done` is cumulative emitted tokens for this generation. `final` marks
    // the end so the last summary prints even when it is not on a step mark.
    void report(int done, bool final) {
        if (!on_ || done <= 0) {
            return;
        }
        if (final ? (printed_ != done) : (done >= next_mark_)) {
            emit(done);
        }
    }

private:
    void emit(int done) {
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
        const double rate = el > 1e-9 ? (double)done / el : 0.0;
        si::logf("[tg] %d tokens, %.3f s, %.1f tok/s\n", done, el, rate);
        printed_ = done;
        next_mark_ = done + step_;
    }

    int step_ = 32;
    int next_mark_ = 32;
    int printed_ = 0;
    bool on_ = false;
    std::chrono::steady_clock::time_point t0_{};
};

} // namespace si

#pragma once

// llama.cpp-style prompt-processing progress on stderr.
//
// A long prefill (1M tokens is ~100 min on 2x A770) otherwise shows nothing
// between "prompt received" and the first token, so a hang is indistinguishable
// from a slow run.  This emits one `[prefill] <done>/<n> tokens (<pct>%)
// <rate> tok/s` line per completed chunk, throttled to ~32 evenly spaced
// checkpoints per prompt (plus the final line) so it does not flood the log.
//
// `si::logf` pushes onto the async logger queue, so a report costs a few
// nanoseconds on the forward thread and never serializes with stderr.  Prompts
// shorter than 2*kMaxT (64 tokens) and PF_PF_PROGRESS=0 emit nothing.

#include <chrono>

#include "common/log.h"

namespace si {

class prefill_progress {
public:
    prefill_progress(int n, bool enabled)
        : total_(n), on_(enabled && n >= 64), next_mark_(0), printed_(-1) {
        step_ = (n + 31) / 32;
        if (step_ < 1) {
            step_ = 1;
        }
        if (on_) {
            t0_ = std::chrono::steady_clock::now();
        }
    }

    // `done` is tokens completed in this call; `final` marks the last chunk so
    // the 100% line always prints even when the last increment is small.
    void report(int done, bool final) {
        if (!on_) {
            return;
        }
        if (done >= next_mark_ || (final && printed_ != done)) {
            emit(done);
        }
    }

private:
    void emit(int done) {
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
        const double rate = el > 1e-9 ? (double)done / el : 0.0;
        const double pct = total_ > 0 ? 100.0 * (double)done / (double)total_ : 100.0;
        si::logf("[prefill] %d/%d tokens (%.1f%%) %.1f tok/s\n", done, total_, pct, rate);
        printed_ = done;
        next_mark_ = done + step_;
    }

    int total_;
    int step_ = 1;
    int next_mark_;
    int printed_;
    bool on_;
    std::chrono::steady_clock::time_point t0_{};
};

} // namespace si

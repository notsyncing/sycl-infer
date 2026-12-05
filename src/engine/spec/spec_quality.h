// Speculative-decoding quality: the margin of the target's own logits.
//
// A speculative path must not change what the model says, but "the same token
// sequence" is the wrong criterion for a path that changes the floating-point
// summation order: the verify is a batched forward and a plain decode is a
// single-row one, so the two can differ in the last bits and a near-tie can
// legitimately flip.
//
// The margin makes the criterion measured instead of assumed.  It is the
// target's own top1 - top2 gap at the step that produced a token:
//
//   margin <  2   a near-tie.  The target was nearly indifferent between the
//                 emitted token and its runner-up, so a flip - and the branch
//                 it starts - is not a defect.  This is the threshold
//                 AGENTS.md's convention names ("top-1 minus top-2 logit below
//                 ~2 at some step ... that alone is not a regression").
//   margin >= 2   a confident step.  A flip here means the verify's state or
//                 its forward is wrong, not that the model was undecided.
//
// The margin of the *speculative* row is a conservative bound on the gap
// between the two candidates: the plain run's token cannot rank above the
// speculative row's runner-up without that row's margin being at least as
// large.  So "margin < 2" implies the two candidates are within 2 of each
// other, and "margin >= 2" implies they are not.
#ifndef SI_ENGINE_SPEC_QUALITY_H
#define SI_ENGINE_SPEC_QUALITY_H

namespace si {
namespace specq {

// The near-tie threshold: below it a flip is a coin the target was already
// flipping, above it a flip is a defect.
constexpr float kNearTieMargin = 2.0f;

// top1 - top2 of one logits row.  `argmax_out` (optional) receives the top-1
// index.  Ties go to the lowest index, the same rule the host sampler uses,
// so a tie cannot flip the emitted stream.
inline float top2_margin(const float * row, int n, int * argmax_out = nullptr) {
    if (n <= 0) {
        if (argmax_out) {
            *argmax_out = -1;
        }
        return 0.f;
    }
    int best = 0;
    float v1 = row[0];
    float v2 = -3.0e38f;
    for (int i = 1; i < n; i++) {
        const float v = row[i];
        if (v > v1) {
            v2 = v1;
            v1 = v;
            best = i;
        } else if (v > v2) {
            v2 = v;
        }
    }
    if (argmax_out) {
        *argmax_out = best;
    }
    if (v2 <= -3.0e38f) {
        return 0.f; // a one-element vocabulary has no runner-up
    }
    return v1 - v2;
}

} // namespace specq
} // namespace si

#endif // SI_ENGINE_SPEC_QUALITY_H

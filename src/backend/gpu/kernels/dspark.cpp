// DSpark drafter kernels.
//
// DSpark is the llama.cpp `dflash` variant whose readout is a Markov RNN head
// instead of the DFlash2 selector lattice (see build_dspark_inp_block /
// build_dspark_markov_head in the reference).  Everything here is pure
// elementwise/pack math that is unit-tested against a scalar reference; the two
// GEMMs the head needs (joint_proj, markov_w2) and the `markov_w1[prev]` gather
// go through the shared df_gemm / embedding path, so there is no private matmul.
#include "kernels.h"

#include <cmath>

namespace si {

using namespace sycl;

// ---------------------------------------------------------------------------
// Block input.  Row 0 is the anchor token's embedding (optionally RMSNorm-ed by
// the target's embed_norm = `tok_norm`); rows 1..M-1 are the learned mask_embd
// rows.  A DSpark block does NOT embed a mask token id (build_dspark_inp_block).
//
// The norm is per-token RMSNorm over n_embd, exactly the reference's
// build_norm(tok_embd, embed_norm, RMS_NORM) on row 0 only.
void dspark_block_input_launch(queue & q, const float * anchor_embd, const float * mask_embd, const float * tok_norm,
                               float * out, int M, int n_embd, float eps) {
    if (M <= 0 || n_embd <= 0) {
        return;
    }
    // rows 1.. are a straight copy of mask_embd[(r-1)*n_embd + i]
    if (M > 1) {
        const size_t total = (size_t)(M - 1) * n_embd;
        q.parallel_for(nd_range<1>(((total + 255) / 256) * 256, 256), [=](nd_item<1> it) {
            const size_t i = it.get_global_id(0);
            if (i < total) {
                out[(size_t)n_embd + i] = mask_embd[i];
            }
        });
    }
    // row 0: RMSNorm of the anchor embedding (a single work-group).  WG must be a
    // power of two: the reduction halves it, so a non-power-of-two width (96 for a
    // 96-wide n_embd) silently drops lanes and the rms comes out wrong.
    int WG = 32;
    while (WG < n_embd && WG < 256) {
        WG <<= 1;
    }
    q.submit([&](handler & h) {
        // local reduction scratch
        local_accessor<float, 1> red(WG, h);
        h.parallel_for(nd_range<1>(WG, WG), [=](nd_item<1> it) {
            const int lane = (int)it.get_local_id(0);
            const int gsz = (int)it.get_local_range(0);
            float ss = 0.f;
            for (int i = lane; i < n_embd; i += gsz) {
                const float v = anchor_embd[i];
                ss += v * v;
            }
            red[lane] = ss;
            it.barrier();
            for (int off = gsz / 2; off > 0; off >>= 1) {
                if (lane < off) {
                    red[lane] += red[lane + off];
                }
                it.barrier();
            }
            const float rms = std::sqrt(red[0] / (float)n_embd + eps);
            const float inv = rms > 0.f ? 1.f / rms : 0.f;
            for (int i = lane; i < n_embd; i += gsz) {
                const float w = tok_norm ? tok_norm[i] : 1.f;
                out[i] = anchor_embd[i] * inv * w;
            }
        });
    });
}

// ---------------------------------------------------------------------------
// Context mix: out[i] = sum_s ctx_mix[s] * feat[feat_row][s][i].  The exporter
// folds softmax into ctx_mix, so no softmax here.  Used for both the per-layer
// context K/V and the markov f_rnn (same math, different mix/norm weights).
void dspark_ctx_mix_launch(queue & q, const float * feat, int feat_row, int n_target, const float * ctx_mix, float * out,
                           int n_embd) {
    if (n_embd <= 0 || n_target <= 0) {
        return;
    }
    const float * base = feat + (size_t)feat_row * n_target * n_embd;
    q.parallel_for(nd_range<1>(((n_embd + 255) / 256) * 256, 256), [=](nd_item<1> it) {
        const int i = (int)it.get_global_id(0);
        if (i < n_embd) {
            float acc = 0.f;
            for (int s = 0; s < n_target; s++) {
                acc += ctx_mix[s] * base[(size_t)s * n_embd + i];
            }
            out[i] = acc;
        }
    });
}

// ---------------------------------------------------------------------------
// Pack the RNN joint input for the whole batch so one df_gemm(joint_proj) serves
// every row.  Layout per row: [state(R) | w1_prev(R) | hidden(E) | f_rnn(E)].
// `has_f_rnn` drops the last block when false (joint_proj's K is then 2R+E).
void dspark_pack_joint_launch(queue & q, const float * state, const float * w1_prev, const float * hidden,
                              const float * f_rnn, float * joint_in, int n_embd, int rank, bool has_f_rnn) {
    const int jrow = 2 * rank + n_embd + (has_f_rnn ? n_embd : 0);
    // The markov head is a chain, so the joint projection is packed one
    // position at a time; a single-row launcher keeps it simple.
    q.parallel_for(nd_range<1>(((jrow + 255) / 256) * 256, 256), [=](nd_item<1> it) {
        const int i = (int)it.get_global_id(0);
        if (i >= jrow) {
            return;
        }
        if (i < rank) {
            joint_in[i] = state[i];
        } else if (i < 2 * rank) {
            joint_in[i] = w1_prev[i - rank];
        } else if (i < 2 * rank + n_embd) {
            joint_in[i] = hidden[i - 2 * rank];
        } else {
            joint_in[i] = f_rnn[i - 2 * rank - n_embd];
        }
    });
}

// ---------------------------------------------------------------------------
// One RNN step from joint[3R]:
//   gate   = sigmoid(joint[0:R])
//   cand   = tanh(joint[R:2R])
//   state' = gate*state + (1-gate)*cand
//   markov = tanh(joint[2R:3R])
// `state` and `markov` are [n_rows][R]; state is updated in place.
void dspark_rnn_state_launch(queue & q, const float * joint, float * state, float * markov, int n_rows, int rank) {
    if (n_rows <= 0 || rank <= 0) {
        return;
    }
    const size_t total = (size_t)n_rows * rank;
    q.parallel_for(nd_range<1>(((total + 255) / 256) * 256, 256), [=](nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i >= total) {
            return;
        }
        const int r = (int)(i / (size_t)rank);
        const int k = (int)(i % (size_t)rank);
        const float * j = joint + (size_t)r * 3 * rank;
        const float gate = 1.f / (1.f + std::exp(-j[k]));
        const float cand = std::tanh(j[rank + k]);
        const float s = state[i];
        state[i] = gate * s + (1.f - gate) * cand;
        markov[i] = std::tanh(j[2 * rank + k]);
    });
}

// ---------------------------------------------------------------------------
// Bias + softcap fold of the block's logits:
//   logits[v] = base[v] + bias[v] (+ w2_bias[v])
//   logits[v] = softcap>0 ? softcap*tanh(logits[v]/softcap) : logits[v]
// softcap is applied AFTER the bias.  Optionally argmax per row for the chain.
void dspark_logit_fold_launch(queue & q, const float * base_logits, const float * bias, const float * w2_bias,
                              float * logits, int n_rows, int n_vocab, float softcap, int32_t * next_tok,
                              bool do_argmax) {
    if (n_rows <= 0 || n_vocab <= 0) {
        return;
    }
    const size_t total = (size_t)n_rows * n_vocab;
    q.parallel_for(nd_range<1>(((total + 255) / 256) * 256, 256), [=](nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i >= total) {
            return;
        }
        const int v = (int)(i % (size_t)n_vocab);
        float x = base_logits[i] + bias[i] + (w2_bias ? w2_bias[v] : 0.f);
        if (softcap > 0.f) {
            x = softcap * std::tanh(x / softcap);
        }
        logits[i] = x;
    });
    if (!do_argmax || next_tok == nullptr) {
        return;
    }
    // one work-group per row
    q.submit([&](handler & h) {
        local_accessor<float, 1> bv(256, h);
        local_accessor<int, 1> bi(256, h);
        h.parallel_for(nd_range<1>(n_rows * 256, 256), [=](nd_item<1> it) {
            const int r = (int)it.get_group(0);
            const int lane = (int)it.get_local_id(0);
            const int gsz = (int)it.get_local_range(0);
            const float * row = logits + (size_t)r * n_vocab;
            float best = -INFINITY;
            int bidx = 0;
            for (int v = lane; v < n_vocab; v += gsz) {
                if (row[v] > best) {
                    best = row[v];
                    bidx = v;
                }
            }
            // reduce (value, index): ties resolve to the lower index
            bv[lane] = best;
            bi[lane] = bidx;
            it.barrier();
            for (int off = gsz / 2; off > 0; off >>= 1) {
                if (lane < off) {
                    const float o = bv[lane + off];
                    const int oi = bi[lane + off];
                    if (o > bv[lane] || (o == bv[lane] && oi < bi[lane])) {
                        bv[lane] = o;
                        bi[lane] = oi;
                    }
                }
                it.barrier();
            }
            if (lane == 0) {
                next_tok[r] = bi[0];
            }
        });
    });
}

} // namespace si

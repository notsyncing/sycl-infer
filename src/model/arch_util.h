#pragma once
// Shared loader helpers for the per-architecture loaders.  Header-only and
// `inline`: the binding rules and error messages are identical for every
// architecture, and duplicating them per loader is how the copies drift.
#include <cstdint>
#include <stdexcept>
#include <string>

#include "gguf.h"
#include "model_types.h"

namespace si {
namespace arch {

// Ordinary tensor binding (defined in model.cpp).  A missing tensor, or a
// tensor whose type differs from `expect_type` (0xFFFFFFFF = any), is a load
// error.
wt bind_tensor(const gguf_file & f, const std::string & name, uint32_t expect_type = 0xFFFFFFFF);
// A ROW SLICE of a merged weight tensor along its output (row) dimension: rows
// [row0, row0+n_rows) of a [K][N_total] tensor, as a `wt` with N = n_rows.
// Some converters write one [a | b] tensor where the reference has two matmuls
// that read the same input (qwen4exp's attn_qkv|attn_gate, ssm_beta|ssm_alpha,
// hc_*_down|hc_*_inject).  ggml rows are contiguous, so a row slice is one
// byte range at `data + row0*row_bytes` and it would upload as an ordinary
// tensor: `weight_store::ptr` binary-searches the uploaded spans, so an
// interior pointer resolves to its own copy.  `row0` may be an interior offset.
wt bind_tensor_rows(const gguf_file & f, const std::string & name, int64_t row0, int64_t n_rows);
const float * bind_f32(const gguf_file & f, const std::string & name);
// F32/F16/BF16 weights used as plain float arrays; non-f32 sources are
// converted once into process-lifetime storage.
const float * bind_float(const gguf_file & f, const std::string & name);

// A 3-D routed-expert tensor [K][N][E].  `wt` cannot express it: its N is the
// product of dims[1:], which for an expert tensor is N*E, and the stride
// between experts (nb[2]) is not derivable from the element count once the
// blocks are packed.
inline moe_wt bind_moe(const gguf_file & f, const std::string & name) {
    const gguf_tensor_info * ti = f.find(name);
    if (!ti) {
        throw std::runtime_error("missing tensor: " + name);
    }
    if (ti->dims.size() != 3) {
        throw std::runtime_error("expected a 3-D expert tensor: " + name);
    }
    moe_wt t;
    t.data = ti->data;
    t.type = ti->type;
    t.K = (int32_t)ti->dims[0];
    t.N = (int32_t)ti->dims[1];
    t.E = (int32_t)ti->dims[2];
    // ggml stores the tensors row-contiguous (nb[0] = type size, nb[1] =
    // row_size(ne[0]), nb[2] = row_size(ne[0])*ne[1]), so the plane stride is
    // the size of one [K][N] plane.
    t.plane_bytes = ggml_row_bytes(ti->type, ti->dims[0] * ti->dims[1]);
    // NVFP4 stores the per-tensor F32 level in a companion `<name>.scale`
    // tensor ([E] or [1]).  Absent means 1.0 for every other weight type.
    std::string scale_name = name;
    const std::string suffix = ".weight";
    if (scale_name.size() >= suffix.size() &&
        scale_name.compare(scale_name.size() - suffix.size(), suffix.size(), suffix) == 0) {
        scale_name.resize(scale_name.size() - suffix.size());
    }
    scale_name += ".scale";
    if (const gguf_tensor_info * st = f.find(scale_name)) {
        if (st->type != GGML_TYPE_F32) {
            throw std::runtime_error("expert scale tensor must be F32: " + scale_name);
        }
        size_t elems = 1;
        for (uint64_t d : st->dims) {
            elems *= (size_t)d;
        }
        if (elems != (size_t)t.E && elems != 1) {
            throw std::runtime_error("expert scale tensor length does not match the expert count: " + scale_name);
        }
        t.scale = (const float *)st->data;
        t.scale_count = (int32_t)elems;
    }
    return t;
}

// A required metadata value; absent is a load error naming the exact key.
inline const gguf_kv * require_meta(const gguf_file & f, const std::string & key) {
    const gguf_kv * v = f.meta(key);
    if (!v) {
        throw std::runtime_error("missing metadata: " + key);
    }
    return v;
}

} // namespace arch
} // namespace si

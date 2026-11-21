// C ABI for the unsupervised concept discovery (research-only).  Pure host-side
// math in ffn_concepts.cpp; this file only marshals arguments and memory.
#include <sycl_infer/sycl_infer_research.h>

#include "capi_internal.h"
#include "ffn_concepts_internal.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct syi_ffn_concepts {
    si::research::FfnConcepts *impl;
};

extern "C" {

void syi_ffn_concepts_options_init(syi_ffn_concepts_options *o) {
    if (!o) {
        return;
    }
    std::memset(o, 0, sizeof(*o));
    o->struct_size = sizeof(*o);
    o->abi_version = SYI_ABI_VERSION;
    o->n_concepts = 24;
    o->layers = nullptr;
    o->n_layers = 0;
    o->seed = 1;
}

syi_status syi_ffn_concepts_create(const float *activations, size_t n_texts,
                                    size_t n_layers, size_t n_ff,
                                    const char *const *words,
                                    const char *const *labels,
                                    const syi_ffn_concepts_options *options,
                                    syi_ffn_concepts **out_concepts) {
    if (!out_concepts) {
        return si::capi::fail(SYI_INVALID_ARGUMENT, "null out_concepts");
    }
    *out_concepts = nullptr;
    if (!activations || n_texts == 0 || n_layers == 0 || n_ff == 0 || !words || !options ||
        options->struct_size < sizeof(syi_ffn_concepts_options)) {
        return si::capi::fail(SYI_INVALID_ARGUMENT, "invalid concepts_create arguments");
    }
    if (options->abi_version != 0 && options->abi_version != SYI_ABI_VERSION) {
        return si::capi::fail(SYI_UNSUPPORTED, "unsupported syi_ffn_concepts_options.abi_version");
    }

    si::research::FFNActivations a;
    a.n_texts = n_texts;
    a.n_layers = n_layers;
    a.n_ff = n_ff;
    a.data.assign(activations, activations + n_texts * n_layers * 2 * n_ff);

    std::vector<std::string> ws(n_texts);
    for (size_t i = 0; i < n_texts; ++i) {
        if (!words[i]) {
            return si::capi::fail(SYI_INVALID_ARGUMENT, "null word");
        }
        ws[i] = words[i];
    }
    std::vector<std::string> ls;
    if (labels) {
        ls.resize(n_texts);
        for (size_t i = 0; i < n_texts; ++i) {
            if (!labels[i]) {
                return si::capi::fail(SYI_INVALID_ARGUMENT, "null label");
            }
            ls[i] = labels[i];
        }
    }

    std::vector<int> layers;
    if (options->layers) {
        if (options->n_layers == 0) {
            return si::capi::fail(SYI_INVALID_ARGUMENT, "layers set but n_layers==0");
        }
        for (size_t i = 0; i < options->n_layers; ++i) {
            int l = options->layers[i];
            if (l < 0 || (size_t)l >= n_layers) {
                return si::capi::fail(SYI_INVALID_ARGUMENT, "layer index out of range");
            }
            layers.push_back(l);
        }
    } else {
        int def[] = {2, 5, 11, 19};
        for (int l : def) {
            if ((size_t)l < n_layers) {
                layers.push_back(l);
            }
        }
        if (layers.empty()) {
            for (size_t l = 0; l < n_layers; ++l) {
                layers.push_back((int)l);
            }
        }
    }

    si::research::FfnConcepts *impl = si::research::build_concepts(
        a, ws, ls, options->n_concepts, layers, options->seed);
    if (!impl) {
        return si::capi::fail(SYI_INVALID_ARGUMENT, "could not fit concepts (bad dimensions)");
    }
    syi_ffn_concepts *h = new syi_ffn_concepts();
    h->impl = impl;
    *out_concepts = h;
    return SYI_OK;
}

void syi_ffn_concepts_destroy(syi_ffn_concepts *concepts) {
    if (!concepts) {
        return;
    }
    si::research::destroy_concepts(concepts->impl);
    delete concepts;
}

syi_status syi_ffn_shared(const syi_ffn_concepts *concepts,
                           const float *activations, size_t n_texts,
                           size_t n_layers, size_t n_ff,
                            const int32_t *indices, size_t n_indices, int32_t top,
                            syi_ffn_shared_concept **out_results, size_t *out_n,
                            double *out_overlap, double *out_overlap_z,
                            double *out_shared_total) {
    if (!concepts || !concepts->impl || !out_results || !out_n) {
        return si::capi::fail(SYI_INVALID_ARGUMENT, "invalid shared arguments");
    }
    *out_results = nullptr;
    *out_n = 0;
    if (!activations || n_texts == 0 || n_layers == 0 || n_ff == 0 || !indices || n_indices < 2) {
        return si::capi::fail(SYI_INVALID_ARGUMENT, "invalid shared arguments");
    }
    if (n_layers != concepts->impl->n_layers || n_ff != concepts->impl->n_ff) {
        return si::capi::fail(SYI_INVALID_ARGUMENT, "activation geometry differs from fit");
    }

    si::research::FFNActivations a;
    a.n_texts = n_texts;
    a.n_layers = n_layers;
    a.n_ff = n_ff;
    a.data.assign(activations, activations + n_texts * n_layers * 2 * n_ff);

    std::vector<size_t> idx;
    for (size_t i = 0; i < n_indices; ++i) {
        int32_t v = indices[i];
        if (v < 0 || (size_t)v >= n_texts) {
            return si::capi::fail(SYI_INVALID_ARGUMENT, "input index out of range");
        }
        idx.push_back((size_t)v);
    }

    std::vector<si::research::SharedResult> res = si::research::shared(*concepts->impl, a, idx, top);
    if (res.empty()) {
        return si::capi::fail(SYI_INVALID_ARGUMENT, "could not compute shared concepts");
    }
    syi_ffn_shared_concept *buf = (syi_ffn_shared_concept *)std::calloc(res.size(), sizeof(*buf));
    if (!buf) {
        return si::capi::fail(SYI_INTERNAL, "out of memory");
    }
    for (size_t i = 0; i < res.size(); ++i) {
        buf[i].index = res[i].index;
        buf[i].probability = res[i].probability;
        buf[i].overlap = res[i].overlap;
        buf[i].overlap_z = res[i].overlap_z;
        buf[i].excess = res[i].excess;
        buf[i].label = concepts->impl->concept_label[res[i].index].c_str();
        buf[i].top_words = concepts->impl->concept_top_words[res[i].index].c_str();
    }
    *out_results = buf;
    *out_n = res.size();
    if (out_overlap) {
        *out_overlap = res[0].overlap;
    }
    if (out_overlap_z) {
        *out_overlap_z = res[0].overlap_z;
    }
    if (out_shared_total) {
        *out_shared_total = res[0].shared_total;
    }
    return SYI_OK;
}

syi_status syi_ffn_verify(const syi_ffn_concepts *concepts,
                           const float *activations, size_t n_texts,
                           size_t n_layers, size_t n_ff,
                           const int32_t *member_indices, const size_t *member_counts,
                           size_t n_groups,
                           const int32_t *pair_indices, size_t n_pairs,
                           double **out_scores, size_t *out_n_pairs, size_t *out_n_groups) {
    if (!concepts || !concepts->impl || !out_scores || !out_n_pairs || !out_n_groups) {
        return si::capi::fail(SYI_INVALID_ARGUMENT, "verify: null argument");
    }
    *out_scores = nullptr;
    if (!activations || n_texts == 0 || n_layers == 0 || n_ff == 0 ||
        !member_indices || !member_counts || n_groups == 0 || !pair_indices || n_pairs == 0) {
        return si::capi::fail(SYI_INVALID_ARGUMENT, "verify: invalid arguments");
    }
    if (n_layers != concepts->impl->n_layers || n_ff != concepts->impl->n_ff) {
        return si::capi::fail(SYI_INVALID_ARGUMENT, "verify: geometry differs from fit");
    }
    si::research::FFNActivations a;
    a.n_texts = n_texts;
    a.n_layers = n_layers;
    a.n_ff = n_ff;
    a.data.assign(activations, activations + n_texts * n_layers * 2 * n_ff);

    size_t off = 0;
    std::vector<std::vector<size_t> > groups(n_groups);
    for (size_t g = 0; g < n_groups; ++g) {
        size_t cnt = member_counts[g];
        if (cnt == 0) {
            return si::capi::fail(SYI_INVALID_ARGUMENT, "verify: empty member group");
        }
        for (size_t k = 0; k < cnt; ++k) {
            int32_t v = member_indices[off++];
            if (v < 0 || (size_t)v >= n_texts) {
                return si::capi::fail(SYI_INVALID_ARGUMENT, "verify: member index out of range");
            }
            groups[g].push_back((size_t)v);
        }
    }
    std::vector<std::pair<size_t, size_t> > pairs(n_pairs);
    for (size_t p = 0; p < n_pairs; ++p) {
        int32_t i = pair_indices[2 * p], j = pair_indices[2 * p + 1];
        if (i < 0 || j < 0 || (size_t)i >= n_texts || (size_t)j >= n_texts) {
            return si::capi::fail(SYI_INVALID_ARGUMENT, "verify: pair index out of range");
        }
        pairs[p] = {(size_t)i, (size_t)j};
    }
    std::vector<double> scores;
    if (si::research::verify_members(a, concepts->impl->layers, groups, pairs, scores) != 0) {
        return si::capi::fail(SYI_INVALID_ARGUMENT, "verify: computation failed");
    }
    double *buf = (double *)std::malloc(scores.size() * sizeof(double));
    if (!buf) {
        return si::capi::fail(SYI_INTERNAL, "verify: out of memory");
    }
    std::memcpy(buf, scores.data(), scores.size() * sizeof(double));
    *out_scores = buf;
    *out_n_pairs = n_pairs;
    *out_n_groups = n_groups;
    return SYI_OK;
}

}  // extern "C"

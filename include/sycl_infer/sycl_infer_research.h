/* sycl_infer_research.h - research-only C API for sycl-infer.
 *
 * This header is deliberately kept out of sycl_infer.h: the features here are
 * interpretability/research probes, not part of the inference API.  They link
 * into the same libsycl_infer shared object (only syi_* symbols are exported)
 * but have their own include so a normal inference consumer never sees them.
 *
 * Include sycl_infer.h first (or this header includes it for you).
 */
#ifndef SYCL_INFER_RESEARCH_H
#define SYCL_INFER_RESEARCH_H

#include <sycl_infer/sycl_infer.h>

#ifdef __cplusplus
extern "C" {
#endif

/* --------------------------------------------------------------- FFN captures
 * In-process twin of PF_DUMP_FFN: read the FFN [gate|up] activations of one
 * token for one or more texts at a transformer layer (the substrate used by
 * concept-neuron / shared-activation analysis).  This only works with a
 * generative model handle (syi_model), not the BERT embedding handle.
 *
 * Each text is encoded verbatim (no chat template) and prefilled in one chunk;
 * inputs longer than the model's prefill chunk (32 tokens) are rejected.
 * `layer` is in [0, n_layer) or -1 for every layer.  `token_slot` is the
 * zero-based token index whose activation is read (-1 = the last real token).
 *
 * On success *out_data holds n_texts * n_layers * 2 * n_ff floats, row-major
 * as [text][layer][gate_half(n_ff) || up_half(n_ff)], to be released with
 * syi_free().  Not thread-safe against concurrent generation on the same
 * model handle: the caller must not submit requests during a capture.
 */
typedef struct syi_ffn_options {
    size_t struct_size;    /* = sizeof(syi_ffn_options) */
    uint32_t abi_version;  /* = SYI_ABI_VERSION */
    int32_t layer;         /* 0..n_layer-1, or -1 = all layers */
    int32_t token_slot;    /* 0..len-1, or -1 = last real token */
} syi_ffn_options;

SYI_API void syi_ffn_options_init(syi_ffn_options *options);
SYI_API syi_status syi_model_capture_ffn(syi_model *model, const syi_ffn_options *options,
                                          const char *const *texts, size_t n_texts,
                                          float **out_data, size_t *out_n_texts,
                                          size_t *out_n_layers, size_t *out_n_ff);

/* Read the (dequantized) token-embedding / unembedding row for each input's
 * first token.  For a tied LM head this is also the output projection; the
 * leading singular vectors of a vocabulary's embedding matrix are reported in
 * the literature to separate broad taxonomic branches (hypernyms).  Output is
 * [n_texts][n_embd] floats, released with syi_free().  Research probe only. */
SYI_API syi_status syi_model_embedding(syi_model *model, const char *const *texts, size_t n_texts,
                                        float **out_data, size_t *out_n_texts, size_t *out_n_embd);

/* Per-token residual-stream (d_x) capture: an alternative signal source to the
 * single-token FFN activation.  Each input is encoded verbatim and prefilled in
 * one chunk; ALL inputs must have the same token count (<= prefill chunk).  The
 * result is [n_texts][n_layers][n_tokens][n_embd] floats at every layer's input,
 * released with syi_free().  This is a research probe, not thread-safe against
 * generation on the same handle. */
SYI_API syi_status syi_model_capture_hidden(syi_model *model, const char *const *texts, size_t n_texts,
                                             float **out_data, size_t *out_n_texts, size_t *out_n_layers,
                                             size_t *out_n_tokens, size_t *out_n_embd);

/* ------------------------------------------------ FFN patterns + similarity
 * Two-layer research API for the "shared activation" analysis, built entirely
 * on the activation tensor produced by syi_model_capture_ffn (no model handle
 * needed here).  Layer 1 extracts each input's top-K most-active FFN neurons
 * per layer; layer 2 turns those patterns into a [0,1] similarity matrix.
 *
 * The method (see the measurement notes under research/): per layer, each
 * neuron is z-scored across the batch of texts (zscore=1, the default), then
 * each text's top-K neuron ids are collected.  Pairwise overlap is the shared
 * fraction of those id sets; its enrichment over the chance level K/dim is
 * mapped to score = clip(1 - 1/enrichment, 0, 1), then averaged over the
 * selected layers.  Diagonal is 1.  Larger batches give a more stable z-score;
 * with a single text the raw activation values are used.
 */

/* ---- layer 1: pattern extraction ---- */
typedef struct syi_ffn_pattern_options {
    size_t struct_size;   /* = sizeof(syi_ffn_pattern_options) */
    uint32_t abi_version; /* = SYI_ABI_VERSION */
    int32_t top_k;        /* neurons per text/layer; <=0 = dim/28 (~128 for 3584) */
    int32_t half;         /* 0 = gate half (default), 1 = up half, 2 = both (dim=2*n_ff) */
    int32_t zscore;       /* 1 (default) = z-score each dim across texts; 0 = raw */
} syi_ffn_pattern_options;

typedef struct syi_ffn_pattern syi_ffn_pattern;

SYI_API void syi_ffn_pattern_options_init(syi_ffn_pattern_options *options);
/* `activations` is [n_texts][n_layers][2*n_ff] as returned by capture_ffn. */
SYI_API syi_status syi_ffn_pattern_create(const float *activations, size_t n_texts, size_t n_layers,
                                          size_t n_ff, const syi_ffn_pattern_options *options,
                                          syi_ffn_pattern **out_pattern);
SYI_API void syi_ffn_pattern_destroy(syi_ffn_pattern *pattern);
/* Export the top-neuron ids (and optionally their z values) as flat arrays
 * [n_texts][n_layers][top_k].  Either out_ids/out_z may be NULL.  Allocated
 * with syi_free(). */
SYI_API syi_status syi_ffn_pattern_top(const syi_ffn_pattern *pattern,
                                        int32_t **out_ids, float **out_z,
                                        size_t *out_n_texts, size_t *out_n_layers,
                                        size_t *out_top_k, size_t *out_dim);

/* ---- layer 2: 0-1 similarity from a pattern ---- */
typedef struct syi_ffn_similarity_options {
    size_t struct_size;   /* = sizeof(syi_ffn_similarity_options) */
    uint32_t abi_version; /* = SYI_ABI_VERSION */
    const int32_t *layers; /* layer indices to use, NULL = all; each in [0,n_layers) */
    size_t n_layers;       /* number of entries in `layers` (ignored if layers==NULL) */
    double chance_baseline;/* <=0 = theoretical K/dim (default) */
} syi_ffn_similarity_options;

SYI_API void syi_ffn_similarity_options_init(syi_ffn_similarity_options *options);
/* `out_matrix` is a newly allocated n_texts*n_texts double array (row-major),
 * release with syi_free(); score[i*n+j] is in [0,1]. */
SYI_API syi_status syi_ffn_similarity(const syi_ffn_pattern *pattern,
                                       const syi_ffn_similarity_options *options,
                                       double **out_matrix, size_t *out_n);

/* ------------------------------------------- unsupervised concept discovery
 * Pure host-side math over activation tensors (no model handle): learns a
 * concept x neuron dictionary from a diverse background vocabulary with sparse
 * NMF, then reports which concepts a set of inputs share and with what
 * probability.  No concept labels are required; optional labels are used only
 * to auto-name concepts after the fit.  All math lives in the C++ library.
 *
 * `syi_ffn_concepts_create` fits a dictionary from `n_texts` background texts.
 * `activations` is the [text][layer][2*n_ff] tensor from capture_ffn;
 * `words` has one UTF-8 string per text; `labels` may be NULL or one string per
 * text.  `layers` selects captured layer indices (NULL = 2/5/11/19 when
 * available, else evenly spaced).  n_concepts <= 0 defaults to 24.
 */
typedef struct syi_ffn_concepts syi_ffn_concepts;

typedef struct syi_ffn_concepts_options {
    size_t struct_size;    /* = sizeof(syi_ffn_concepts_options) */
    uint32_t abi_version;  /* = SYI_ABI_VERSION */
    int32_t n_concepts;    /* <=0 = 24 */
    const int32_t *layers; /* NULL = default layer set */
    size_t n_layers;       /* entries in `layers` */
    uint32_t seed;         /* NMF RNG seed; 0 is a valid seed */
} syi_ffn_concepts_options;

SYI_API void syi_ffn_concepts_options_init(syi_ffn_concepts_options *options);
SYI_API syi_status syi_ffn_concepts_create(const float *activations, size_t n_texts,
                                            size_t n_layers, size_t n_ff,
                                            const char *const *words,
                                            const char *const *labels,
                                            const syi_ffn_concepts_options *options,
                                            syi_ffn_concepts **out_concepts);
SYI_API void syi_ffn_concepts_destroy(syi_ffn_concepts *concepts);

/* A shared concept: index into the dictionary, probability (sums to 1 over the
  * returned set), the whole-set overlap (Bhattacharyya coefficient), its
  * z-score against the background's pairwise overlaps, plus an auto-derived
  * label and comma-separated top background words (may be empty).  `excess` is
  * this concept's absolute shared mass (min input activation minus its
  * background chance, floored at zero); it is the reliable magnitude, while
  * `probability` is only meaningful when the whole-set `shared_total` is
  * clearly above zero. */
typedef struct syi_ffn_shared_concept {
    int32_t index;
    double probability;
    double overlap;
    double overlap_z;
    double excess;
    const char *label;      /* valid until concepts is destroyed */
    const char *top_words;  /* valid until concepts is destroyed */
} syi_ffn_shared_concept;

/* Report concepts shared by the inputs at `indices` (>=2).  An input's concept
 * distribution is its projection onto the fixed dictionary, normalized per
 * text.  A concept is shared only when EVERY input expresses it above its
 * background chance: score[k] = max(0, min_t p_t[k] - chance[k]).  `probability`
 * normalizes those scores over concepts; `out_shared_total` is their sum, the
 * overall shared magnitude (near zero for unrelated inputs — e.g. 剪刀/猫,
 * where a plain geometric mean would instead mislabel one input's private
 * concept as shared).  `out_overlap`/`out_overlap_z` keep the geometric-mean
 * BC and its background z-score for whole-set similarity.  `out_results` is
 * allocated with syi_free() and has `top` entries (or fewer), ordered by score. */
SYI_API syi_status syi_ffn_shared(const syi_ffn_concepts *concepts,
                                   const float *activations, size_t n_texts,
                                   size_t n_layers, size_t n_ff,
                                   const int32_t *indices, size_t n_indices, int32_t top,
                                   syi_ffn_shared_concept **out_results, size_t *out_n,
                                   double *out_overlap, double *out_overlap_z,
                                   double *out_shared_total);

/* Verify verbally-proposed candidate concepts against activation support.
 * Each candidate is defined by a group of MEMBER texts (the concept's
 * subordinates, e.g. apple/pear/banana for "fruit"); its direction is their
 * mean L2-normalized activation.  The abstract category word itself is NOT a
 * good anchor — such words cluster together and lose discriminative power.
 * For each query pair, support is the lower of the two inputs' projections onto
 * a direction, z-scored against all texts: a candidate is supported for a pair
 * when BOTH inputs express it well above the background (z > ~1).
 *
 * `member_indices` is a flat array of text indices; `member_counts[g]` gives
 * group g's length (n_groups entries).  `pair_indices` is flat [i0,j0,i1,j1,...].
 * `out_scores` receives [n_pairs][n_groups] z-scores, row-major, freed with
 * syi_free().  Uses the layers/geometry from `concepts`. */
SYI_API syi_status syi_ffn_verify(const syi_ffn_concepts *concepts,
                                   const float *activations, size_t n_texts,
                                   size_t n_layers, size_t n_ff,
                                   const int32_t *member_indices, const size_t *member_counts,
                                   size_t n_groups,
                                   const int32_t *pair_indices, size_t n_pairs,
                                   double **out_scores, size_t *out_n_pairs, size_t *out_n_groups);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* SYCL_INFER_RESEARCH_H */

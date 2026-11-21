// Internal C++ declarations for the unsupervised FFN concept discovery.
// Kept inside research/; the public surface is sycl_infer_research.h.
#ifndef RESEARCH_FFN_CONCEPTS_INTERNAL_H
#define RESEARCH_FFN_CONCEPTS_INTERNAL_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace si {
namespace research {

struct FFNActivations {
    std::vector<float> data;   // [n_texts][n_layers][2*n_ff]
    size_t n_texts, n_layers, n_ff;
};

struct FfnConcepts {
    size_t K, n_ff, n_layers, D;
    std::vector<int> layers;
    std::vector<std::string> words, labels;
    std::vector<double> H;                       // [K][D] concept signatures
    std::vector<std::vector<double> > mu, sd;    // per layer [n_ff]
    std::vector<double> background;              // [n_texts][K] normalized
    std::vector<double> chance;                  // [K] mean background activation per concept
    std::vector<std::string> concept_label;      // per concept
    std::vector<std::string> concept_top_words;  // per concept
    double bc_mean, bc_std;
};

struct SharedResult {
    int index;
    double probability, overlap, overlap_z;
    double excess;                               // min(p_i) - chance, floored at 0
    double shared_total;                         // sum of excess over all concepts
    std::string label, top_words;
};

FfnConcepts *build_concepts(const FFNActivations &a, const std::vector<std::string> &words,
                            const std::vector<std::string> &labels, int n_concepts,
                            const std::vector<int> &layers, unsigned seed);
void destroy_concepts(FfnConcepts *c);
std::vector<SharedResult> shared(const FfnConcepts &c, const FFNActivations &a,
                                 const std::vector<size_t> &indices, int top);

// Verify candidate concepts (e.g. hypernyms proposed by a model verbally)
// against activation support.  Each member group defines a concept direction as
// the mean L2-normalized FFN activation of its member texts (e.g. fruit =
// apple/pear/banana...); the hypernym word itself is NOT used, because abstract
// category words cluster together and lose discriminative power.  For each
// query pair, support = min over the two inputs of the projection onto that
// direction, z-scored against all texts' projections.  `out` is [n_pairs][n_groups].
int verify_members(const FFNActivations &a, const std::vector<int> &layers,
                   const std::vector<std::vector<size_t> > &member_groups,
                   const std::vector<std::pair<size_t, size_t> > &pairs,
                   std::vector<double> &out);

}  // namespace research
}  // namespace si

#endif

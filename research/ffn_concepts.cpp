// FFN concept discovery implementation (unsupervised, host-side).
// All research math lives here in C++; the Python module is a ctypes shim only.
// No engine/model handle is involved beyond the activation tensor produced by
// capture_ffn.
#include "ffn_concepts_internal.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <sstream>
#include <thread>

namespace si {
namespace research {

static void parallel_for(size_t n, const std::function<void(size_t)> &f) {
    unsigned nt = std::thread::hardware_concurrency();
    if (nt == 0) {
        nt = 4;
    }
    nt = std::min<unsigned>(nt, 8);
    if (n < 512) {
        nt = 1;
    }
    size_t chunk = (n + nt - 1) / nt;
    std::vector<std::thread> ts;
    for (unsigned i = 0; i < nt; ++i) {
        size_t b = i * chunk;
        size_t e = std::min(n, b + chunk);
        if (b >= e) {
            break;
        }
        ts.emplace_back([&f, b, e]() {
            for (size_t x = b; x < e; ++x) {
                f(x);
            }
        });
    }
    for (auto &t : ts) {
        t.join();
    }
}

static void prepare_features(const FFNActivations &a, const std::vector<int> &layers,
                             std::vector<std::vector<double> > &mus,
                             std::vector<std::vector<double> > &sds,
                             std::vector<double> &out, size_t &D) {
    const size_t nf = a.n_ff;
    D = layers.size() * nf;
    const size_t nt = a.n_texts;
    out.assign(nt * D, 0.0);
    mus.assign(layers.size(), std::vector<double>(nf, 0.0));
    sds.assign(layers.size(), std::vector<double>(nf, 1.0));

    std::vector<std::vector<double> > raw(layers.size(), std::vector<double>(nt * nf));
    for (size_t li = 0; li < layers.size(); ++li) {
        int il = layers[li];
        for (size_t t = 0; t < nt; ++t) {
            const float *p = a.data.data() + (t * a.n_layers + (size_t)il) * 2 * nf;
            for (size_t j = 0; j < nf; ++j) {
                raw[li][t * nf + j] = (double)p[j];
            }
        }
        for (size_t j = 0; j < nf; ++j) {
            double s = 0.0;
            for (size_t t = 0; t < nt; ++t) {
                s += raw[li][t * nf + j];
            }
            double mu = s / (double)nt;
            double q = 0.0;
            for (size_t t = 0; t < nt; ++t) {
                double d = raw[li][t * nf + j] - mu;
                q += d * d;
            }
            mus[li][j] = mu;
            sds[li][j] = std::sqrt(q / (double)nt) + 1e-6;
        }
    }
    parallel_for(nt, [&](size_t t) {
        for (size_t li = 0; li < layers.size(); ++li) {
            double *dst = out.data() + t * D + li * nf;
            const double *src = raw[li].data() + t * nf;
            for (size_t j = 0; j < nf; ++j) {
                double z = (src[j] - mus[li][j]) / sds[li][j];
                dst[j] = z > 0.0 ? z : 0.0;
            }
        }
    });
}

static std::vector<double> concat_features(const FFNActivations &a,
                                           const std::vector<int> &layers,
                                           const std::vector<std::vector<double> > &mus,
                                           const std::vector<std::vector<double> > &sds,
                                           size_t D) {
    const size_t nf = a.n_ff;
    std::vector<double> out(a.n_texts * D);
    parallel_for(a.n_texts, [&](size_t t) {
        for (size_t li = 0; li < layers.size(); ++li) {
            const float *p = a.data.data() + (t * a.n_layers + (size_t)layers[li]) * 2 * nf;
            double *dst = out.data() + t * D + li * nf;
            for (size_t j = 0; j < nf; ++j) {
                double z = ((double)p[j] - mus[li][j]) / sds[li][j];
                dst[j] = z > 0.0 ? z : 0.0;
            }
        }
    });
    return out;
}

// Multiplicative-update NMF with L1 on H.  X is [n][D] row-major, W is [n][K],
// H is [K][D].  All matrix products are hand-written and parallelised.
static void nmf_update(const std::vector<double> &X, size_t n, size_t D, size_t K,
                       std::vector<double> &W, std::vector<double> &H,
                       int iters, double l1) {
    std::vector<double> WtX(K * D, 0.0), WtW(K * K, 0.0), WtWH(K * D, 0.0);
    std::vector<double> HtH(K * K, 0.0), XHt(n * K, 0.0), WHtH(n * K, 0.0);
    for (int it = 0; it < iters; ++it) {
        parallel_for(D, [&](size_t d) {
            for (size_t k = 0; k < K; ++k) {
                double s = 0.0;
                for (size_t t = 0; t < n; ++t) {
                    s += W[t * K + k] * X[t * D + d];
                }
                WtX[k * D + d] = s;
            }
        });
        for (size_t k1 = 0; k1 < K; ++k1) {
            for (size_t k2 = 0; k2 < K; ++k2) {
                double s = 0.0;
                for (size_t t = 0; t < n; ++t) {
                    s += W[t * K + k1] * W[t * K + k2];
                }
                WtW[k1 * K + k2] = s;
            }
        }
        parallel_for(D, [&](size_t d) {
            for (size_t k = 0; k < K; ++k) {
                double s = 0.0;
                for (size_t j = 0; j < K; ++j) {
                    s += WtW[k * K + j] * H[j * D + d];
                }
                WtWH[k * D + d] = s;
            }
        });
        parallel_for(D, [&](size_t d) {
            for (size_t k = 0; k < K; ++k) {
                double num = WtX[k * D + d] - l1;
                if (num < 0.0) {
                    num = 0.0;
                }
                H[k * D + d] *= num / (WtWH[k * D + d] + 1e-9);
            }
        });
        for (size_t k1 = 0; k1 < K; ++k1) {
            for (size_t k2 = 0; k2 < K; ++k2) {
                double s = 0.0;
                for (size_t d = 0; d < D; ++d) {
                    s += H[k1 * D + d] * H[k2 * D + d];
                }
                HtH[k1 * K + k2] = s;
            }
        }
        parallel_for(n, [&](size_t t) {
            for (size_t k = 0; k < K; ++k) {
                double s = 0.0;
                for (size_t d = 0; d < D; ++d) {
                    s += X[t * D + d] * H[k * D + d];
                }
                XHt[t * K + k] = s;
            }
        });
        parallel_for(n, [&](size_t t) {
            for (size_t k = 0; k < K; ++k) {
                double s = 0.0;
                for (size_t j = 0; j < K; ++j) {
                    s += W[t * K + j] * HtH[j * K + k];
                }
                WHtH[t * K + k] = s;
            }
        });
        parallel_for(n, [&](size_t t) {
            for (size_t k = 0; k < K; ++k) {
                W[t * K + k] *= XHt[t * K + k] / (WHtH[t * K + k] + 1e-9);
            }
        });
    }
}

static std::vector<double> project_features(const std::vector<double> &X, size_t n, size_t D,
                                            const std::vector<double> &H, size_t K, int iters) {
    std::vector<double> W(n * K, 0.1);
    std::vector<double> HtH(K * K, 0.0), XHt(n * K, 0.0), WHtH(n * K, 0.0);
    for (int it = 0; it < iters; ++it) {
        for (size_t k1 = 0; k1 < K; ++k1) {
            for (size_t k2 = 0; k2 < K; ++k2) {
                double s = 0.0;
                for (size_t d = 0; d < D; ++d) {
                    s += H[k1 * D + d] * H[k2 * D + d];
                }
                HtH[k1 * K + k2] = s;
            }
        }
        parallel_for(n, [&](size_t t) {
            for (size_t k = 0; k < K; ++k) {
                double s = 0.0;
                for (size_t d = 0; d < D; ++d) {
                    s += X[t * D + d] * H[k * D + d];
                }
                XHt[t * K + k] = s;
            }
        });
        parallel_for(n, [&](size_t t) {
            for (size_t k = 0; k < K; ++k) {
                double s = 0.0;
                for (size_t j = 0; j < K; ++j) {
                    s += W[t * K + j] * HtH[j * K + k];
                }
                WHtH[t * K + k] = s;
            }
        });
        parallel_for(n, [&](size_t t) {
            for (size_t k = 0; k < K; ++k) {
                W[t * K + k] *= XHt[t * K + k] / (WHtH[t * K + k] + 1e-9);
            }
        });
    }
    return W;
}

static void normalize_rows(std::vector<double> &W, size_t n, size_t K) {
    for (size_t t = 0; t < n; ++t) {
        double s = 0.0;
        for (size_t k = 0; k < K; ++k) {
            s += W[t * K + k];
        }
        s += 1e-12;
        for (size_t k = 0; k < K; ++k) {
            W[t * K + k] /= s;
        }
    }
}

FfnConcepts *build_concepts(const FFNActivations &a, const std::vector<std::string> &words,
                            const std::vector<std::string> &labels, int n_concepts,
                            const std::vector<int> &layers, unsigned seed) {
    if (words.size() != a.n_texts || (!labels.empty() && labels.size() != a.n_texts)) {
        return nullptr;
    }
    if (n_concepts < 1 || (size_t)n_concepts > a.n_texts) {
        return nullptr;
    }
    FfnConcepts *c = new FfnConcepts();
    c->layers = layers;
    c->words = words;
    c->labels = labels;
    c->K = (size_t)n_concepts;
    c->n_ff = a.n_ff;
    c->n_layers = a.n_layers;

    std::vector<double> X;
    prepare_features(a, layers, c->mu, c->sd, X, c->D);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<double> W(a.n_texts * c->K), H(c->K * c->D);
    for (auto &v : W) {
        v = u(rng) + 0.1;
    }
    for (auto &v : H) {
        v = u(rng) + 0.1;
    }
    nmf_update(X, a.n_texts, c->D, c->K, W, H, 600, 0.03);
    c->H = H;
    normalize_rows(W, a.n_texts, c->K);
    c->background = W;
    // Per-concept background expectation.  A concept's "chance" level is the
    // mean activation across the background vocabulary: the excess of a pair's
    // shared activation over this baseline is what counts as genuine sharing,
    // rather than a private concept of one input leaking through the geometric
    // mean (see the shared() comment).
    c->chance.assign(c->K, 0.0);
    for (size_t t = 0; t < a.n_texts; ++t) {
        for (size_t k = 0; k < c->K; ++k) {
            c->chance[k] += W[t * c->K + k] / (double)a.n_texts;
        }
    }

    c->concept_label.assign(c->K, "");
    c->concept_top_words.assign(c->K, "");
    for (size_t k = 0; k < c->K; ++k) {
        std::vector<size_t> top(c->K == 0 ? 0 : 0);
        std::vector<std::pair<double, size_t> > ord;
        for (size_t t = 0; t < a.n_texts; ++t) {
            ord.push_back({W[t * c->K + k], t});
        }
        std::sort(ord.begin(), ord.end(), [](const std::pair<double, size_t> &x,
                                              const std::pair<double, size_t> &y) {
            return x.first > y.first;
        });
        size_t n = std::min<size_t>(6, ord.size());
        std::ostringstream tw;
        std::map<std::string, int> counts;
        for (size_t i = 0; i < n; ++i) {
            if (i) {
                tw << ",";
            }
            tw << words[ord[i].second];
            if (!labels.empty()) {
                counts[labels[ord[i].second]]++;
            }
        }
        c->concept_top_words[k] = tw.str();
        if (!labels.empty()) {
            int best = -1;
            std::string bestKey;
            for (const auto &kv : counts) {
                if (kv.second > best) {
                    best = kv.second;
                    bestKey = kv.first;
                }
            }
            c->concept_label[k] = bestKey;
        }
    }

    c->bc_mean = 0.0;
    c->bc_std = 1.0;
    std::vector<double> bcs;
    for (size_t i = 0; i < a.n_texts; ++i) {
        for (size_t j = i + 1; j < a.n_texts; ++j) {
            double s = 0.0;
            for (size_t k = 0; k < c->K; ++k) {
                s += std::sqrt(W[i * c->K + k] * W[j * c->K + k]);
            }
            bcs.push_back(s);
        }
    }
    if (!bcs.empty()) {
        double sum = 0.0;
        for (double v : bcs) {
            sum += v;
        }
        c->bc_mean = sum / (double)bcs.size();
        double q = 0.0;
        for (double v : bcs) {
            double d = v - c->bc_mean;
            q += d * d;
        }
        c->bc_std = std::sqrt(q / (double)bcs.size());
    }
    return c;
}

void destroy_concepts(FfnConcepts *c) {
    delete c;
}

std::vector<SharedResult> shared(const FfnConcepts &c, const FFNActivations &a,
                                 const std::vector<size_t> &indices, int top) {
    std::vector<SharedResult> out;
    if (indices.size() < 2 || top < 1) {
        return out;
    }
    for (size_t i : indices) {
        if (i >= a.n_texts) {
            return out;
        }
    }
    std::vector<double> X = concat_features(a, c.layers, c.mu, c.sd, c.D);
    std::vector<double> W = project_features(X, a.n_texts, c.D, c.H, c.K, 300);
    normalize_rows(W, a.n_texts, c.K);

    // Shared score = excess of the MINIMUM per-input activation over the
    // concept's background chance level.  A concept only counts as shared when
    // EVERY input expresses it above chance: min(p_i) handles that ("every"),
    // and subtracting chance removes the background baseline.  The geometric
    // mean is kept as `overlap` (BC) for a whole-set similarity score, but it is
    // NOT used to rank/weight concepts: for a far pair like 剪刀/猫 the geom
    // mean renormalizes a concept that only one input actually expresses into
    // a false "shared" top result (the other input's activation there ~0.01).
    std::vector<double> ex(c.K, 0.0);
    double bc = 0.0;
    for (size_t k = 0; k < c.K; ++k) {
        double mn = 1.0;
        double prod = 1.0;
        for (size_t i : indices) {
            double v = W[i * c.K + k];
            mn = std::min(mn, v);
            prod *= v + 1e-12;
        }
        ex[k] = std::max(0.0, mn - c.chance[k]);
        bc += std::pow(prod, 1.0 / (double)indices.size());
    }
    double shared_total = 0.0;
    for (double v : ex) {
        shared_total += v;
    }
    double z = (bc - c.bc_mean) / (c.bc_std + 1e-9);
    std::vector<size_t> ord(c.K);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](size_t x, size_t y) { return ex[x] > ex[y]; });
    int n = std::min<int>(top, (int)c.K);
    for (int i = 0; i < n; ++i) {
        size_t k = ord[i];
        SharedResult r;
        r.index = (int)k;
        r.excess = ex[k];
        r.probability = ex[k] / (shared_total + 1e-12);
        r.overlap = bc;
        r.overlap_z = z;
        r.shared_total = shared_total;
        r.label = c.concept_label[k];
        r.top_words = c.concept_top_words[k];
        out.push_back(r);
    }
    return out;
}

int verify_members(const FFNActivations &a, const std::vector<int> &layers,
                   const std::vector<std::vector<size_t> > &member_groups,
                   const std::vector<std::pair<size_t, size_t> > &pairs,
                   std::vector<double> &out) {
    if (member_groups.empty() || pairs.empty() || layers.empty()) {
        return -1;
    }
    // z-score + ReLU per neuron across all texts, per layer (gate half only),
    // exactly as the concept fit does; then L2-normalize each text.
    const size_t D = layers.size() * a.n_ff;
    std::vector<double> X(a.n_texts * D);
    for (size_t li = 0; li < layers.size(); ++li) {
        size_t il = (size_t)layers[li];
        if (il >= a.n_layers) {
            return -1;
        }
        for (size_t t = 0; t < a.n_texts; ++t) {
            const float *p = a.data.data() + (t * a.n_layers + il) * 2 * a.n_ff;
            for (size_t j = 0; j < a.n_ff; ++j) {
                X[t * D + li * a.n_ff + j] = (double)p[j];
            }
        }
    }
    for (size_t d = 0; d < D; ++d) {
        double s = 0.0;
        for (size_t t = 0; t < a.n_texts; ++t) {
            s += X[t * D + d];
        }
        double mu = s / (double)a.n_texts;
        double q = 0.0;
        for (size_t t = 0; t < a.n_texts; ++t) {
            double v = X[t * D + d] - mu;
            q += v * v;
        }
        double sd = std::sqrt(q / (double)a.n_texts) + 1e-6;
        for (size_t t = 0; t < a.n_texts; ++t) {
            double z = (X[t * D + d] - mu) / sd;
            X[t * D + d] = z > 0.0 ? z : 0.0;
        }
    }
    std::vector<double> norm(a.n_texts, 0.0);
    for (size_t t = 0; t < a.n_texts; ++t) {
        double s = 0.0;
        for (size_t d = 0; d < D; ++d) {
            double v = X[t * D + d];
            s += v * v;
        }
        norm[t] = std::sqrt(s) + 1e-9;
        for (size_t d = 0; d < D; ++d) {
            X[t * D + d] /= norm[t];
        }
    }
    // concept direction = mean of member texts, re-normalized
    std::vector<std::vector<double> > dir(member_groups.size(), std::vector<double>(D, 0.0));
    for (size_t g = 0; g < member_groups.size(); ++g) {
        if (member_groups[g].empty()) {
            return -1;
        }
        for (size_t m : member_groups[g]) {
            if (m >= a.n_texts) {
                return -1;
            }
            for (size_t d = 0; d < D; ++d) {
                dir[g][d] += X[m * D + d] / (double)member_groups[g].size();
            }
        }
        double s = 0.0;
        for (size_t d = 0; d < D; ++d) {
            s += dir[g][d] * dir[g][d];
        }
        double nv = std::sqrt(s) + 1e-9;
        for (size_t d = 0; d < D; ++d) {
            dir[g][d] /= nv;
        }
    }
    // per group: projection of every text, baseline mean/std
    std::vector<std::vector<double> > proj(member_groups.size(), std::vector<double>(a.n_texts));
    out.assign(pairs.size() * member_groups.size(), 0.0);
    for (size_t g = 0; g < member_groups.size(); ++g) {
        double sum = 0.0;
        for (size_t t = 0; t < a.n_texts; ++t) {
            double s = 0.0;
            for (size_t d = 0; d < D; ++d) {
                s += X[t * D + d] * dir[g][d];
            }
            proj[g][t] = s;
            sum += s;
        }
        double mean = sum / (double)a.n_texts;
        double q = 0.0;
        for (size_t t = 0; t < a.n_texts; ++t) {
            double v = proj[g][t] - mean;
            q += v * v;
        }
        double sd = std::sqrt(q / (double)a.n_texts) + 1e-9;
        for (size_t pi = 0; pi < pairs.size(); ++pi) {
            size_t i = pairs[pi].first, j = pairs[pi].second;
            if (i >= a.n_texts || j >= a.n_texts) {
                return -1;
            }
            double zi = (proj[g][i] - mean) / sd;
            double zj = (proj[g][j] - mean) / sd;
            out[pi * member_groups.size() + g] = std::min(zi, zj);
        }
    }
    return 0;
}

}  // namespace research
}  // namespace si

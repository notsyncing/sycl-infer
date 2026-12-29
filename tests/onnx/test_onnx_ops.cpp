// Per-operator ONNX executor tests: every registered operator (plus subgraph
// Loop/If) is exercised through the in-process C ABI against independently
// generated references.  The tiny models and cases.json live in
// tests/onnx/data/ops (regenerate with tests/onnx/gen_ops_fixtures.py).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "json.hpp"
#include <sycl_infer/onnx.h>

#ifndef SI_TEST_DATA_DIR
#  define SI_TEST_DATA_DIR "tests/onnx/data"
#endif

using json = nlohmann::json;

static int dtype_code(const std::string & d) {
    if (d == "f32") return 0;
    if (d == "f16") return 1;
    if (d == "i64") return 2;
    if (d == "i32") return 3;
    if (d == "i8") return 4;
    if (d == "u8") return 5;
    if (d == "bool") return 6;
    return -1;
}

static size_t wire_elem_size(int code) {
    switch (code) {
    case 0: return 4;
    case 1: return 2;
    case 2: return 8;
    case 3: return 4;
    case 4: return 1;
    case 5: return 1;
    case 6: return 1;
    default: return 0;
    }
}

struct in_holder {
    std::string name;
    int dtype = 0;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

static bool pack_input(const json & j, in_holder & out, std::string & err) {
    out.name = j.at("name").get<std::string>();
    out.dtype = dtype_code(j.at("dtype").get<std::string>());
    if (out.dtype < 0) {
        err = "unknown input dtype";
        return false;
    }
    out.shape = j.at("shape").get<std::vector<int64_t>>();
    const auto & data = j.at("data");
    const size_t es = wire_elem_size(out.dtype);
    out.bytes.assign(data.size() * es, 0);
    for (size_t i = 0; i < data.size(); ++i) {
        switch (out.dtype) {
        case 0: {
            const float v = (float)data[i].get<double>();
            std::memcpy(out.bytes.data() + i * 4, &v, 4);
        } break;
        case 2: {
            const int64_t v = data[i].get<int64_t>();
            std::memcpy(out.bytes.data() + i * 8, &v, 8);
        } break;
        case 3: {
            const int32_t v = (int32_t)data[i].get<int64_t>();
            std::memcpy(out.bytes.data() + i * 4, &v, 4);
        } break;
        case 4: {
            const int8_t v = (int8_t)data[i].get<int64_t>();
            out.bytes[i] = (uint8_t)v;
        } break;
        case 5:
            out.bytes[i] = (uint8_t)data[i].get<int64_t>();
            break;
        case 6:
            out.bytes[i] = data[i].get<int64_t>() ? 1 : 0;
            break;
        default:
            err = "unsupported input dtype";
            return false;
        }
    }
    return true;
}

struct out_holder {
    int dtype = -1;
    std::vector<int64_t> shape;
};

static bool compare_output(const json & exp, const std::vector<int64_t> & exp_shape,
                           const syi_onnx_output & got, double rtol, double atol,
                           std::string & err) {
    if (got.ndim != (int32_t)exp_shape.size()) {
        err = "rank mismatch";
        return false;
    }
    for (size_t i = 0; i < exp_shape.size(); ++i) {
        if (got.shape[i] != exp_shape[i]) {
            err = "shape mismatch";
            return false;
        }
    }
    const std::string dt = exp.at("dtype").get<std::string>();
    size_t count = 1;
    for (int64_t d : exp_shape) count *= (size_t)d;
    const size_t want_bytes = count * wire_elem_size(got.dtype);
    if (dt == "bool") {
        if (got.dtype != 0 && got.dtype != 6) {
            err = "expected bool/f32 output, got dtype " + std::to_string(got.dtype);
            return false;
        }
        // The runtime's boolean is a float 0/1, but a BOOL output can also
        // arrive as four bytes per element (MaskBox); accept either.
        if (got.nbytes != count && got.nbytes != count * 4) {
            err = "bool output nbytes mismatch";
            return false;
        }
        for (size_t i = 0; i < count; ++i) {
            bool v = false;
            if (got.nbytes == count) v = ((const uint8_t *)got.data)[i] != 0;
            else v = ((const float *)got.data)[i] != 0.0f;
            const bool want = exp.at("data")[i].get<int64_t>() != 0;
            if (v != want) {
                err = "bool mismatch at " + std::to_string(i);
                return false;
            }
        }
        return true;
    }
    const int want_code = dtype_code(dt);
    if (got.dtype != want_code) {
        err = "dtype mismatch: got " + std::to_string(got.dtype) + " want " +
              std::to_string(want_code);
        return false;
    }
    if (got.nbytes != want_bytes) {
        err = "nbytes mismatch: got " + std::to_string(got.nbytes) + " want " +
              std::to_string(want_bytes);
        return false;
    }
    for (size_t i = 0; i < count; ++i) {
        const double want = exp.at("data")[i].get<double>();
        switch (got.dtype) {
        case 0: {
            const float v = ((const float *)got.data)[i];
            if (!std::isfinite(v) || std::fabs((double)v - want) >
                                             atol + rtol * std::fabs(want)) {
                err = "float mismatch at " + std::to_string(i) + ": got " +
                      std::to_string(v) + " want " + std::to_string(want);
                return false;
            }
        } break;
        case 2: {
            const int64_t v = ((const int64_t *)got.data)[i];
            if ((double)v != want) {
                err = "i64 mismatch at " + std::to_string(i);
                return false;
            }
        } break;
        case 3: {
            const int32_t v = ((const int32_t *)got.data)[i];
            if ((double)v != want) {
                err = "i32 mismatch at " + std::to_string(i);
                return false;
            }
        } break;
        case 4: {
            const int8_t v = ((const int8_t *)got.data)[i];
            if ((double)v != want) {
                err = "i8 mismatch at " + std::to_string(i);
                return false;
            }
        } break;
        case 5: {
            const uint8_t v = ((const uint8_t *)got.data)[i];
            if ((double)v != want) {
                err = "u8 mismatch at " + std::to_string(i);
                return false;
            }
        } break;
        default:
            err = "unsupported expected dtype";
            return false;
        }
    }
    return true;
}

int main(int argc, char **argv) {
    const char *device = argc > 1 ? argv[1] : "GPU";
    const std::string manifest = std::string(SI_TEST_DATA_DIR) + "/ops/cases.json";
    std::ifstream fh(manifest);
    if (!fh) {
        std::fprintf(stderr, "cannot open %s\n", manifest.c_str());
        return 2;
    }
    json doc;
    try {
        fh >> doc;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "parse %s: %s\n", manifest.c_str(), e.what());
        return 2;
    }
    const auto & cases = doc.at("cases");
    std::set<std::string> covered;
    for (const auto & c : cases) covered.insert(c.at("op").get<std::string>());
    if (doc.contains("all_ops")) {
        std::vector<std::string> missing;
        for (const auto & o : doc.at("all_ops")) {
            const std::string name = o.get<std::string>();
            if (!covered.count(name)) missing.push_back(name);
        }
        if (!missing.empty()) {
            std::fprintf(stderr, "operators without test cases:");
            for (const auto & m : missing) std::fprintf(stderr, " %s", m.c_str());
            std::fprintf(stderr, "\n");
            return 1;
        }
    }

    size_t failed = 0;
    for (const auto & c : cases) {
        const std::string name = c.at("name").get<std::string>();
        const std::string op = c.at("op").get<std::string>();
        const std::string model_path =
                std::string(SI_TEST_DATA_DIR) + "/ops/" + c.at("model").get<std::string>();
        std::vector<in_holder> holders;
        holders.reserve(c.at("inputs").size());
        std::vector<syi_onnx_input> ins;
        bool input_ok = true;
        for (const auto & ij : c.at("inputs")) {
            holders.emplace_back();
            std::string err;
            if (!pack_input(ij, holders.back(), err)) {
                std::fprintf(stderr, "FAIL %s (%s): input: %s\n", name.c_str(), op.c_str(),
                             err.c_str());
                failed++;
                input_ok = false;
                break;
            }
        }
        if (!input_ok) continue;
        for (in_holder & h : holders) {
            syi_onnx_input in{};
            in.name = h.name.c_str();
            in.dtype = h.dtype;
            in.ndim = (int32_t)h.shape.size();
            static int64_t dummy_shape = 0;
            in.shape = h.shape.empty() ? &dummy_shape : h.shape.data();
            in.data = h.bytes.data();
            in.nbytes = h.bytes.size();
            ins.push_back(in);
        }
        syi_onnx_model *m = nullptr;
        if (syi_onnx_create(model_path.c_str(), "ops", device, nullptr, 1, &m) != 0) {
            std::fprintf(stderr, "FAIL %s (%s): create: %s\n", name.c_str(), op.c_str(),
                         syi_onnx_last_error());
            failed++;
            continue;
        }
        const auto & outs_j = c.at("outputs");
        const size_t max_out = std::max<size_t>(16, outs_j.size());
        std::vector<syi_onnx_output> outs(max_out);
        size_t got_count = 0;
        const int rc = syi_onnx_run_direct(m, ins.empty() ? nullptr : ins.data(), ins.size(),
                                           outs.data(), max_out, &got_count);
        if (rc != 0) {
            std::fprintf(stderr, "FAIL %s (%s): run: %s\n", name.c_str(), op.c_str(),
                         syi_onnx_last_error());
            syi_onnx_destroy(m);
            failed++;
            continue;
        }
        const double rtol = c.value("rtol", 1e-4);
        const double atol = c.value("atol", 1e-4);
        bool ok = true;
        std::string err;
        if (got_count != outs_j.size()) {
            ok = false;
            err = "output count got " + std::to_string(got_count) + " want " +
                  std::to_string(outs_j.size());
        }
        for (size_t oi = 0; ok && oi < outs_j.size(); ++oi) {
            const auto & exp = outs_j[oi];
            const std::string oname = exp.at("name").get<std::string>();
            const syi_onnx_output *got = nullptr;
            for (size_t i = 0; i < got_count; ++i) {
                if (oname == outs[i].name) {
                    got = &outs[i];
                    break;
                }
            }
            if (!got) {
                ok = false;
                err = "missing output " + oname;
                break;
            }
            const auto exp_shape = exp.at("shape").get<std::vector<int64_t>>();
            if (!compare_output(exp, exp_shape, *got, rtol, atol, err)) {
                ok = false;
                err = oname + ": " + err;
                break;
            }
        }
        syi_onnx_destroy(m);
        if (!ok) {
            std::fprintf(stderr, "FAIL %s (%s): %s\n", name.c_str(), op.c_str(), err.c_str());
            failed++;
        }
    }
    if (failed) {
        std::fprintf(stderr, "test_onnx_ops: %zu/%zu cases failed\n", failed, cases.size());
        return 1;
    }
    std::printf("test_onnx_ops OK: %zu cases covering %zu operators\n", cases.size(),
                covered.size());
    return 0;
}

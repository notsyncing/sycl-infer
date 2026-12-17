#include "device/h2d_probe.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <string>

namespace si::dev {

namespace {

std::string trim_line(std::string s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '\t')) {
        s.pop_back();
    }
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t')) {
        ++b;
    }
    return b ? s.substr(b) : s;
}

std::string query_pci_address(const sycl::device & dev) {
    try {
        return dev.get_info<sycl::ext::intel::info::device::pci_address>();
    } catch (...) {
        return {};
    }
}

void read_link_sysfs(const std::string & bdf, h2d_probe_result & r) {
    if (bdf.empty()) {
        return;
    }
    try {
        const std::string base = "/sys/bus/pci/devices/" + bdf;
        std::ifstream fw(base + "/current_link_width");
        if (fw) {
            int w = 0;
            if (fw >> w) {
                r.link_width = w;
            }
        }
        std::ifstream fs(base + "/current_link_speed");
        if (fs) {
            std::string s;
            std::getline(fs, s);
            r.link_speed = trim_line(s);
        }
    } catch (...) {
    }
}

} // namespace

h2d_probe_result probe_h2d(const sycl::device & dev, size_t bytes, int reps) {
    h2d_probe_result out;
    out.bytes = bytes;
    out.pci_address = query_pci_address(dev);
    if (bytes == 0 || reps < 1) {
        return out;
    }
    try {
        sycl::queue q(dev, sycl::property::queue::in_order{});
        void * h = sycl::malloc_host(bytes, q);
        void * d = sycl::malloc_device(bytes, q);
        if (!h || !d) {
            if (h) {
                sycl::free(h, q);
            }
            if (d) {
                sycl::free(d, q);
            }
            return out;
        }
        // Warm-up: maps the pages and trains the PCIe link up from its idle
        // state before any timed copy.
        q.memcpy(d, h, bytes).wait();
        double best_s = 0.0;
        for (int i = 0; i < reps; i++) {
            const auto t0 = std::chrono::steady_clock::now();
            q.memcpy(d, h, bytes).wait();
            const auto t1 = std::chrono::steady_clock::now();
            const double s = std::chrono::duration<double>(t1 - t0).count();
            if (s > 0.0 && (best_s == 0.0 || s < best_s)) {
                best_s = s;
            }
        }
        q.wait();
        // Read the link state after the copies so the sysfs diagnostic reflects
        // the trained link when the driver updates it.
        read_link_sysfs(out.pci_address, out);
        sycl::free(d, q);
        sycl::free(h, q);
        if (best_s > 0.0) {
            out.ms = best_s * 1000.0;
            out.gbps = (double)bytes / 1e9 / best_s;
        }
    } catch (...) {
        out.gbps = 0.0;
        out.ms = 0.0;
    }
    return out;
}

int link_skew_layer_split(int n_layers, int base_first, double bw0, double bw1,
                          double dense_per_layer, double slot_per_layer,
                          double mem0, double mem1) {
    if (n_layers <= 1) {
        return base_first;
    }
    int base = std::max(1, std::min(n_layers - 1, base_first));
    if (!(bw0 > 0.0) || !(bw1 > 0.0) || !(slot_per_layer > 0.0) || !(mem0 > 0.0) || !(mem1 > 0.0)) {
        return base;
    }
    const double raw_ratio = std::max(bw0, bw1) / std::min(bw0, bw1);
    if (raw_ratio < 1.05) {
        return base;
    }
    const double target = std::min(raw_ratio, kMaxSlotSkew);
    const double d = std::max(0.0, dense_per_layer);
    const bool gpu0_slower = bw0 < bw1;
    double best_err = 0.0;
    int best = base;
    bool have = false;
    for (int first = 1; first < n_layers; first++) {
        const int second = n_layers - first;
        const double r0 = (mem0 - (double)first * d) / ((double)first * slot_per_layer);
        const double r1 = (mem1 - (double)second * d) / ((double)second * slot_per_layer);
        if (!(r0 >= 1.0) || !(r1 >= 1.0)) {
            continue;
        }
        // The slower link wants more slots per layer: R0/R1 = k for gpu0 slow,
        // R1/R0 = k for gpu1 slow.
        const double got = gpu0_slower ? (r0 / r1) : (r1 / r0);
        const double err = std::fabs(std::log(got / target));
        if (!have || err < best_err - 1e-12
            || (std::fabs(err - best_err) <= 1e-12 && std::abs(first - base) < std::abs(best - base))) {
            have = true;
            best_err = err;
            best = first;
        }
    }
    return best;
}

} // namespace si::dev

#pragma once
// Startup H2D bandwidth probe and the link-aware auto layer split.
//
// The 104 GiB qwen4exp file keeps its routed experts on the host; the device
// bank is a per-expert LRU and every miss crosses PCIe.  Two cards in a box do
// not necessarily have the same H2D bandwidth: a card in a x16 slot measures
// ~9.8 GB/s pinned H2D on an A770, while one behind a x4 link measures ~5.1.
// The per-slot cost of a miss on the slow card is therefore about twice the
// fast card's, so the slow card should own fewer layers: the auto layer map
// gives it more expert slots per layer and lets the fast card take more of the
// misses.  This is an expert-slot tilt, not a whole-layer no-LRU placement
// (whole layers waste slots on cold experts; intra-layer routing is skewed).
//
// The link width is NOT a reliable input at startup: an idle Arc A770 reports
// `current_link_width=1` and `2.5 GT/s` in sysfs and only trains the link up
// under traffic.  The probe therefore measures a real pinned H2D copy after a
// warm-up copy; the device's non-standard 64-byte completion ceiling also makes
// the measured ratio (~1.9x) smaller than the raw 16/4 lane ratio (4x), and the
// allocator must use the measured ratio.
#include <cstddef>
#include <string>
#include <sycl/sycl.hpp>

namespace si::dev {

struct h2d_probe_result {
    double gbps = 0.0;        // measured pinned H2D bandwidth (GB/s); 0 = unavailable
    double ms = 0.0;          // best timed copy duration
    size_t bytes = 0;         // bytes per timed copy
    std::string pci_address;  // BDF reported by SYCL, empty if unavailable
    int link_width = 0;       // sysfs current width after the probe (diagnostic only)
    std::string link_speed;   // sysfs current speed after the probe (diagnostic only)
};

// Measure one device's pinned-host -> device copy rate with a private in-order
// queue.  A warm-up copy both allocates/maps the buffers and trains the PCIe
// link up from its idle state; the result is the best of `reps` timed copies.
// Never throws: any failure returns gbps = 0 so the caller can fall back to an
// equal split.
h2d_probe_result probe_h2d(const sycl::device & dev, size_t bytes = size_t(64) << 20, int reps = 3);

// Cap on the slower/faster expert-slot ratio.  The measured x16/x4 A770 pair is
// ~1.9x; the cap keeps a very slow link from starving its card of layers and
// also bounds the per-layer slot target when a finite bank budget is weighted.
constexpr double kMaxSlotSkew = 2.5;

// Choose the gpu.0 layer count for the auto layer map.
//   base_first: profile's recommended gpu.0 layers when bandwidths are equal.
//   bw0/bw1: measured H2D GB/s; 0 or a ratio below 1.05 returns base_first.
//   dense_per_layer + R*slot_per_layer: bytes a layer costs on a device when it
//     holds R experts (slot_per_layer is the per-expert byte cost); this prices
//     the dense/fixed part so the slot ratio is not over-skewed.
//   mem0/mem1: device global memory bytes, the per-card capacity proxy.
// Returns a value in [1, n_layers-1] such that the slower card gets fewer
// layers (higher slots per layer) with an estimated R_slow/R_fast equal to the
// measured bandwidth ratio (clamped to kMaxSlotSkew).
int link_skew_layer_split(int n_layers, int base_first, double bw0, double bw1,
                          double dense_per_layer, double slot_per_layer,
                          double mem0, double mem1);

} // namespace si::dev

// Hermetic unit tests for the qwen4exp two-stage prefill pipeline policy,
// gate matrix and chunk planning (src/engine/arch/qwen4exp/pp.h).
#include <cstdio>

#include "engine/arch/qwen4exp/pp.h"

using namespace si::q4pp;

static int g_fail = 0;
#define CHECK(cond)                                                                                                    \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                            \
            g_fail++;                                                                                                  \
        }                                                                                                              \
    } while (0)

static gate_input good_gate() {
    gate_input g;
    g.multi_dev = true;
    g.slot = 0;
    g.state_slots = 1;
    g.two_gpu = true;
    g.has_dense_store = true;
    g.all_full_bank = true;
    g.all_shared_dense = true;
    g.dense_native = true;
    g.split = 20;
    g.ple_split_ok = true;
    g.pp_chunk = 1024;
    g.R = 1024;
    g.pc_grid = 1024;
    return g;
}

static void expect_reason(policy pol, gate_input g, int n, reason want) {
    const gate_result r = evaluate(pol, g, n, 32);
    CHECK(!r.run);
    CHECK(r.why == want);
}

int main() {
    // ---- env parsing: unset/empty auto-on, explicit 0 off, nonzero force ----
    CHECK(parse_policy(nullptr) == policy::auto_on);
    CHECK(parse_policy("") == policy::auto_on);
    CHECK(parse_policy("0") == policy::off);
    CHECK(parse_policy("1") == policy::force);
    CHECK(parse_policy("2") == policy::force);
    CHECK(parse_policy("auto") == policy::auto_on);

    // ---- chunk planning matches the serial complete-row chunker ----
    {
        auto c = make_chunks(3508, 1024, 32);
        CHECK(c.size() == 4);
        CHECK(c.size() == 4 && c[0].off == 0 && c[0].len == 1024);
        CHECK(c.size() == 4 && c[1].off == 1024 && c[1].len == 1024);
        CHECK(c.size() == 4 && c[2].off == 2048 && c[2].len == 1024);
        CHECK(c.size() == 4 && c[3].off == 3072 && c[3].len == 416);
        CHECK(make_chunks(31, 1024, 32).empty());
        CHECK(make_chunks(32, 1024, 32).size() == 1);
        auto s = make_chunks(1000, 1024, 32);
        CHECK(s.size() == 1 && s[0].len == 992);
        auto c512 = make_chunks(3508, 512, 32);
        CHECK(c512.size() == 7);
        int total = 0;
        for (auto & x : c512) {
            total += x.len;
            CHECK(x.len % 32 == 0);
        }
        CHECK(total == 3488);
        CHECK(make_chunks(2048, 1024, 32).size() == 2);
    }

    // ---- contiguous two-device split ----
    {
        int ok_layers[] = {0, 0, 0, 0, 1, 1, 1};
        CHECK(split_index(ok_layers, 7) == 4);
        int bad_mid[] = {0, 1, 0, 1};
        CHECK(split_index(bad_mid, 4) == -1);
        int all0[] = {0, 0, 0};
        CHECK(split_index(all0, 3) == -1);
        int all1[] = {1, 1, 1};
        CHECK(split_index(all1, 3) == -1);
        int one[] = {0};
        CHECK(split_index(one, 1) == -1);
        CHECK(split_index(nullptr, 4) == -1);
    }

    // ---- prefix-cache grid compatibility ----
    CHECK(pc_grid_ok(false, 512, 1024, 1024));
    CHECK(pc_grid_ok(true, 1024, 1024, 1024));
    CHECK(pc_grid_ok(true, 1024, 1024, 0));
    CHECK(!pc_grid_ok(true, 512, 1024, 1024));
    CHECK(!pc_grid_ok(true, 1024, 512, 1024));

    // ---- auto-on short-prompt heuristic; force bypasses it ----
    CHECK(!auto_worth(1024, 1024, 32));
    CHECK(!auto_worth(1056, 1024, 32));
    CHECK(!auto_worth(1535, 1024, 32));
    CHECK(auto_worth(1536, 1024, 32));
    CHECK(auto_worth(3508, 1024, 32));
    {
        gate_input g = good_gate();
        expect_reason(policy::auto_on, g, 1024, reason::short_prompt);
        expect_reason(policy::auto_on, g, 1535, reason::short_prompt);
        const gate_result f = evaluate(policy::force, g, 1024, 32);
        CHECK(f.run && f.why == reason::ok);
        expect_reason(policy::off, g, 3508, reason::explicit_off);
        const gate_result a = evaluate(policy::auto_on, g, 3508, 32);
        CHECK(a.run && a.why == reason::ok);
    }

    // ---- every hard gate falls back serial, for auto and force ----
    {
        gate_input g = good_gate();
        g.multi_dev = false;
        expect_reason(policy::force, g, 3508, reason::no_pipeline);
    }
    {
        gate_input g = good_gate();
        g.cpu_mode = true;
        expect_reason(policy::force, g, 3508, reason::no_pipeline);
    }
    {
        gate_input g = good_gate();
        g.mm = true;
        expect_reason(policy::force, g, 3508, reason::multimodal);
    }
    {
        gate_input g = good_gate();
        g.slot = 1;
        expect_reason(policy::force, g, 3508, reason::slot_invalid);
        g.slot = -1;
        expect_reason(policy::force, g, 3508, reason::slot_invalid);
        g.slot = 0;
        g.state_slots = 2;
        const gate_result r = evaluate(policy::force, g, 3508, 32);
        CHECK(r.run); // multi-slot is supported; any valid slot runs
    }
    {
        gate_input g = good_gate();
        g.two_gpu = false;
        expect_reason(policy::force, g, 3508, reason::not_two_gpu);
    }
    {
        gate_input g = good_gate();
        g.mtp_active = true; // generic trunk NextN still needs serial
        expect_reason(policy::force, g, 3508, reason::mtp_active);
        g = good_gate();
        g.draft_requested = true; // DFlash still needs serial
        expect_reason(policy::force, g, 3508, reason::mtp_active);
        // Model-owned MTP is allowed to run PP for its PROMPT prefill (the
        // residual capture happens inside the pipeline); its verify is a
        // separate forward gated by verify_on.
        g = good_gate();
        g.q4_mtp_enabled = true;
        const gate_result rq = evaluate(policy::force, g, 3508, 32);
        CHECK(rq.run);
    }
    {
        gate_input g = good_gate();
        g.verify_on = true;
        expect_reason(policy::force, g, 3508, reason::verify_active);
        g = good_gate();
        g.q4_mtp_enabled = true;
        g.verify_on = true;
        expect_reason(policy::force, g, 3508, reason::verify_active);
    }
    {
        gate_input g = good_gate();
        g.scoring = true;
        expect_reason(policy::force, g, 3508, reason::scoring);
        expect_reason(policy::auto_on, g, 3508, reason::scoring);
    }
    {
        gate_input g = good_gate();
        g.has_dense_store = false;
        expect_reason(policy::force, g, 3508, reason::dense_missing);
        // Native dense stores satisfy the gate (dense_native=true).
        g = good_gate();
        g.dense_native = true;
        g.all_shared_dense = true;
        {
            const gate_result r = evaluate(policy::force, g, 3508, 32);
            CHECK(r.run);
        }
        // oneDNN-int8 fallback stores also satisfy the gate (A/B path).
        g = good_gate();
        g.dense_native = false;
        g.all_shared_dense = true;
        {
            const gate_result r = evaluate(policy::force, g, 3508, 32);
            CHECK(r.run);
        }
        // Missing shared dense store on any layer must fall back serial even
        // with native dense enabled elsewhere.
        g = good_gate();
        g.dense_native = true;
        g.all_shared_dense = false;
        expect_reason(policy::force, g, 3508, reason::shared_dense_missing);
    }
    {
        gate_input g = good_gate();
        g.host_router = true;
        expect_reason(policy::force, g, 3508, reason::host_router);
        g = good_gate();
        g.hist = true;
        expect_reason(policy::force, g, 3508, reason::hist);
        g = good_gate();
        g.ffcmp = true;
        expect_reason(policy::force, g, 3508, reason::ffcmp);
        g = good_gate();
        g.no_shgpu = true;
        expect_reason(policy::force, g, 3508, reason::no_shgpu);
        g = good_gate();
        g.pref_dev_ids = false;
        expect_reason(policy::force, g, 3508, reason::pref_dev_ids);
        g = good_gate();
        g.ablation = true;
        expect_reason(policy::force, g, 3508, reason::ablation);
    }
    {
        gate_input g = good_gate();
        g.all_full_bank = false;
        expect_reason(policy::force, g, 3508, reason::bank_incomplete);
        g = good_gate();
        g.split = -1;
        expect_reason(policy::force, g, 3508, reason::layer_split);
        g = good_gate();
        g.ple_split_ok = false;
        expect_reason(policy::force, g, 3508, reason::ple_split);
    }
    {
        gate_input g = good_gate();
        g.pc_enabled = true;
        g.pp_chunk = 512;
        expect_reason(policy::force, g, 3508, reason::pc_grid);
        g = good_gate();
        g.pc_enabled = false;
        g.pp_chunk = 512;
        const gate_result r = evaluate(policy::force, g, 3508, 32);
        CHECK(r.run); // chunk512 works without the prefix cache
    }
    {
        gate_input g = good_gate();
        expect_reason(policy::force, g, 31, reason::no_chunks);
    }
    {
        gate_input g = good_gate();
        g.pc_enabled = true;
        const gate_result r = evaluate(policy::auto_on, g, 640, 32);
        CHECK(!r.run && r.why == reason::short_prompt);
        const gate_result f = evaluate(policy::force, g, 640, 32);
        CHECK(f.run);
    }

    if (g_fail) {
        fprintf(stderr, "test_q4_pp_units: %d check(s) failed\n", g_fail);
        return 1;
    }
    printf("test_q4_pp_units: all checks OK\n");
    return 0;
}

#include "log.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <cstring>
#include <string>
#include <vector>

#include "chat.h"
#include "chat_util.h"
#include "cpu_isa.h"
#include "cpu_types.h"
#include "common/exit_codes.h"
#include "engine.h"
#include "arch/qwen4exp/mtp.h"
#include "embedding/embedding_engine.h"
#include "embedding/embedding_http.h"
#include "guided.h"
#include "image.h"
#include "model.h"
#include "multimodal.h"
#include "server.h"
#include "vision.h"
#include "common/env.h"
#include "cli/bench.h"
#include "cli/perplexity.h"
#include "json_util.h"

using namespace si;

static bool read_file(const std::string & path, std::vector<uint8_t> & out) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        return false;
    }
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n < 0) {
        fclose(f);
        return false;
    }
    out.resize((size_t)n);
    const bool ok = out.empty() || fread(out.data(), 1, out.size(), f) == out.size();
    fclose(f);
    return ok;
}

// Context length when --ctx is not given: fits the long-context benchmarks
// (16k depth + 512 prefill + 32 decode) out of the box; the KV pool commits
// memory lazily, so this costs virtual address space, not committed RAM.
static const int kDefaultCtx = 20480;
static const char * kDefaultModel = "/path/to/Qwen3.5-0.8B-Q4_K_M.gguf";

static void usage(const char * prog) {
    fprintf(stderr,
            "usage:\n"
            "  %s [--model <gguf>] [common] <command> [options]\n"
            "\n"
            "commands:\n"
            "  serve                        OpenAI-compatible HTTP server\n"
            "  gen                          generate once from --prompt\n"
            "  embed                        embed text(s) from --prompt (GGUF BERT encoder,\n"
            "                               e.g. BGE-M3; also selected automatically for serve)\n"
            "  bench                        deterministic direct-engine benchmark (pp/tg at\n"
            "                               context depths, PC cold/warm, concurrent batch)\n"
            "  perplexity                   corpus NLL/PPL/BPB scoring (aliases: ppl, score)\n"
            "\n"
            "common (all commands):\n"
            "  --model <gguf>               model path (default: %s)\n"
            "  --device cpu|gpu|auto|npu    compute backend (default auto = PF_DEVICE,\n"
            "                               else gpu); npu is for embedding models\n"
            "  --embed-max-seq N            embedding sequence length / padding (default 512)\n"
            "  --cpu-threads N              CPU backend worker threads (default: physical\n"
            "                               cores, env PF_CPU_THREADS; 0 = auto)\n"
            "  --layer-map L:dev,...        pipeline-parallel layer placement across\n"
            "                               devices, e.g. 0-11:gpu,12-23:cpu (closed\n"
            "                               ranges, must cover every layer)\n"
            "  --ctx N | full               max sequence length (default %d, env PF_CTX);\n"
            "                               `full` reads <arch>.context_length from the GGUF\n"
            "  --blocks N                   KV blocks committed at startup (default 512 or\n"
            "                               ceil(ctx/%d); grows lazily up to the cap)\n"
            "  --kv-cap-mb N                cap for the grown KV pool (default: auto from\n"
            "                               --ctx; env PF_KV_CAP_MB).  Also caps the sum of\n"
            "                               the three prefix-cache tiers, shrinking disk,\n"
            "                               then RAM, then VRAM.\n"
            "  --max-slots N                max concurrent sequences (default %d = the\n"
            "                               engine's slot ceiling; env PF_MAX_SLOTS).\n"
            "                               Sizes the *recurrent* state, which is the\n"
            "                               largest non-weight allocation on a 27B\n"
            "                               (1.125 GiB per card at 16 slots); a\n"
            "                               single-stream long-context run needs one.\n"
            "  --moe-resident N             routed experts kept on the device per\n"
            "                               layer (0 = all; env PF_MOE_RESIDENT)\n"
            "  --moe-vram-mb N              device budget for the routed expert bank\n"
            "                               (env PF_MOE_VRAM_MB).  qwen4exp: 16000 keeps\n"
            "                               a near-full bank at 1M context (22000 = full\n"
            "                               at short context); below ~10 GiB the prefill\n"
            "                               is PCIe-stream-bound.\n"
            "  --moe-ram-mb N               host-RAM tier for spilled expert blocks\n"
            "                               (env PF_MOE_RAM_MB)\n"
            "  --no-expert-link-skew        disable the startup pinned-H2D bandwidth\n"
            "                               probe and the expert-slot tilt of the\n"
            "                               auto layer map (default: enabled for a\n"
            "                               model whose routed expert bank needs it)\n"
            "  --engram-ram-mb N            qwen4exp PLE row cache in host RAM\n"
            "                               (default 4096; 0 disables)\n"
            "  --q4-tail-skip N             qwen4exp routed-expert tail-skip: drop\n"
            "                               a missed expert whose best rank over the\n"
            "                               batch is >= N (default 0 = exact; 1..9\n"
            "                               meaningful; env PF_Q4_TAIL_SKIP)\n"
            "  --yarn                       YaRN context extension, NTK-by-parts\n"
            "                               (default OFF; env PF_YARN).  It stretches\n"
            "                               the low-frequency RoPE pairs so a context\n"
            "                               longer than <arch>.context_length stays in\n"
            "                               range; the factor defaults to\n"
            "                               --ctx / <arch>.context_length.  Does NOT\n"
            "                               save memory - see the capacity table in\n"
            "                               AGENTS.md.  Zero-shot it extends the window\n"
            "                               at some cost in quality; the paper's gains\n"
            "                               come from long-context fine-tuning.\n"
            "  --yarn-factor F              extension factor (default: derive)\n"
            "  --yarn-orig-ctx N            trained context the factor is measured\n"
            "                               against (default: the GGUF's value)\n"
            "  --yarn-beta-fast F|--yarn-beta-slow S\n"
            "                               ramp cutoffs in rotations (default 32 / 1)\n"
            "  --yarn-attn-factor A         override the derived attention\n"
            "                               temperature (default 1 + 0.1*log10(f))\n"
            "  --mmproj <mmproj.gguf>       vision projector needed by --image/--video\n"
            "  --spec-type T                 speculative decoding: none | mtp | dflash2 | dspark\n"
            "                               (default none; env PF_SPEC_TYPE).  mtp runs\n"
            "                               the model's own NextN head autoregressively:\n"
            "                               qwen35 uses the trunk's nextn block on a\n"
            "                               multi-device oneDNN int8 partition; qwen4exp\n"
            "                               35B uses its bundled blk.40 + nextn head, or a\n"
            "                               sharper Q8_0 sidecar via PF_Q4_MTP_DRAFT=1\n"
            "                               PF_Q4_MTP_DRAFT_FILE=<mtp-*.gguf>.  dflash2\n"
            "                               drafts a whole block per step with a DFlash2\n"
            "                               drafter (needs --spec-draft-model).  Both are\n"
            "                               greedy-only (temperature 0 / top_k 1) and\n"
            "                               single-sequence; anything else decodes plainly.\n"
            "                               DFlash2: docs/design/14-dflash2.md.  dspark\n"
            "                               selects DeepSeek-V4.1-Flash's DSpark sidecar\n"
            "                               (auto-detected dspark*.gguf next to the trunk,\n"
            "                               or PF_DS41_DSPARK_DRAFT / --spec-draft-model).\n"
            "                               qwen4exp MTP is a short-context win (k=4 ~1.47x\n"
            "                               at 256); dense below 2048 keys, QSA above (PF_Q4_MTP_QSA=0|1).\n"
            "  --spec-draft-model <gguf>    DFlash/DFlash2/DSpark drafter GGUF\n"
            "                               (--spec-type dflash2|dspark).  It reads the\n"
            "                               target's hidden states\n"
            "                               at the layers its `dflash.target_layers` names\n"
            "                               and keeps its own K/V ring; one block forward\n"
            "                               proposes up to `dflash.block_size`-1 tokens.\n"
            "  --spec-draft-n-max N         draft tokens per cycle (default: the\n"
            "                               drafter's block_size-1, capped by it; env\n"
            "                               PF_DFLASH_NMAX / PF_MTP for the MTP path)\n"
            "  --spec-draft-device N        device partition the draft runs on (default\n"
            "                               0; env PF_MTP_DEV / PF_DFLASH_DEV).  dflash2\n"
            "                               needs device 0: it reads the target's shared\n"
            "                               LM head.\n"
            "  --mtp [N]                     alias for --spec-type mtp --spec-draft-n-max N\n"
            "                               (default N = 4, the measured optimum)\n"
            "  --mtp-device N                alias for --spec-draft-device\n"
            "  --audio-mmproj <gguf>        audio tower needed by --audio\n"
            "  --kv-type T                  KV cache storage type: i4|i8|bf16|f16|f32,\n"
            "                               or K:V to size K and V independently\n"
            "                               (e.g. i4:i8: 4-bit keys, 8-bit values)\n"
            "                               (default i8; overrides PF_KV_TYPE; all math\n"
            "                               stays fp32, i4 packs two values per byte).\n"
            "                               Unset qwen4exp auto-scales with --ctx:\n"
            "                               f16 <=64k, i8 >64k, i4 >256k (explicit wins).\n"
            "\n"
            "serve:\n"
            "  --host H                     bind address (default 127.0.0.1; pass 0.0.0.0\n"
            "                               to expose it - the API has no authentication)\n"
            "  --port N                     HTTP port (default 8080)\n"
            "  --control-port N             enable the control plane (JSON-RPC over TCP): the\n"
            "                               router's channel for the model's identity, its\n"
            "                               device memory and a graceful stop (default: off)\n"
            "  --control-host H             the control plane's bind address (default\n"
            "                               127.0.0.1)\n"
            "  --control-token T            the control plane's shared secret: the router\n"
            "                               has to present it in the handshake\n"
            "  --control-token-file P       read the secret from a file (a mounted\n"
            "                               secret) instead of the command line\n"
            "  --capi-port N                enable the C API plane (JSON-RPC over TCP): the\n"
            "                               Python binding's surface (generate/chat, tokenize,\n"
            "                               info/stats, research) on the loaded model,\n"
            "                               separate from the control plane (default: off)\n"
            "  --capi-host H                the C API plane's bind address (default\n"
            "                               127.0.0.1)\n"
            "  --capi-token T               the C API plane's shared secret\n"
            "  --capi-token-file P          read the secret from a file\n"
            "\n"
            "gen:\n"
            "  --prompt \"...\"               prompt text (chat-templated unless --raw)\n"
            "  --raw                        encode the prompt verbatim (no chat template)\n"
            "  --thinking                   chat template `enable_thinking` (default off;\n"
            "                               --enable-thinking is an accepted alias)\n"
            "  --image <file>               attach an image (repeatable; needs --mmproj)\n"
            "  --video <file>               attach a video (repeatable; needs --mmproj)\n"
            "  --audio <file>               attach audio (repeatable; needs --audio-mmproj)\n"
            "  --max-video-frames N         frames sampled from each video (default 16)\n"
            "  --max-video-side N           video frames above this side are rejected (default 768)\n"
            "  --max-tokens N               generation limit (default 256); for perplexity it\n"
            "                               truncates each document (0/unset = unlimited)\n"
            "  --temp T                     sampling temperature (default: the model profile's\n"
            "                               preset for this mode - thinking vs instruct)\n"
            "  --repeat-penalty P           repetition penalty (1.0 = off; 1.1-1.3 breaks greedy loops)\n"
            "  --repeat-last-n N            tokens the repetition penalty looks back (default 64)\n"
            "  --presence-penalty P         additive presence penalty (default: profile)\n"
            "  --frequency-penalty P        additive frequency penalty (default: profile)\n"
            "  --top-p P                    nucleus sampling (default: profile)\n"
            "  --top-k K                    top-k sampling (default: profile; 0 = no cap)\n"
            "  --min-p P                    min-p sampling (default: profile)\n"
            "  --json-schema FILE           constrain the reply to this JSON Schema\n"
            "                               (guided decoding; forces thinking off)\n"
            "  --json-object                constrain the reply to any JSON object\n"
            "\n"
            "bench:\n"
            "  --json                       machine-readable JSON on stdout (logs stay stderr)\n"
            "  --pp N[,N...]                prefill token counts (default 512)\n"
            "  --tg N[,N...]                decode steps per depth cell (default 128)\n"
            "  --depths D[,D...]            context depths for decode cells (default 512;\n"
            "                               aliases: --depth)\n"
            "  --batch N[,N...]             concurrent decode rows N (default 1; alias:\n"
            "                               --concurrency)\n"
            "  --sweep                      preset matrix: pp 512, tg 128, depths\n"
            "                               512,4096,16384,65536,131072, batch 1..32\n"
            "  --reps N / --warmup N        measured reps / uncounted warmup runs (3 / 1)\n"
            "  --prefix-cache on|off        override PC policy for the process (alias --pc)\n"
            "                               (cold and warm cells are reported separately)\n"
            "\n"
            "perplexity (aliases: ppl, score):\n"
            "  --corpus <file>              plain text (blank-line paragraphs) or .jsonl docs\n"
            "                               (text/category/id); repeatable\n"
            "  --ctx N                      engine max sequence length and window size\n"
            "  --chunk-rows N               LM-head scoring band rows, 1..64 (default 32)\n"
            "  --max-tokens N               truncate each document token list (0 = unlimited)\n"
            "  --topk N                     top-k entries stored/reported (default 20, 0..64)\n"
            "  --dump-logp <file>           JSONL per-position token id + target logprob (+top-k)\n"
            "  --dump-topk <file>           JSONL top-k/all-position dump usable as --reference\n"
            "  --reference <file>           candidate-vs-reference comparison dump\n"
            "  --protocol <name>            document (default) or llama-perplexity (alias\n"
            "                               --llama-perplexity); llama protocol is a single raw\n"
            "                               text file with llama.cpp v1/v2 chunk selection\n"
            "  --ppl-stride N               llama-perplexity v2 stride (>0 selects v2; effective\n"
            "                               eval ctx = --ctx + N/2, last N tokens scored/chunk)\n"
            "  --chunks N                   max chunks (default -1 = all)\n"
            "\n"
            "prefix cache (three LRU tiers; lookups promote, evictions demote\n"
            "VRAM -> RAM -> disk -> dropped):\n"
            "  --pc-vram-mb N               device/VRAM budget (alias --pc-mem-mb; env\n"
            "                               PF_PC_VRAM_MB); selects the checkpoint count\n"
            "  --pc-ram-mb N                host/RAM budget (default 512, env PF_PC_RAM_MB;\n"
            "                               0 disables the tier)\n"
            "  --pc-dir DIR                 enable the disk tier, records under DIR\n"
            "                               (model-specific subdir, read at startup)\n"
            "  --pc-disk-mb N               disk budget (default 1024, env PF_PC_DISK_MB;\n"
            "                               0 = unbounded)\n"
            "\n"
            "profiles and diagnostics (env only; see AGENTS.md for the full list):\n"
            "  PF_GUIDED_DEBUG=1            JSON-schema guided decoding diagnostics: the\n"
            "                               compiled EOS ids, dead ends, and per-apply\n"
            "                               time / simulated-token count\n"
            "  PF_MODEL_INFO=1              print the resolved model profile (key, policy,\n"
            "                               weight representation, capabilities, provenance)\n"
            "  PF_DEVICE_INFO=1             print the resolved device profile and provenance\n"
            "  PF_DEVICE_PROFILE=<key>      force a device profile (arc_a770, iris_xe, ...)\n"
            "  PF_MM_URL_FETCH=1            allow remote http(s) image/video/audio URLs\n"
            "                               (base64 data: URLs always work; the bind address\n"
            "                               and this switch are the security boundary)\n"
            "  PF_PREFIX_CACHE=0            disable the three-tier prefix cache\n"
            "  PF_NOGRAPH=1 PF_PROF=1       replay kernels directly with a per-stage profile\n"
            "  PF_MEM_REPORT=1              the engine's own per-device allocation accounting\n"
            "\n"
            "  -h, --help                   this message (exit 0; an unknown option exits 1)\n"
            "\n"
            "env: PF_CTX, PF_KV_CAP_MB, PF_KV_TYPE, PF_PREFIX_CACHE, PF_PC_STATES,\n"
            "  PF_DEVICE, PF_CPU_ISA, PF_CPU_THREADS, PF_DP4A, PF_DP4A_DEC,\n"
            "  PF_GEMM_DNNL, PF_W4, PF_K5, PF_CB4, PF_ATTN_XMX, PF_MTP,\n"
            "  PF_NOGRAPH, PF_PROF, PF_TIME, PF_MAX_SLOTS, PF_YARN,\n"
            "  PF_MODEL_INFO, PF_DEVICE_INFO, PF_DEVICE_PROFILE, PF_MM_URL_FETCH,\n"
            "  PF_MOE_BANK_AUTO (expert-bank governor, default on),\n"
            "  PF_MOE_BANK_RESERVE_MB (device MB to keep free, default 2048),\n"
            "  PF_MOE_DOWN_I8, PF_MOE_U4BANK, PF_MEM_REPORT,\n"
            "  PF_QSA_SEL_DEV_DEPTH, PF_QSA_TOPK_PAR,\n"
            "  PF_Q4_MTP_DRAFT / PF_Q4_MTP_DRAFT_FILE, PF_PF_PROGRESS.\n"
            "  Full list: AGENTS.md.\n",
            prog, kDefaultModel, kDefaultCtx, kBlockSize, kMaxB);
}

int main(int argc, char ** argv) {
    std::string model_path = kDefaultModel;
    std::string prompt;
    // loopback by default: the HTTP API is unauthenticated, so a routable bind
    // address hands anyone who can reach the port a free inference engine
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string control_host = "127.0.0.1"; // the control plane (router RPC)
    int control_port = 0;                     // 0 = the control plane is off
    std::string control_token;                // the control plane's shared secret
    std::string control_token_file;           // ... read from a file (a secret)
    std::string capi_host = "127.0.0.1"; // the C API plane (binding surface)
    int capi_port = 0;                  // 0 = the C API plane is off
    std::string capi_token;             // the C API plane's shared secret
    std::string capi_token_file;        // ... read from a file (a secret)
    std::string device_str = "auto"; // --device, kept as text for the NPU embedding path
    int embed_max_seq = 512;         // --embed-max-seq: fixed axis of the encoder graph
    int ctx = 0; // 0 = auto (kDefaultCtx)
    bool ctx_explicit = false;
    if (const char * e = si::env::str("PF_CTX")) {
        ctx = atoi(e);
        ctx_explicit = ctx > 0;
    }
    bool ctx_full = false;   // --ctx full: read the maximum from the GGUF
    int blocks = 0;          // KV blocks committed at startup; 0 = auto
    int kv_cap_mb = INT_MIN; // INT_MIN = auto (size the cap from --ctx)
    bool kv_type_explicit = false; // --kv-type overrides the profile's depth tiers
    if (const char * e = si::env::str("PF_KV_CAP_MB")) {
        kv_cap_mb = atoi(e);
    }
    int max_slots = 16;       // --max-slots: concurrent sequences (recurrent state)
    bool max_slots_explicit = si::env::str("PF_MAX_SLOTS") != nullptr;
    int moe_resident = 0;      // --moe-resident: experts kept on the device per layer
    size_t moe_vram_mb = 0;     // --moe-vram-mb: device budget for the expert bank
    size_t engram_ram_mb = engine_config::kEngramRamAuto; // --engram-ram-mb: 0 = off, unset = profile default
    size_t moe_ram_mb = 0;      // --moe-ram-mb: host budget for the decoded-expert tier
    int q4_tail_skip = engine_config::kQ4TailSkipAuto; // --q4-tail-skip: 0 = exact (unset = env, else 0)
    bool yarn = false;          // --yarn: YaRN context extension
    int yarn_orig_ctx = 0;      // 0 = the GGUF's declared context_length
    float yarn_factor = 0.0f;   // 0 = derive from --ctx / trained context
    float yarn_beta_fast = 32.0f, yarn_beta_slow = 1.0f, yarn_attn_factor = 0.0f;
    if (const char * e = si::env::str("PF_MAX_SLOTS")) {
        max_slots = atoi(e);
    }
    int max_tokens = 256;
    bool max_tokens_set = false;
    std::string json_schema_path; // --json-schema: guided decoding
    bool json_object_mode = false; // --json-object
    float temp = 0.7f;
    float top_p = 0.95f;
    int top_k = 40;
    float min_p = 0.0f;
    float repeat_penalty = 1.0f;
    int repeat_last_n = 64;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    // Which sampling flags the command line actually named.  Everything else
    // takes the model profile's preset for the active mode (gen only), so a
    // bare `gen` uses the model card's recommendation instead of a generic 0.7.
    uint32_t sampling_set = 0;
    bool raw = false;
    bool thinking = false; // --thinking: chat template `enable_thinking`
    std::string mmproj_path;
    std::string audio_mmproj_path;
    std::vector<std::string> image_paths;
    std::vector<std::string> audio_paths;
    std::vector<std::string> video_paths;
    int max_video_frames = 16;
    int max_video_side = 768;
    // three-tier prefix cache: --pc-vram-mb (device), --pc-ram-mb (host), and
    // --pc-disk-mb (directory via --pc-dir); --pc-mem-mb is a VRAM alias
    std::string pc_dir;
    int pc_disk_mb = -1;
    int pc_mem_mb = -1;
    int pc_ram_mb = -1;
    int pc_vram_mb = -1;
    int device = -1; // -1 auto (PF_DEVICE), 0 gpu, 1 cpu
    std::string layer_map; // multi-device: "0-13:gpu,14-27:cpu"
    bool expert_link_skew = true; // --no-expert-link-skew: A/B off for the H2D slot tilt
    // speculative decoding: --spec-type {none,mtp,dflash2} (llama.cpp spelling).
    // --mtp / --mtp-device are kept as aliases of --spec-type mtp /
    // --spec-draft-device.
    std::string spec_type;      // empty = unset (then PF_SPEC_TYPE, then none)
    std::string spec_draft;     // DFlash/DFlash2 drafter GGUF
    int spec_nmax = 0;          // draft tokens per cycle (0 = the type's default)
    int spec_dev = 0;           // device partition the draft runs on
    bool spec_dev_set = false;  // --spec-draft-device / --mtp-device was named
    int mtp_k = -1;             // -1 absent, -2 requested without N (profile default), >=0 explicit N
    std::string cmd;
    bool bad_arg = false;
    // bench / perplexity options
    bool opt_json = false;
    bool opt_sweep = false;
    std::string pp_text, tg_text, depths_text, batch_text;
    int opt_reps = 3;
    int opt_warmup = 1;
    int pc_override = -1;
    std::vector<std::string> corpora;
    int chunk_rows = 32;
    int score_topk = 20;
    std::string dump_logp, dump_topk, reference;
    std::string protocol_text = "document";
    int ppl_stride = 0;
    int ppl_chunks = -1;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        // `a` is the option currently being parsed; a missing value is a hard
        // error rather than silently overwriting the default with ""
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                si::logf("error: %s requires a value\n", a.c_str());
                bad_arg = true;
                return "";
            }
            return argv[++i];
        };
        if (a == "--model") {
            model_path = next();
        } else if (a == "--prompt") {
            prompt = next();
        } else if (a == "--ctx") {
            std::string v = next();
            ctx_explicit = true;
            if (v == "full") {
                ctx_full = true;
            } else {
                ctx = atoi(v.c_str());
            }
        } else if (a == "--blocks") {
            blocks = atoi(next().c_str());
        } else if (a == "--kv-cap-mb") {
            kv_cap_mb = atoi(next().c_str());
        } else if (a == "--port") {
            port = atoi(next().c_str());
        } else if (a == "--host") {
            host = next();
        } else if (a == "--control-host") {
            control_host = next();
        } else if (a == "--control-port") {
            control_port = atoi(next().c_str());
        } else if (a == "--control-token") {
            control_token = next();
        } else if (a == "--control-token-file") {
            control_token_file = next();
        } else if (a == "--capi-host") {
            capi_host = next();
        } else if (a == "--capi-port") {
            capi_port = atoi(next().c_str());
        } else if (a == "--capi-token") {
            capi_token = next();
        } else if (a == "--capi-token-file") {
            capi_token_file = next();
        } else if (a == "--json-schema") {
            json_schema_path = next();
        } else if (a == "--json-object") {
            json_object_mode = true;
        } else if (a == "--max-tokens") {
            max_tokens = atoi(next().c_str());
            max_tokens_set = true;
        } else if (a == "--json") {
            opt_json = true;
        } else if (a == "--pp") {
            pp_text = next();
        } else if (a == "--tg") {
            tg_text = next();
        } else if (a == "--depths" || a == "--depth") {
            depths_text = next();
        } else if (a == "--batch" || a == "--concurrency") {
            batch_text = next();
        } else if (a == "--sweep") {
            opt_sweep = true;
        } else if (a == "--reps") {
            opt_reps = atoi(next().c_str());
        } else if (a == "--warmup") {
            opt_warmup = atoi(next().c_str());
        } else if (a == "--prefix-cache" || a == "--pc") {
            const std::string v = next();
            if (v == "on" || v == "1") {
                pc_override = 1;
            } else if (v == "off" || v == "0") {
                pc_override = 0;
            } else {
                si::logf("error: %s expects on|off\n", a.c_str());
                return 1;
            }
        } else if (a == "--corpus") {
            corpora.push_back(next());
        } else if (a == "--chunk-rows") {
            chunk_rows = atoi(next().c_str());
        } else if (a == "--topk" || a == "--dump-topk-n") {
            score_topk = atoi(next().c_str());
        } else if (a == "--dump-logp") {
            dump_logp = next();
        } else if (a == "--dump-topk" || a == "--dump-topk-file") {
            dump_topk = next();
        } else if (a == "--reference") {
            reference = next();
        } else if (a == "--protocol") {
            protocol_text = next();
        } else if (a == "--llama-perplexity") {
            protocol_text = "llama-perplexity";
        } else if (a == "--ppl-stride") {
            ppl_stride = atoi(next().c_str());
        } else if (a == "--chunks") {
            ppl_chunks = atoi(next().c_str());
        } else if (a == "--temp") {
            temp = (float)atof(next().c_str());
            sampling_set |= kSampTemperature;
        } else if (a == "--top-p") {
            top_p = (float)atof(next().c_str());
            sampling_set |= kSampTopP;
        } else if (a == "--top-k") {
            top_k = atoi(next().c_str());
            sampling_set |= kSampTopK;
        } else if (a == "--min-p") {
            min_p = (float)atof(next().c_str());
            sampling_set |= kSampMinP;
        } else if (a == "--repeat-penalty") {
            repeat_penalty = (float)atof(next().c_str());
            sampling_set |= kSampRepeatPenalty;
        } else if (a == "--repeat-last-n") {
            repeat_last_n = atoi(next().c_str());
        } else if (a == "--presence-penalty") {
            presence_penalty = (float)atof(next().c_str());
            sampling_set |= kSampPresencePenalty;
        } else if (a == "--frequency-penalty") {
            frequency_penalty = (float)atof(next().c_str());
            sampling_set |= kSampFrequencyPenalty;
        } else if (a == "--raw") {
            raw = true;
        } else if (a == "--thinking" || a == "--enable-thinking") {
            thinking = true;
        } else if (a == "--mmproj") {
            mmproj_path = next();
        } else if (a == "--audio-mmproj") {
            audio_mmproj_path = next();
        } else if (a == "--image") {
            image_paths.push_back(next());
        } else if (a == "--audio") {
            audio_paths.push_back(next());
        } else if (a == "--video") {
            video_paths.push_back(next());
        } else if (a == "--max-video-frames") {
            max_video_frames = atoi(next().c_str());
        } else if (a == "--max-video-side") {
            max_video_side = atoi(next().c_str());
        } else if (a == "--pc-dir") {
            pc_dir = next();
        } else if (a == "--pc-disk-mb") {
            pc_disk_mb = atoi(next().c_str());
        } else if (a == "--pc-mem-mb") {
            pc_mem_mb = atoi(next().c_str());
        } else if (a == "--pc-ram-mb") {
            pc_ram_mb = atoi(next().c_str());
        } else if (a == "--pc-vram-mb") {
            pc_vram_mb = atoi(next().c_str());
        } else if (a == "--kv-type") {
            const std::string v = next();
            kv_dtype_t kt, vt;
            if (!kv_dtype_parse_pair(v.c_str(), kt, vt)) {
                si::logf("error: --kv-type expects i4|i8|bf16|f16|f32, or K:V "
                                "(e.g. i8:i4)\n");
                return 1;
            }
            kv_dtype_set_kv(kt, vt);
            kv_type_explicit = true;
        } else if (a == "--layer-map") {
            layer_map = next();
        } else if (a == "--no-expert-link-skew") {
            expert_link_skew = false;
        } else if (a == "--spec-type") {
            const std::string v = next();
            if (v != "none" && v != "mtp" && v != "dflash2" && v != "dflash" && v != "dspark") {
                si::logf("error: --spec-type expects none|mtp|dflash2|dspark\n");
                return 1;
            }
            spec_type = v;
        } else if (a == "--spec-draft-model") {
            spec_draft = next();
        } else if (a == "--spec-draft-n-max") {
            spec_nmax = std::atoi(next().c_str());
        } else if (a == "--spec-draft-device") {
            spec_dev = std::atoi(next().c_str());
            spec_dev_set = true;
        } else if (a == "--mtp") {
            // The draft length is optional: a bare `--mtp` uses the model
            // profile's measured optimum and never swallows the next flag
            // (`--mtp gen ...`); an explicit N still wins.
            mtp_k = -2;
            if (i + 1 < argc) {
                const char * nv = argv[i + 1];
                bool num = nv[0] != '\0';
                for (const char * c = nv; *c && num; c++) {
                    num = *c >= '0' && *c <= '9';
                }
                if (num) {
                    mtp_k = std::atoi(argv[++i]);
                }
            }
        } else if (a == "--mtp-device") {
            spec_dev = std::atoi(next().c_str());
            spec_dev_set = true;
        } else if (a == "--moe-resident") {
            // ncmoe-style split: keep only N experts per layer on the device and
            // compute the rest on the host.  0 (the default) keeps every expert
            // resident, which is what a model that fits does anyway.
            moe_resident = std::atoi(next().c_str());
        } else if (a == "--moe-vram-mb") {
            moe_vram_mb = (size_t) std::atoi(next().c_str());
        } else if (a == "--engram-ram-mb") {
            engram_ram_mb = (size_t) std::atoi(next().c_str());
        } else if (a == "--moe-ram-mb") {
            moe_ram_mb = (size_t) std::atoi(next().c_str());
        } else if (a == "--q4-tail-skip") {
            // qwen4exp's routed-expert tail-skip: a missed expert whose best
            // rank over the batch is >= N is not admitted (it contributes
            // zero).  0 = the exact expert set, the default; 1..9 are
            // meaningful and >= 10 is effectively off.  Negative and
            // non-numeric values are rejected rather than clamped.
            const std::string v = next();
            bool ok = !v.empty();
            for (const char c : v) {
                if (c < '0' || c > '9') {
                    ok = false;
                }
            }
            if (!ok) {
                si::logf("error: --q4-tail-skip expects a non-negative integer\n");
                bad_arg = true;
            } else {
                q4_tail_skip = std::atoi(v.c_str());
            }
        } else if (a == "--max-slots") {
            // Bounds the engine's per-slot recurrent state.  That state is the
            // largest non-weight allocation on a 27B (1.125 GiB per card at 16
            // slots), and a single-stream long-context run uses one slot, so this
            // is the cheapest context headroom there is.  The server never hands
            // out a slot index above it.
            max_slots = std::atoi(next().c_str());
            max_slots_explicit = true;
        } else if (a == "--yarn") {
            yarn = true;
        } else if (a == "--yarn-orig-ctx") {
            yarn_orig_ctx = std::atoi(next().c_str());
            yarn = true;
        } else if (a == "--yarn-factor") {
            yarn_factor = (float)std::atof(next().c_str());
            yarn = true;
        } else if (a == "--yarn-beta-fast") {
            yarn_beta_fast = (float)std::atof(next().c_str());
        } else if (a == "--yarn-beta-slow") {
            yarn_beta_slow = (float)std::atof(next().c_str());
        } else if (a == "--yarn-attn-factor") {
            yarn_attn_factor = (float)std::atof(next().c_str());
        } else if (a == "--device") {
            const std::string v = next();
            device_str = v;
            if (v == "cpu" || v == "host" || v == "npu") {
                device = 1;
            } else if (v == "gpu" || v.rfind("gpu.", 0) == 0) {
                device = 0;
            } else if (v == "auto") {
                device = -1;
            } else {
                si::logf("error: --device expects cpu|gpu|auto|npu\n");
                return 1;
            }
        } else if (a == "--embed-max-seq") {
            embed_max_seq = atoi(next().c_str());
        } else if (a == "--cpu-threads") {
            cpu_set_thread_count(atoi(next().c_str()));
        } else if (a == "-h" || a == "--help") {
            usage(argv[0]);
            return 0;
        } else if (!a.empty() && a[0] == '-') {
            si::logf("error: unknown option %s\n", a.c_str());
            usage(argv[0]);
            return 1;
        } else {
            cmd = a;
        }
    }

    if (bad_arg) {
        usage(argv[0]);
        return 1;
    }
    if (cmd.empty()) {
        usage(argv[0]);
        return 1;
    }
    if (cmd == "ppl" || cmd == "score") {
        cmd = "perplexity";
    }

    bench_options bench_opt;
    perplexity_options ppl_opt;
    bool bench_auto_ctx = false;
    if (cmd == "bench") {
        bench_opt.json = opt_json;
        bench_opt.sweep = opt_sweep;
        bench_opt.reps = opt_reps;
        bench_opt.warmup = opt_warmup;
        if (opt_sweep) {
            bench_opt.pp = {512};
            bench_opt.tg = {128};
            bench_opt.depths = {512, 4096, 16384, 65536, 131072};
            bench_opt.batch = {1, 2, 4, 8, 16, 32};
        }
        auto parse_bad = [&](const std::string & err) {
            if (opt_json) {
                printf("%s\n", dump_json({{"schema", "sycl-infer-bench-v1"},
                                          {"error", {{"message", err}, {"type", "invalid_config"}}}})
                                         .c_str());
            }
            si::logf("error: %s\n", err.c_str());
            return 1;
        };
        std::string lerr;
        if (!pp_text.empty() && !parse_int_list(pp_text, bench_opt.pp, lerr)) {
            return parse_bad("--pp: " + lerr);
        }
        if (!tg_text.empty() && !parse_int_list(tg_text, bench_opt.tg, lerr)) {
            return parse_bad("--tg: " + lerr);
        }
        if (!depths_text.empty() && !parse_int_list(depths_text, bench_opt.depths, lerr)) {
            return parse_bad("--depths: " + lerr);
        }
        if (!batch_text.empty() && !parse_int_list(batch_text, bench_opt.batch, lerr)) {
            return parse_bad("--batch: " + lerr);
        }
        if (opt_reps < 1) {
            return parse_bad("--reps must be >= 1");
        }
        if (opt_warmup < 0) {
            return parse_bad("--warmup must be >= 0");
        }
        const int req = bench_required_seq(bench_opt, lerr);
        if (!lerr.empty()) {
            return parse_bad(lerr);
        }
        if (!ctx_full) {
            if (!ctx_explicit) {
                ctx = req;
                bench_auto_ctx = true;
            } else if (ctx < req) {
                return parse_bad("requested cells need sequence length " + std::to_string(req) +
                                 " but --ctx is " + std::to_string(ctx));
            }
        }
        if (!max_slots_explicit) {
            const int max_batch = *std::max_element(bench_opt.batch.begin(), bench_opt.batch.end());
            max_slots = std::max(max_slots, std::min(max_batch, kMaxB));
        }
    } else if (cmd == "perplexity") {
        ppl_opt.json = opt_json;
        ppl_opt.corpora = corpora;
        ppl_opt.chunk_rows = chunk_rows;
        ppl_opt.topk = score_topk;
        ppl_opt.max_tokens = max_tokens_set ? max_tokens : 0;
        ppl_opt.dump_logp = dump_logp;
        ppl_opt.dump_topk = dump_topk;
        ppl_opt.reference = reference;
        if (protocol_text == "default" || protocol_text == "docs") {
            ppl_opt.protocol = "document";
        } else if (protocol_text == "llama") {
            ppl_opt.protocol = "llama-perplexity";
        } else {
            ppl_opt.protocol = protocol_text;
        }
        if (ppl_opt.protocol != "document" && ppl_opt.protocol != "llama-perplexity") {
            si::logf("error: unknown --protocol '%s' (expected document or llama-perplexity)\n",
                     protocol_text.c_str());
            return 1;
        }
        if (ppl_opt.protocol == "document" && (ppl_stride != 0 || ppl_chunks != -1)) {
            si::logf("error: --ppl-stride/--chunks require --protocol llama-perplexity\n");
            return 1;
        }
        if (ppl_stride < 0) {
            si::logf("error: --ppl-stride must be >= 0\n");
            return 1;
        }
        if (ppl_chunks == 0 || ppl_chunks < -1) {
            si::logf("error: --chunks must be >= 1 or -1 (all)\n");
            return 1;
        }
        ppl_opt.ppl_stride = ppl_stride;
        ppl_opt.chunks = ppl_chunks;
        if (ppl_opt.max_tokens < 0) {
            si::logf("error: --max-tokens must be >= 0 for perplexity\n");
            return 1;
        }
    }

    if (ctx_full) {
        try {
            ctx = model_context_length(model_path);
        } catch (const std::exception & ex) {
            si::logf("error: cannot read model context length: %s\n", ex.what());
            return 1;
        }
        if (ctx <= 0) {
            si::logf("error: model does not declare a context length (%s)\n", model_path.c_str());
            return 1;
        }
    }

    const bool ctx_auto = ctx <= 0;
    if (ctx_auto) {
        ctx = (cmd == "perplexity" && ppl_opt.protocol == "llama-perplexity") ? 512 : kDefaultCtx;
    }
    if (cmd == "perplexity") {
        ppl_opt.user_ctx = ctx;
        ppl_opt.ctx = ctx;
        if (ppl_opt.protocol == "llama-perplexity" && ppl_opt.ppl_stride > 0) {
            const int eval_ctx = ctx + ppl_opt.ppl_stride / 2;
            ctx = eval_ctx;
            ppl_opt.ctx = eval_ctx;
        }
    }

    try {
        // The block pool must hold max_seq tokens or prefill cannot use the
        // whole context.  Historical default: 512 blocks committed at startup
        // (16k tokens) which is enough for short contexts and keeps the memory
        // footprint low; the cap is auto-sized to the context so the pool can
        // grow into the rest on demand.  An explicit --ctx keeps the old eager
        // sizing (max(512, ceil(ctx/32))), an explicit --blocks is honored as
        // the initial committed size.  --ctx full can name a very large context,
        // so it commits lazily like auto instead of eagerly.
        const bool lazy_blocks = ctx_auto || ctx_full || bench_auto_ctx;
        const int need_blocks = (ctx + kBlockSize - 1) / kBlockSize;
        int n_blocks = blocks > 0 ? blocks : (lazy_blocks ? 512 : std::max(512, need_blocks));
        if (kv_cap_mb != INT_MIN && n_blocks < need_blocks) {
            n_blocks = need_blocks;
        }

        if (spec_dev > 0) {
            setenv("PF_MTP_DEV", std::to_string(spec_dev).c_str(), 1);
            setenv("PF_DFLASH_DEV", std::to_string(spec_dev).c_str(), 1);
        }
        if (spec_dev_set) {
            setenv("PF_DS41_DSPARK_DEV", std::to_string(spec_dev).c_str(), 1);
        }
        // --spec-type selects the drafter; a dflash2 run without a drafter GGUF
        // is an error rather than a silent plain decode
        std::string stype = spec_type;
        if (stype.empty()) {
            if (const char * e = si::env::str("PF_SPEC_TYPE")) {
                stype = e;
            }
        }
        if (stype.empty()) {
            if (const char * e = si::env::str("PF_DS41_DSPARK")) {
                // PF_DS41_DSPARK=1 autodetects a dspark*.gguf sidecar next to
                // the trunk; a value that is not a boolean is the sidecar path.
                if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0) {
                    // explicitly off
                } else if (std::strcmp(e, "1") == 0 || std::strcmp(e, "on") == 0) {
                    stype = "dspark";
                } else {
                    stype = "dspark";
                    if (spec_draft.empty()) {
                        spec_draft = e;
                    }
                }
            }
        }
        if (mtp_k != -1 && stype.empty()) {
            stype = "mtp"; // legacy --mtp
        }
        if (stype == "dflash") {
            stype = "dflash2";
        }
        if (stype == "dspark" && spec_draft.empty()) {
            if (const char * e = si::env::str("PF_DS41_DSPARK_DRAFT")) {
                spec_draft = e;
            } else {
                namespace fs = std::filesystem;
                std::error_code ec;
                const fs::path trunk(model_path);
                const fs::path dir = trunk.has_parent_path() ? trunk.parent_path() : fs::path(".");
                std::vector<std::string> cands;
                for (const auto & ent : fs::directory_iterator(dir, ec)) {
                    if (!ent.is_regular_file(ec)) {
                        continue;
                    }
                    const std::string name = ent.path().filename().string();
                    if (ent.path().extension() == ".gguf" && name.rfind("dspark", 0) == 0) {
                        cands.push_back(ent.path().string());
                    }
                }
                std::sort(cands.begin(), cands.end());
                if (!cands.empty()) {
                    spec_draft = cands.front();
                }
            }
        }
        if (stype == "dflash2" && spec_draft.empty()) {
            si::logf("error: --spec-type dflash2 needs --spec-draft-model <drafter.gguf>\n");
            return 1;
        }
        if (stype == "dspark" && spec_draft.empty()) {
            si::logf("error: --spec-type dspark needs --spec-draft-model <sidecar.gguf> "
                     "or a dspark*.gguf sidecar next to the trunk (PF_DS41_DSPARK_DRAFT)\n");
            return 1;
        }
        if (stype != "none" && stype.empty()) {
            stype = "none";
        }
        int mtp_len = 0;             // MTP draft length
        int draft_k = 0;             // dflash2 draft length
        if (stype == "mtp") {
            // --mtp [N] wins (including N = 0 = off); --spec-draft-n-max is the
            // llama.cpp spelling; bare --mtp / --spec-type mtp uses the model
            // profile's measured optimum (-1 sentinel).
            mtp_len = (mtp_k >= 0) ? mtp_k : (spec_nmax > 0 ? spec_nmax : -1);
        } else if (stype == "dflash2") {
            draft_k = spec_nmax;
        }
        if (stype == "dspark" && spec_nmax > 0) {
            setenv("PF_DS41_DSPARK_NMAX", std::to_string(spec_nmax).c_str(), 1);
        }
        // Embedding models (GGUF `bert`, e.g. BGE-M3) are bidirectional
        // encoders with no LM head or KV cache: route them to the dedicated
        // embedding engine/HTTP server before the autoregressive engine is
        // constructed.  The device string is passed through so `--device npu`
        // selects the NPU executor instead of a SYCL queue.
        if (embedding::is_embedding_model(model_path)) {
            embedding::engine_config ecfg;
            ecfg.model_path = model_path;
            ecfg.device = device_str;
            ecfg.max_seq = embed_max_seq;
            auto ee = std::make_unique<embedding::engine>(ecfg);
            si::logf("[embed] model=%s device=%s dim=%d seq=%d\n",
                     model_path.c_str(), ee->device().c_str(), ee->dim(), ecfg.max_seq);
            if (cmd == "embed") {
                const auto vecs = ee->embed({prompt});
                for (size_t i = 0; i + 1 < vecs[0].size(); ++i) printf("%.9g,", vecs[0][i]);
                if (!vecs[0].empty()) printf("%.9g\n", vecs[0].back());
                return 0;
            }
            if (cmd == "serve") {
                embedding::server_config scfg;
                scfg.host = host;
                scfg.port = port;
                scfg.model_id = "sycl-infer-embedding";
                return embedding::serve(*ee, scfg);
            }
            si::logf("error: an embedding model only supports the 'embed' and 'serve' commands\n");
            return 1;
        }

        // qwen4exp MTP phase 2 runs on the CLI direct path only.  The paged KV
        // must cover the whole context; that is a correctness requirement for
        // --mtp, not a performance knob.  QSA + MTP: below the QSA dense-
        // equivalence budget (idx_top_k = 2048 keys) dense attention is exactly
        // the reference selector, so a short request keeps the dense, pool-free
        // config; above it the verify uses the QSA sparse path with the indexer
        // ring rolled back to the accepted prefix (q4_mtp_generate makes that
        // decision once the prompt is known).  PF_Q4_MTP_QSA=1 forces QSA,
        // PF_Q4_MTP_QSA=0 or PF_Q4_NOQSA=1 forces dense.
        if ((cmd == "gen" || cmd == "serve") && mtp_len != 0) {
            setenv("PF_Q4_MTP_DRAFT", "1", 1);
            if (mtp_len > 0) {
                char kb[16];
                snprintf(kb, sizeof(kb), "%d", mtp_len);
                setenv("PF_Q4_MTP_K", kb, 1);
            }
            const char * mq = si::env::str("PF_Q4_MTP_QSA");
            if (mq && atoi(mq) == 0) {
                setenv("PF_Q4_NOQSA", "1", 1);
            }
        }
        engine_config ec;
        ec.model_path = model_path;
        ec.max_seq = ctx;
        ec.max_slots = max_slots;
        ec.moe_resident = moe_resident;
        ec.moe_vram_mb = moe_vram_mb;
        ec.engram_ram_mb = engram_ram_mb;
        ec.moe_ram_mb = moe_ram_mb;
        ec.q4_tail_skip = q4_tail_skip;
        ec.n_splits = 16;
        ec.n_blocks = n_blocks;
        ec.yarn = yarn;
        ec.yarn_orig_ctx = yarn_orig_ctx;
        ec.yarn_factor = yarn_factor;
        ec.yarn_beta_fast = yarn_beta_fast;
        ec.yarn_beta_slow = yarn_beta_slow;
        ec.yarn_attn_factor = yarn_attn_factor;
        // INT_MIN is this file's "flag absent" marker; the config speaks -1
        ec.kv_cap_mb = kv_cap_mb == INT_MIN ? -1 : kv_cap_mb;
        if (kv_type_explicit) {
            // Carry the CLI choice into the config: the engine only skips the
            // profile's kv_tiers when cfg.kv_k >= 0 (the process-wide
            // kv_dtype_set_kv alone let the depth tier overwrite --kv-type).
            ec.kv_k = (int)kv_k_dtype();
            ec.kv_v = (int)kv_v_dtype();
        }
        if (pc_override >= 0 && (cmd == "bench" || cmd == "perplexity")) {
            ec.prefix_cache = pc_override;
        }
        ec.pc_dir = pc_dir;
        ec.pc_disk_mb = pc_disk_mb;
        ec.pc_mem_mb = pc_mem_mb;
        ec.pc_ram_mb = pc_ram_mb;
        ec.pc_vram_mb = pc_vram_mb;
        ec.device = device;
        ec.layer_map = layer_map;
        ec.expert_link_skew = expert_link_skew;
        ec.mtp_k = mtp_len;
        ec.draft_path = (stype == "dflash2" || stype == "dspark") ? spec_draft : std::string();
        ec.draft_k = draft_k;
        ec.draft_dev = spec_dev;
        // The engine construction is the STARTUP: loading the GGUF, uploading
        // the weights, sizing the KV pool.  A failure here is a configuration
        // or environment problem, and the same attempt would fail the same
        // way - so it gets its own exit code and the router does not retry
        // it.  Everything after it is a runtime failure.
        std::unique_ptr<engine> ep;
        try {
            ep = std::make_unique<engine>(ec);
        } catch (const std::exception & ex) {
            si::logf("error: %s\n", ex.what());
            si::logf("(exit %d: a startup failure - do not retry, the same attempt would fail the same way)\n",
                    kExitStartupFailure);
            return kExitStartupFailure;
        }
        engine & e = *ep;
        if (mtp_len < 0) {
            mtp_len = e.mtp.mtp_k; // -1 = profile default, resolved by the engine
        }
        {
            const char * isa = cpu_isa_spec();
            if (e.cpu_mode) {
                si::logf("[dev] backend=cpu (isa=%s, threads=%d), kv in host RAM\n", isa, cpu_thread_count());
            } else {
                si::logf("[dev] backend=gpu (%s)\n",
                        e.q.get_device().get_info<sycl::info::device::name>().c_str());
            }
        }
        {
            // A fixed pool (the multi-device path) commits the whole cap at
            // startup, so reporting pool_blocks would understate it (the block
            // allocator only hands out 16 at a time while the device allocation
            // is the full cap).  A virtual pool commits lazily, so its committed
            // extent is what pool_blocks says.
            const int kv_blocks_now = e.kv_virtual ? e.pool_blocks : e.pool_cap;
            const double kv_mb = (double)(e.kv_virtual ? e.kv_bytes_total() : e.kv_bytes_cap()) / (1024.0 * 1024.0);
            const double cap_mb = (double)e.kv_bytes_cap() / (1024.0 * 1024.0);
            const double per_tok_kb =
                kv_blocks_now > 0 ? (double)kv_mb * 1024.0 / (double)((size_t)kv_blocks_now * kBlockSize) : 0.0;
            char kvname[32];
            if (kv_k_dtype() == kv_v_dtype()) {
                snprintf(kvname, sizeof(kvname), "%s", kv_dtype_name(kv_k_dtype()));
            } else {
                snprintf(kvname, sizeof(kvname), "%s:%s", kv_dtype_name(kv_k_dtype()), kv_dtype_name(kv_v_dtype()));
            }
            si::logf(
                    "[ctx] max_seq=%d tokens%s, kv_blocks=%d (%d tokens), kv_pool=%.0f MB, "
                    "kv_cap=%d blocks (%.0f MB, %s), kv_type=%s (%.0f KB/token)\n",
                    e.max_seq, ctx_full ? " (full)" : (ctx_auto ? " (auto)" : ""), n_blocks, n_blocks * kBlockSize,
                    kv_mb, e.pool_cap, cap_mb, e.kv_virtual ? "virtual USM" : "fixed", kvname,
                    per_tok_kb);
            // device memory report (best effort: the free_memory aspect is not
            // implemented by every backend)
            try {
                if (e.q.get_device().has(sycl::aspect::ext_intel_free_memory)) {
                    const uint64_t free_b = e.q.get_device().get_info<sycl::ext::intel::info::device::free_memory>();
                    si::logf("[ctx] device free memory %.0f MB, KV reservation %.0f MB%s\n",
                            (double)free_b / (1024.0 * 1024.0), cap_mb,
                            (double)free_b < cap_mb * 0.5 ? " (WARNING: KV cap exceeds half the free memory)" : "");
                }
            } catch (...) {
            }
        }
        if (cmd == "bench") {
            bench_run_info info;
            info.model_path = model_path;
            info.layer_map = layer_map;
            info.ctx = e.max_seq;
            info.max_slots = e.max_slots;
            info.engram_ram_mb = engram_ram_mb;
            info.prefix_cache_override = pc_override >= 0;
            info.prefix_cache_value = pc_override;
            return run_bench(e, bench_opt, info);
        }
        if (cmd == "perplexity") {
            return run_perplexity(e, ppl_opt, model_path);
        }
        if (cmd == "serve") {
            server_config cfg;
            cfg.host = host;
            cfg.port = port;
            cfg.control_host = control_host;
            cfg.control_port = control_port;
            // A token file is the container-friendly way to hand a secret to
            // a worker (a mounted secret, not an environment variable).
            if (!control_token_file.empty()) {
                std::ifstream f(control_token_file, std::ios::binary);
                if (!f) {
                    si::logf("error: cannot read the control token file '%s'\n", control_token_file.c_str());
                    return 1;
                }
                std::string tok;
                std::getline(f, tok);
                while (!tok.empty() && (tok.back() == '\n' || tok.back() == '\r')) {
                    tok.pop_back();
                }
                control_token = tok;
            }
            cfg.control_token = control_token;
            cfg.capi_host = capi_host;
            cfg.capi_port = capi_port;
            if (!capi_token_file.empty()) {
                std::ifstream f(capi_token_file, std::ios::binary);
                if (!f) {
                    si::logf("error: cannot read the C API token file '%s'\n", capi_token_file.c_str());
                    return 1;
                }
                std::string tok;
                std::getline(f, tok);
                while (!tok.empty() && (tok.back() == '\n' || tok.back() == '\r')) {
                    tok.pop_back();
                }
                capi_token = tok;
            }
            cfg.capi_token = capi_token;
            cfg.mmproj_path = mmproj_path;
            cfg.audio_mmproj_path = audio_mmproj_path;
            cfg.max_video_frames = max_video_frames;
            cfg.max_video_side = max_video_side;
            return serve(e, cfg);
        }
        if (cmd == "gen") {
            // PF_PROMPT_FILE lets long prompts bypass the command-line size
            // limit when benchmarking long-context prefill.
            if (const char * pf = si::env::str("PF_PROMPT_FILE"); pf && *pf) {
                std::ifstream pff(pf, std::ios::binary);
                if (!pff) {
                    si::logf("error: cannot read the prompt file '%s'\n", pf);
                    return 1;
                }
                prompt.assign((std::istreambuf_iterator<char>(pff)), std::istreambuf_iterator<char>());
            }
            gen_params gp;
            gp.max_tokens = max_tokens;
            gp.temperature = temp;
            gp.top_p = top_p;
            gp.top_k = top_k;
            gp.min_p = min_p;
            gp.repeat_penalty = repeat_penalty;
            gp.repeat_last_n = repeat_last_n;
            gp.presence_penalty = presence_penalty;
            gp.frequency_penalty = frequency_penalty;
            gp.sampling_set = sampling_set;
            if (json_object_mode) {
                gp.guided = make_guided_json_object(e.tk);
            } else if (!json_schema_path.empty()) {
                std::ifstream sf(json_schema_path, std::ios::binary);
                if (!sf) {
                    si::logf("error: cannot read the JSON schema '%s'\n", json_schema_path.c_str());
                    return 1;
                }
                const std::string schema_text((std::istreambuf_iterator<char>(sf)), std::istreambuf_iterator<char>());
                gp.guided = make_guided_from_tokenizer(e.tk, schema_text);
            }
            if (gp.guided) {
                // The constrained document must start at the first generated
                // token, so no reasoning block precedes it.
                thinking = false;
            }
            // Sampling flags named on the command line win; the rest comes from
            // the model profile's preset for the mode this run is in.
            if (e.m.prof) {
                apply_profile_sampling(gp, *e.m.prof, thinking);
            }
            utf8_stream_buffer ub;
            const bool dump_gen = si::env::flag("PF_DUMP_GEN");
            auto emit = [&](int tok) {
                if (dump_gen) {
                    si::logf("[gen] id=%d '%s'\n", tok, e.tk.token_piece(tok).c_str());
                }
                fputs(ub.push(e.tk.token_piece(tok)).c_str(), stdout);
                fflush(stdout);
                return true;
            };
            if (!image_paths.empty() || !video_paths.empty() || !audio_paths.empty()) {
                std::vector<mm_image> imgs;
                std::vector<mm_video> vids;
                std::vector<mm_audio> auds;
                std::vector<mm_media_ref> order;
                vision_model vm_owned;
                audio_model am_owned;
                vision_model & vm = vm_owned;
                audio_model & am = am_owned;
                bool am_loaded = false;
                image_preproc_cfg img_cfg;
                mm_video_fmt vfmt;
                vfmt.max_frames = max_video_frames;
                vfmt.max_side = max_video_side;
                audio_preproc_cfg acfg;
                bool vm_loaded = false;
                auto ensure_vm = [&]() {
                    if (!vm_loaded) {
                        if (mmproj_path.empty()) {
                            throw std::runtime_error("--image/--video requires --mmproj <mmproj.gguf>");
                        }
                        vm_owned.load(mmproj_path, e.m.prof ? e.m.prof->vision : model_profile::vision_kind::none);
                        // "loaded" is not "can run": ask before anything else is
                        // allocated, so an unsupported projector geometry is a
                        // message instead of a device fault inside the first
                        // forward with the whole model resident
                        std::string vm_why;
                        if (!vm_owned.runnable(&vm_why)) {
                            throw std::runtime_error("mmproj loaded but cannot run: " + vm_why);
                        }
                        if (vm.hp.proj_dim != e.m.hp.n_embd) {
                            throw std::runtime_error("vision projector output width != text n_embd");
                        }
                        // Upload here rather than letting encode_device do it on
                        // the first image: by then the KV pool has already
                        // claimed its cap, and a 0.9 GB projector on a card that
                        // is already at its ceiling fails as
                        // UR_RESULT_ERROR_OUT_OF_RESOURCES with no hint which
                        // allocation was refused.
                        vm_owned.upload(e.q);
                        if (si::env::flag("PF_MM_DIAG")) {
                            for (const sycl::device & d : sycl::device::get_devices(sycl::info::device_type::gpu)) {
                                si::logf("[mm] %-28s total %.0f MiB, allocatable %.0f MiB\n",
                                        d.get_info<sycl::info::device::name>().c_str(),
                                        d.get_info<sycl::info::device::global_mem_size>() / 1048576.0,
                                        d.get_info<sycl::info::device::max_mem_alloc_size>() / 1048576.0);
                            }
                            si::logf("[mm] vision weights %.0f MiB on %s\n", vm_owned.weights.device_bytes() / 1048576.0,
                                    e.q.get_device().get_info<sycl::info::device::name>().c_str());
                        }
                        img_cfg.patch_size = vm.hp.patch_size;
                        img_cfg.merge = vm.hp.merge;
                        const int patch_area = img_cfg.patch_size * img_cfg.patch_size * img_cfg.merge * img_cfg.merge;
                        img_cfg.min_pixels = vm.hp.min_pixels;
                        img_cfg.max_pixels = kMaxImgTokens * patch_area;
                        for (int c = 0; c < 3; c++) {
                            img_cfg.mean[c] = vm.hp.mean[c];
                            img_cfg.std[c] = vm.hp.std[c];
                        }
                        vm_loaded = true;
                    }
                };
                auto ensure_am = [&]() {
                    if (!am_loaded) {
                        if (audio_mmproj_path.empty()) {
                            throw std::runtime_error("--audio requires --audio-mmproj <audio-mmproj.gguf>");
                        }
                        am_owned.load(audio_mmproj_path);
                        acfg.sample_rate = am.hp.sample_rate;
                        acfg.n_fft = am.hp.n_fft;
                        acfg.hop = am.hp.hop;
                        acfg.n_mel = am.hp.n_mel;
                        acfg.f_min = am.hp.f_min;
                        acfg.f_max = am.hp.f_max;
                        am_loaded = true;
                    }
                };
                for (const std::string & p : image_paths) {
                    ensure_vm();
                    std::vector<uint8_t> rgb;
                    int w = 0, h = 0;
                    std::string err;
                    if (!mm_image_decode_file(p, rgb, w, h, &err)) {
                        throw std::runtime_error("image: " + err);
                    }
                    imgs.push_back(mm_image_preprocess_vision(vm, rgb.data(), w, h, img_cfg));
                    order.push_back({MM_KIND_IMAGE, (int)imgs.size() - 1});
                }
                for (const std::string & p : video_paths) {
                    ensure_vm();
                    mm_video vid;
                    std::string err;
                    if (!mm_video_decode_file(p, vfmt, vid, &err)) {
                        throw std::runtime_error("video: " + err);
                    }
                    vids.push_back(std::move(vid));
                    order.push_back({MM_KIND_VIDEO, (int)vids.size() - 1});
                }
                for (const std::string & p : audio_paths) {
                    ensure_am();
                    mm_audio aud;
                    std::string err;
                    std::vector<uint8_t> bytes;
                    if (!read_file(p, bytes)) {
                        throw std::runtime_error("audio: cannot read " + p);
                    }
                    if (!mm_audio_decode_mem(bytes.data(), bytes.size(), acfg, aud, &err)) {
                        // not a (readable) WAV: hand the file to the ffmpeg CLI
                        if (!mm_audio_decode_ffmpeg(p, aud, &err)) {
                            throw std::runtime_error("audio: " + err);
                        }
                    }
                    auds.push_back(std::move(aud));
                    order.push_back({MM_KIND_AUDIO, (int)auds.size() - 1});
                }
                chat_msg m;
                m.role = "user";
                chat_part tpart;
                tpart.kind = chat_part_kind::TEXT;
                tpart.text = prompt;
                for (const mm_media_ref & mr : order) {
                    chat_part cp;
                    cp.kind = mr.kind == MM_KIND_IMAGE      ? chat_part_kind::IMAGE
                               : mr.kind == MM_KIND_VIDEO   ? chat_part_kind::VIDEO
                                                            : chat_part_kind::AUDIO;
                    m.parts.push_back(std::move(cp));
                }
                m.parts.push_back(std::move(tpart));
                const std::string rendered =
                    render_chat(e.m.chat_template, {m}, /*add_generation_prompt=*/true, thinking);
                mm_prompt mp = mm_build_prompt_mixed_device(vm, am, e.q, e.tk, rendered, imgs, vids, auds, order,
                                                            e.m.hp.n_embd, e.d_img_embd, max_video_frames);
                e.generate_mm(mp, gp, emit);
                fputs(ub.flush().c_str(), stdout);
                printf("\n");
                return 0;
            }
            std::vector<int> toks;
            if (raw) {
                toks = e.tk.encode(prompt, /*parse_special=*/true);
            } else {
                std::vector<chat_msg> msgs = {{"user", prompt}};
                toks = e.tk.encode(render_chat(e.m.chat_template, msgs, true, thinking));
            }
            // PF_DUMP_PROMPT: dump the exact prompt the model is conditioned on
            // (the rendered chat text and/or the token ids) - the fastest way to
            // tell a bad chat template from a bad forward pass.
            if (si::env::flag("PF_DUMP_PROMPT")) {
                if (!raw) {
                    std::vector<chat_msg> msgs = {{"user", prompt}};
                    si::logf("[prompt] %s\n", render_chat(e.m.chat_template, msgs, true, thinking).c_str());
                }
                si::logf("[prompt ids]");
                for (int tkv : toks) {
                    si::logf(" %d", tkv);
                }
                si::logf("\n");
            }
            const char * rp = si::env::str("PF_GEN_REPEAT");
            const int nrep = rp ? std::max(1, atoi(rp)) : 1;
            const std::vector<int> toks_orig = toks;
            for (int rep = 0; rep < nrep; rep++) {
                std::vector<int> tcopy = toks_orig;
                const auto t0 = std::chrono::steady_clock::now();
                if (mtp_len > 0 && q4_mtp_enabled(e)) {
                    q4_mtp_generate(e, tcopy, gp, emit, nullptr);
                } else {
                    e.generate(tcopy, gp, emit);
                }
                fputs(ub.flush().c_str(), stdout);
                printf("\n");
                const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                si::logf("[gen] repeat %d: %.3f s\n", rep, dt);
            }
            return 0;
        }
    } catch (const std::exception & ex) {
        si::logf("error: %s\n", ex.what());
        return kExitRuntimeError;
    }
    usage(argv[0]);
    return 1;
}

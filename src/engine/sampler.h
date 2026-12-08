#pragma once
#include <cstdint>
#include <memory>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>

namespace si {

struct guided_constraint;
class guided_state;
struct model_profile;

// Which sampling fields a request or CLI flag set explicitly.  A field whose
// bit is clear is filled from the model profile's recommended preset for the
// request's mode (thinking vs instruct) by apply_profile_sampling(); an
// explicit value always wins.  Callers that never consult a profile (tests,
// the C API with explicit options) leave the mask at 0 and keep the values in
// gen_params itself.
enum sampling_field : uint32_t {
    kSampTemperature = 1u << 0,
    kSampTopP = 1u << 1,
    kSampTopK = 1u << 2,
    kSampMinP = 1u << 3,
    kSampRepeatPenalty = 1u << 4,
    kSampPresencePenalty = 1u << 5,
    kSampFrequencyPenalty = 1u << 6,
};

struct gen_params {
    int max_tokens = 256;
    float temperature = 1.0f;
    float top_p = 0.95f;
    int top_k = 40;
    float min_p = 0.0f;
    float repeat_penalty = 1.0f;
    int repeat_last_n = 64;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    // Fields the caller named explicitly (sampling_field bits).  Set by
    // parse_params and the CLI; consumed by apply_profile_sampling.
    uint32_t sampling_set = 0;
    uint64_t seed = 0;
    bool ignore_eos = false;
    // OpenAI logit_bias: token id -> additive logit bias (range [-100, 100]).
    // Empty by default, so sample_token does no extra work.
    std::unordered_map<int, float> logit_bias;
    // Report logprobs for the sampled token (chat `logprobs` or the completion
    // `logprobs` integer); `top_logprobs` bounds the alternatives (0..20).
    bool logprobs = false;
    int top_logprobs = 0;
    // internal: compute the chosen token's logprob for best_of scoring even
    // when the client did not ask for logprobs.
    bool need_score = false;

    // JSON-schema guided decoding (response_format json_schema / json_object).
    // Immutable and shared by an n-choice request; the per-sequence progress
    // lives in sampler_state.  Null means unconstrained.
    std::shared_ptr<const guided_constraint> guided;

    bool wants_logprobs() const {
        return logprobs || need_score;
    }
    // Speculative acceptance compares raw target argmaxes.  Biases and
    // penalties change the sampled greedy token, so those requests must use
    // the ordinary decoder until acceptance applies the same processing.
    bool speculative_greedy() const {
        return !guided && (temperature <= 0.f || top_k == 1) && repeat_penalty == 1.f && presence_penalty == 0.f
               && frequency_penalty == 0.f && logit_bias.empty();
    }
    // The scheduler's device-argmax shortcut yields only a token id.  It cannot
    // honour a logprobs request (which needs the full scaled row) or advance a
    // guided state (there is none in a speculative-greedy request); everything
    // else the sampler does to the row is already excluded by speculative_greedy.
    bool device_argmax_ok() const {
        return speculative_greedy() && !wants_logprobs();
    }
};

// Per-token sampling detail.  Filled only when sample_token is given a
// non-null `out`; `top` is sized by gen_params::top_logprobs.
struct sample_logprobs {
    float logprob = 0.f;                    // logprob of the sampled token
    std::vector<std::pair<int, float>> top; // up to top_logprobs alternatives, highest first
};

struct sampler_state {
    std::mt19937_64 rng;
    // Guided-decoding progress (null unless gen_params::guided is set).  It is
    // per-sequence by construction: a request with n choices gets one
    // sampler_state per choice and shares only the immutable constraint.
    std::shared_ptr<guided_state> guided;
    void seed(uint64_t s) {
        rng.seed(s);
    }
};

int sample_token(const float * logits, int n_vocab, const gen_params & gp, const std::vector<int> & recent,
                 sampler_state & ss, sample_logprobs * out = nullptr);

// Fill every sampling field the caller left unset (gen_params::sampling_set)
// with the model profile's recommended preset for the active mode.  A profile
// that declares no recipe is a no-op, so gen_params keeps whatever the caller
// put there.  Called once per request, after the mode is known: the server
// reads it back from the rendered prompt, the CLI from --thinking.
void apply_profile_sampling(gen_params & gp, const model_profile & prof, bool thinking);

// Accept the id produced by a device argmax for a device_argmax_ok() request.
// The device kernel reduces from -inf and keeps the lowest id on a tie, which
// matches sample_token's strict-`>` scan for every finite row.  The one detail
// it cannot see is that sample_token seeds `best` with logits[0]: a NaN there
// poisons the host scan (it returns token 0), while the device reduction moves
// past it.  Return the id, or -1 to make the caller fall back to the host path.
int accept_device_greedy(int dev_id, int n_vocab, float first_logit);

} // namespace si

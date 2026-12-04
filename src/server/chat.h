#pragma once
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace si {

// Content-part modality for multimodal messages.  `kind` selects the
// placeholder substituted into the rendered template; `data`/`format`/`url`
// carry the raw bytes for image/video/audio parts.  Only `text` is mandatory
// (a text part is `kind == TEXT` with an empty payload).
enum class chat_part_kind { TEXT, IMAGE, VIDEO, AUDIO };

struct chat_part {
    chat_part_kind kind = chat_part_kind::TEXT;
    std::string text;
    // multimodal payload: decoded (or to-be-decoded) media, with the transport
    std::string data;       // raw decoded bytes (image/video/audio)
    std::string format;     // image: png/jpeg; audio: wav/mp3/ogg...
    std::string url;        // source data:/http(s) URL when set
};

// One assistant function call as received in a request (OpenAI `tool_calls`).
struct chat_tool_call {
    std::string id;
    std::string name;
    std::string arguments; // JSON object, kept as a string on the wire
};

struct chat_msg {
    std::string role;
    std::string content;
    // optional structured content: when non-empty it takes precedence over
    // `content` and lets a message interleave text and image parts
    std::vector<chat_part> parts;
    // assistant-only reasoning (OpenAI `reasoning_content`); also accepted
    // inline inside `content` as `<think>...</think>` by the template
    std::string reasoning_content;
    // assistant-only function calls, rendered by the template as `<tool_call>`
    std::vector<chat_tool_call> tool_calls;
    // role == "tool": which call this is the result of
    std::string tool_call_id;
    std::string name;

    chat_msg() = default;
    chat_msg(std::string r, std::string c, std::vector<chat_part> p = {})
        : role(std::move(r)), content(std::move(c)), parts(std::move(p)) {
    }
};

// Render the conversation with the model's Jinja chat template `tmpl` (the
// GGUF `tokenizer.chat_template` string).  Falls back to the built-in Qwen3.5
// ChatML renderer when the template is empty or uses unsupported syntax.
// `tools_json` is the request's OpenAI `tools` array serialized as JSON (empty
// when no tools are offered); it is passed to the template as `tools`.
//
// `enable_thinking` is the request's choice.  When it is `nullopt` the variable
// is NOT passed to the template, so the template's own default applies (a
// Qwen3.6 template opens a `<think>` block; the 0.8B reference does not).  The
// two structural fallbacks have no template to consult, so they treat
// `nullopt` as off.
std::string render_chat(const std::string & tmpl, const std::vector<chat_msg> & msgs, bool add_generation_prompt,
                        std::optional<bool> enable_thinking, const std::string & tools_json = "");

// After rendering: did the template open a reasoning block for the reply?
// This is how the caller learns what the template's default was when the
// request left `enable_thinking` unspecified: thinking is on when the last
// assistant-generation header opens a `<think>` and does not close it.
bool prompt_opens_thinking(const std::string & prompt);

// Built-in ChatML fallback (see render_chat).
// Structural fallback for the DeepSeek-V4.1 template (minja cannot parse it).
std::string render_chat_deepseek(const std::vector<chat_msg> & msgs, bool add_generation_prompt, bool enable_thinking);
// Inkling-2-Mini: the embedded Jinja template uses constructs minja cannot run
// with image parts; this is the structural equivalent (and it is what the
// template renders for text too).
std::string render_chat_inkling(const std::vector<chat_msg> & msgs, bool add_generation_prompt);

std::string render_chat_builtin(const std::vector<chat_msg> & msgs, bool add_generation_prompt, bool enable_thinking,
                                const std::string & tools_json = "");

} // namespace si

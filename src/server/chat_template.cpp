#include "log.h"

// GGUF chat template rendering, delegated to the vendored minja library
// (third_party/minja, MIT): a full Jinja engine, the same one llama.cpp uses.
// We feed it the tokenizer.chat_template source, the conversation as JSON, the
// offered tools and the generation flags; on any parse/eval error the caller
// falls back to the built-in renderer (see chat.cpp).
#include "chat_template.h"

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "chat.h"
#include "json.hpp"
#include "minja/chat-template.hpp"
#include "common/env.h"

namespace si {

namespace {

// Jinja allows a trailing comma in dict/array literals; minja's expression
// parser does not (it reads the value after every comma).  Inkling-2's embedded
// template has `"type": ..., },` and would otherwise fall back to the built-in
// renderer, silently conditioning the model on a different prompt.  Strip a
// comma only when the next non-space character inside the same {{ }} / {% %}
// block is a closing brace, and never inside a quoted string.
std::string strip_raise_exception(const std::string & tmpl) {
    std::string out;
    out.reserve(tmpl.size());
    size_t i = 0;
    while (i < tmpl.size()) {
        const size_t at = tmpl.find("raise_exception", i);
        if (at == std::string::npos) {
            out.append(tmpl, i, std::string::npos);
            break;
        }
        out.append(tmpl, i, at - i);
        size_t p = at + std::string("raise_exception").size();
        while (p < tmpl.size() && (tmpl[p] == ' ' || tmpl[p] == '\t' || tmpl[p] == '\n' || tmpl[p] == '\r')) {
            p++;
        }
        if (p >= tmpl.size() || tmpl[p] != '(') {
            out += "raise_exception";
            i = at + std::string("raise_exception").size();
            continue;
        }
        int depth = 0;
        char quote = 0;
        for (; p < tmpl.size(); p++) {
            const char c = tmpl[p];
            if (quote) {
                if (c == '\\') {
                    p++;
                } else if (c == quote) {
                    quote = 0;
                }
                continue;
            }
            if (c == '\'' || c == '"') {
                quote = c;
            } else if (c == '(') {
                depth++;
            } else if (c == ')' && --depth == 0) {
                p++;
                break;
            }
        }
        out += "\"\""; // the error branch renders nothing for the valid inputs we feed
        i = p;
    }
    return out;
}

std::string strip_trailing_commas(const std::string & tmpl) {
    std::string out;
    out.reserve(tmpl.size());
    size_t i = 0;
    while (i < tmpl.size()) {
        const size_t open = tmpl.find_first_of("{%", i);
        const size_t brace = tmpl.find("{{", i);
        size_t tag = std::min(open == std::string::npos ? tmpl.size() : open,
                              brace == std::string::npos ? tmpl.size() : brace);
        if (tag >= tmpl.size()) {
            out.append(tmpl, i, std::string::npos);
            break;
        }
        out.append(tmpl, i, tag - i);
        const bool is_expr = tmpl[tag] == '{' && tag + 1 < tmpl.size() && tmpl[tag + 1] == '{';
        const size_t close = tmpl.find(is_expr ? "}}" : "%}", tag + 2);
        if (close == std::string::npos) {
            out.append(tmpl, tag, std::string::npos);
            break;
        }
        std::string body = tmpl.substr(tag, close + 2 - tag);
        std::string clean;
        clean.reserve(body.size());
        char quote = 0;
        for (size_t k = 0; k < body.size(); k++) {
            const char c = body[k];
            if (quote) {
                clean += c;
                if (c == '\\' && k + 1 < body.size()) {
                    clean += body[++k];
                } else if (c == quote) {
                    quote = 0;
                }
                continue;
            }
            if (c == '\'' || c == '"') {
                quote = c;
                clean += c;
                continue;
            }
            if (c == ',') {
                size_t j = k + 1;
                while (j < body.size() && (body[j] == ' ' || body[j] == '\t' || body[j] == '\n' || body[j] == '\r')) {
                    j++;
                }
                if (j < body.size() && (body[j] == '}' || body[j] == ']')) {
                    continue; // drop the trailing comma
                }
            }
            clean += c;
        }
        out += clean;
        i = close + 2;
    }
    return out;
}

} // namespace

bool render_chat_template(const std::string & tmpl, const std::vector<chat_msg> & msgs, bool add_generation_prompt,
                          std::optional<bool> enable_thinking, std::string & out, const std::string & tools_json) {
    if (tmpl.empty()) {
        return false;
    }
    static const bool dbg = si::env::flag("PF_CHAT_TMPL_DEBUG");
    try {
        // The sanitizers exist for Inkling-2's embedded template (minja cannot
        // run its dict-literal trailing commas or macro-scoped raise_exception).
        // Leave every other template byte-identical.
        const bool ink_tmpl = tmpl.find("<|message_user|>") != std::string::npos;
        const std::string safe_tmpl =
            ink_tmpl ? strip_trailing_commas(strip_raise_exception(tmpl)) : tmpl;
        minja::chat_template ct(safe_tmpl, /*bos_token=*/"", /*eos_token=*/"");

        nlohmann::ordered_json messages = nlohmann::ordered_json::array();
        for (const chat_msg & m : msgs) {
            nlohmann::ordered_json jm = nlohmann::ordered_json::object();
            jm["role"] = m.role;
            if (m.parts.empty()) {
                jm["content"] = m.content;
            } else {
                auto content = nlohmann::ordered_json::array();
                for (const chat_part & p : m.parts) {
                    switch (p.kind) {
                    case chat_part_kind::IMAGE: content.push_back({{"type", "image"}}); break;
                    case chat_part_kind::VIDEO: content.push_back({{"type", "video"}}); break;
                    case chat_part_kind::AUDIO: content.push_back({{"type", "input_audio"}}); break;
                    default: content.push_back({{"type", "text"}, {"text", p.text}}); break;
                    }
                }
                jm["content"] = std::move(content);
            }
            if (!m.reasoning_content.empty()) {
                jm["reasoning_content"] = m.reasoning_content;
            }
            if (!m.tool_calls.empty()) {
                auto calls = nlohmann::ordered_json::array();
                for (const chat_tool_call & tc : m.tool_calls) {
                    nlohmann::ordered_json args = nlohmann::ordered_json::object();
                    if (!tc.arguments.empty()) {
                        try {
                            args = nlohmann::ordered_json::parse(tc.arguments);
                        } catch (...) {
                            args = tc.arguments; // template tolerates a raw string
                        }
                    }
                    nlohmann::ordered_json call = {
                        {"id", tc.id},
                        {"type", "function"},
                        {"function", {{"name", tc.name}, {"arguments", std::move(args)}}},
                    };
                    calls.push_back(std::move(call));
                }
                jm["tool_calls"] = std::move(calls);
            }
            if (!m.tool_call_id.empty()) {
                jm["tool_call_id"] = m.tool_call_id;
            }
            if (!m.name.empty()) {
                jm["name"] = m.name;
            }
            messages.push_back(std::move(jm));
        }

        minja::chat_template_inputs inputs;
        inputs.messages = std::move(messages);
        inputs.tools = nlohmann::ordered_json::array();
        if (!tools_json.empty()) {
            try {
                nlohmann::ordered_json parsed = nlohmann::ordered_json::parse(tools_json);
                if (parsed.is_array()) {
                    inputs.tools = std::move(parsed);
                }
            } catch (const std::exception & ex) {
                if (dbg) {
                    si::logf("[chat_template] bad tools json: %s\n", ex.what());
                }
            }
        }
        inputs.add_generation_prompt = add_generation_prompt;
        inputs.extra_context = nlohmann::ordered_json::object();
        if (enable_thinking.has_value()) {
            inputs.extra_context["enable_thinking"] = *enable_thinking;
        }
        // Inkling-2's template reads `reasoning_effort` and defaults it to 0.9
        // itself, but minja cannot call the template's `raise_exception` helper
        // from inside a macro; supplying the default as a number avoids that
        // path and matches llama.cpp's default thinking effort.
        if (tmpl.find("reasoning_effort") != std::string::npos && !inputs.extra_context.contains("reasoning_effort")) {
            inputs.extra_context["reasoning_effort"] = "high";
        }

        out = ct.apply(inputs);
        return true;
    } catch (const std::exception & ex) {
        if (dbg) {
            si::logf("[chat_template] %s\n", ex.what());
        }
        return false;
    }
}

} // namespace si

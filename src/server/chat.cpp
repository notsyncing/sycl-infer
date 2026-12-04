#include "chat.h"
#include "chat_util.h"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "chat_template.h"
#include "json.hpp"

namespace si {

std::string render_chat(const std::string & tmpl, const std::vector<chat_msg> & msgs, bool add_generation_prompt,
                        std::optional<bool> enable_thinking, const std::string & tools_json) {
    // The DeepSeek-V4.1 template uses Jinja features (namespace(), macro
    // recursion, content_blocks) that minja does not implement.  Detect it
    // before attempting minja: a failed render prints a large diagnostic dump
    // on every request, and a ChatML fallback would give the model a prompt it
    // was never trained on.  The structural renderer is the right path.
    const bool deepseek = tmpl.find("｜DSML｜") != std::string::npos
                          || tmpl.find("<｜deepseek_image｜>") != std::string::npos
                          || tmpl.find("<｜User｜>") != std::string::npos;
    if (deepseek) {
        return render_chat_deepseek(msgs, add_generation_prompt, enable_thinking.value_or(false));
    }
    if (tmpl.find("<|message_user|>") != std::string::npos) {
        return render_chat_inkling(msgs, add_generation_prompt);
    }
    std::string out;
    if (render_chat_template(tmpl, msgs, add_generation_prompt, enable_thinking, out, tools_json)) {
        return out;
    }
    return render_chat_builtin(msgs, add_generation_prompt, enable_thinking.value_or(false), tools_json);
}


// Inkling-2-Mini's structural renderer.  It mirrors the embedded template:
// a default "Thinking effort level: 0.9" system turn before the first
// non-system message, `<|content_...|>` blocks, and the image pair
// `<|content_image|><|unused_200054|>` whose second token is the mm pad row.
std::string render_chat_inkling(const std::vector<chat_msg> & msgs, bool add_generation_prompt) {
    (void)add_generation_prompt; // the template has no generation-prompt branch
    std::string out;
    bool effort = false;
    auto emit_effort = [&] {
        out += "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>";
        effort = true;
    };
    auto role_tok = [](const std::string & r) -> std::string {
        if (r == "user") return "<|message_user|>";
        if (r == "assistant") return "<|message_model|>";
        if (r == "system") return "<|message_system|>";
        if (r == "tool") return "<|message_tool|>";
        return "<|message_user|>";
    };
    for (const chat_msg & m : msgs) {
        if (!effort && m.role != "system") {
            emit_effort();
        }
        std::string rtok = role_tok(m.role);
        if ((m.role == "assistant" || m.role == "tool") && !m.name.empty()) {
            rtok += m.name;
        }
        if (m.role == "assistant" && !m.reasoning_content.empty()) {
            out += rtok + "<|content_thinking|>" + m.reasoning_content + "<|end_message|>";
        }
        const bool has_struct = m.role == "assistant" && (!m.tool_calls.empty() || !m.reasoning_content.empty());
        if (!m.parts.empty()) {
            for (const chat_part & p : m.parts) {
                if (p.kind == chat_part_kind::IMAGE) {
                    out += rtok + "<|content_image|><|unused_200054|><|end_message|>";
                } else if (p.kind == chat_part_kind::TEXT || p.kind == chat_part_kind::AUDIO) {
                    out += rtok + "<|content_text|>" + p.text + "<|end_message|>";
                }
            }
        } else if (!m.content.empty() || !has_struct) {
            out += rtok + "<|content_text|>" + m.content + "<|end_message|>";
        }
        for (const chat_tool_call & tc : m.tool_calls) {
            std::string args = "{}";
            try {
                nlohmann::ordered_json a = nlohmann::ordered_json::parse(tc.arguments);
                if (!a.is_object()) {
                    a = nlohmann::ordered_json::object();
                }
                nlohmann::ordered_json sorted = nlohmann::ordered_json::object();
                for (auto it = a.begin(); it != a.end(); ++it) {
                    sorted[it.key()] = it.value();
                }
                nlohmann::ordered_json spec;
                spec["name"] = tc.name;
                spec["args"] = sorted;
                args = spec.dump();
            } catch (...) {
            }
            out += "<|message_model|>" + tc.name + "<|content_invoke_tool_json|>" + args + "<|end_message|>";
        }
        if (m.role == "assistant") {
            out += "<|content_model_end_sampling|>";
        }
    }
    if (!effort) {
        emit_effort();
    }
    return out;
}

bool prompt_opens_thinking(const std::string & prompt) {
    // ChatML: the reply header is the last `<|im_start|>assistant`; a thinking
    // template writes `<think>\n` after it, a non-thinking one writes the
    // closed empty block (`<think>\n\n</think>\n\n`).
    size_t p = prompt.rfind("<|im_start|>assistant");
    if (p != std::string::npos) {
        const size_t nl = prompt.find('\n', p);
        if (nl == std::string::npos) {
            return false;
        }
        const std::string tail = prompt.substr(nl + 1);
        return tail.find("<think>") != std::string::npos && tail.find("</think>") == std::string::npos;
    }
    // DeepSeek-V4.1: `<|Assistant|>` followed by `<think>` in thinking mode.
    p = prompt.rfind("<|Assistant|>");
    if (p != std::string::npos) {
        const std::string tail = prompt.substr(p);
        return tail.find("<think>") != std::string::npos && tail.find("</think>") == std::string::npos;
    }
    return false;
}

// Built-in fallback description of the tools (mirrors the Qwen3.5 template's
// `# Tools` system block so the model sees the same call syntax).
static std::string builtin_tools_block(const std::string & tools_json) {
    if (tools_json.empty() || tools_json == "[]") {
        return {};
    }
    return "\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n" + tools_json
           + "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
             "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
             "</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: "
             "an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
             "- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in "
             "natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer "
             "the question like normal with your current knowledge and do not tell the user about function calls\n"
             "</IMPORTANT>";
}

// Render one assistant tool call in the Qwen XML form the parser understands.
static std::string builtin_tool_call_xml(const chat_tool_call & tc) {
    std::string s = "<tool_call>\n<function=" + tc.name + ">\n";
    try {
        nlohmann::ordered_json args = nlohmann::ordered_json::parse(tc.arguments);
        if (args.is_object()) {
            for (auto it = args.begin(); it != args.end(); ++it) {
                s += "<parameter=" + it.key() + ">\n";
                if (it.value().is_string()) {
                    s += it.value().get<std::string>();
                } else {
                    s += it.value().dump();
                }
                s += "\n</parameter>\n";
            }
        }
    } catch (...) {
    }
    s += "</function>\n</tool_call>";
    return s;
}

// DeepSeek-V4.1's structural renderer.  The GGUF template is far beyond what
// minja supports, but the text form is small: a <|System|> turn (with the
// reasoning-effort preamble in thinking mode), <|User|>/<|Assistant|> turns,
// `<|deepseek_image|>` for an image part, and `<think>` opening the assistant's
// reasoning.  Tool results are folded into a user turn as the reference does.
std::string render_chat_deepseek(const std::vector<chat_msg> & msgs, bool add_generation_prompt, bool enable_thinking) {
    // The GGUF template's transition token is emitted *after* a user/tool
    // message, before the assistant: `<|Assistant|>` + (`<think>` in thinking
    // mode, `</think>` in chat mode).  A bare `<|Assistant|>` leaves chat-mode
    // image prompts with an unclosed think block, and the model answers EOS.
    // Assistant history is `content + <|end_of_sentence|>`; historical
    // reasoning is dropped (the template's default drop_thinking=true).
    const char * SYS = "<｜System｜>";
    const char * USR = "<｜User｜>";
    const char * ASST = "<｜Assistant｜>";
    const char * IMG = "<｜deepseek_image｜>";
    const char * EOS = "<｜end▁of▁sentence｜>";
    const std::string effort =
        "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
    auto content_of = [&](const chat_msg & m) {
        if (m.parts.empty()) {
            return m.content;
        }
        std::string s;
        bool first = true;
        for (const chat_part & p : m.parts) {
            if (!first) {
                s += "\n\n";
            }
            first = false;
            if (p.kind == chat_part_kind::IMAGE) {
                s += IMG;
            } else {
                s += p.text;
            }
        }
        return s;
    };
    int last_user = -1;
    for (int i = 0; i < (int)msgs.size(); i++) {
        if (msgs[i].role == "user") {
            last_user = i;
        }
    }
    std::string out;
    for (int i = 0; i < (int)msgs.size(); i++) {
        const chat_msg & m = msgs[i];
        const bool first = i == 0;
        if (m.role == "system") {
            out += SYS;
            if (enable_thinking) {
                out += effort;
            }
            out += content_of(m);
        } else if (m.role == "user") {
            if (first && enable_thinking) {
                out += SYS;
                out += effort;
            }
            out += USR;
            out += content_of(m);
        } else if (m.role == "tool") {
            if (first && enable_thinking) {
                out += SYS;
                out += effort;
            }
            out += USR;
            out += "<tool_result>";
            out += m.content;
            out += "</tool_result>";
        } else if (m.role == "assistant") {
            // Historical reasoning is dropped; a future assistant turn (after
            // the last user) carries its reasoning before the closing tag.
            if (enable_thinking && i > last_user && !m.reasoning_content.empty()) {
                out += m.reasoning_content;
                out += "</think>";
            }
            out += content_of(m);
            out += EOS;
        }
        const bool next_asst = i + 1 < (int)msgs.size() && msgs[i + 1].role == "assistant";
        if ((m.role == "user" || m.role == "tool")
            && (next_asst || (i + 1 == (int)msgs.size() && add_generation_prompt))) {
            out += ASST;
            if (enable_thinking && i == last_user) {
                out += "<think>";
            } else {
                out += "</think>";
            }
        }
    }
    return out;
}


std::string render_chat_builtin(const std::vector<chat_msg> & msgs, bool add_generation_prompt, bool enable_thinking,
                                const std::string & tools_json) {
    std::string out;
    if (msgs.empty()) {
        return out;
    }

    const std::string tools_block = builtin_tools_block(tools_json);

    // structured content: interleave text with the vision placeholder
    auto content_of = [](const chat_msg & m) {
        if (m.parts.empty()) {
            return m.content;
        }
        std::string s;
        for (const chat_part & p : m.parts) {
            switch (p.kind) {
            case chat_part_kind::IMAGE: s += "<|vision_start|><|image_pad|><|vision_end|>"; break;
            case chat_part_kind::VIDEO: s += "<|vision_start|><|video_pad|><|vision_end|>"; break;
            case chat_part_kind::AUDIO: s += "<|audio_start|><|audio_pad|><|audio_end|>"; break;
            default: s += p.text; break;
            }
        }
        return s;
    };

    // find last query index (last user message)
    int last_query = -1;
    for (int i = (int)msgs.size() - 1; i >= 0; i--) {
        if (msgs[i].role == "user") {
            last_query = i;
            break;
        }
    }

    size_t start = 0;
    if (msgs[0].role == "system") {
        const std::string c = trim_spaces(content_of(msgs[0]));
        out += "<|im_start|>system\n" + c + tools_block + "<|im_end|>\n";
        start = 1;
    } else if (!tools_block.empty()) {
        out += "<|im_start|>system" + tools_block + "<|im_end|>\n";
    }

    for (size_t i = start; i < msgs.size(); i++) {
        const chat_msg & msg = msgs[i];
        const std::string mcontent = content_of(msg);
        if (msg.role == "user") {
            out += "<|im_start|>user\n" + mcontent + "<|im_end|>\n";
        } else if (msg.role == "assistant") {
            std::string content = mcontent;
            std::string reasoning = msg.reasoning_content;
            bool has_reasoning = !reasoning.empty();
            if (!has_reasoning) {
                const size_t close_pos = content.rfind("</think>");
                if (close_pos != std::string::npos) {
                    std::string before = content.substr(0, close_pos);
                    const size_t open_pos = before.rfind("<think>");
                    if (open_pos != std::string::npos) {
                        reasoning = lstrip_newlines(rstrip_newlines(before.substr(open_pos + 7)));
                        content = lstrip_newlines(content.substr(close_pos + 8));
                        has_reasoning = true;
                    }
                }
            }
            out += "<|im_start|>assistant\n";
            if (has_reasoning && (int)i > last_query) {
                out += "<think>\n" + trim_spaces(reasoning) + "\n</think>\n\n" + content;
            } else {
                out += content;
            }
            bool first_call = true;
            for (const chat_tool_call & tc : msg.tool_calls) {
                if (first_call && trim_spaces(content).empty()) {
                    out += builtin_tool_call_xml(tc);
                } else {
                    out += "\n\n" + builtin_tool_call_xml(tc);
                }
                first_call = false;
            }
            out += "<|im_end|>\n";
        } else if (msg.role == "tool") {
            out += "<|im_start|>user\n<tool_response>\n" + msg.content + "\n</tool_response><|im_end|>\n";
        }
    }

    if (add_generation_prompt) {
        out += "<|im_start|>assistant\n";
        if (enable_thinking) {
            out += "<think>\n";
        } else {
            out += "<think>\n\n</think>\n\n";
        }
    }
    return out;
}

} // namespace si

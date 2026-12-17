// Port of llama.cpp's tools/server/server-decision.cpp plus the decision paths
// of tools/server/server-context.cpp (send_decision, the batch layout rules and
// the /v1/systemone handler). See decision.h for scope.
//
// Ported at bca9a7498. Functions that are upstream's carry its name in a
// trailing comment so a bump can diff them one by one; everything below the
// "evaluation" banner replaces server slots and is ours.

#include "decision.h"
#include "input_tokenize.h"

#include "chat-auto-parser.h"
#include "chat.h"
#include "common.h"
#include "json.h"

// Staging API, not part of include/llama.h: common_batch applies the spans
// and attention scopes; llama_get_embeddings_pool_span reads each option.
#include "../../vendor/llama.cpp/src/llama-ext.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <vector>

using json = common_json;

namespace llama_cpp_ex::decision {

namespace {

// The values double as laya's output column (upstream: task.decision.column =
// question.type), so they must stay 0, 1, 2 in this order.
enum question_type {
    QUESTION_CHOICE,
    QUESTION_SCORE,
    QUESTION_NOUL,
    QUESTION_NUMBER, // lfm3-d1: an estimate on a grid of values
    QUESTION_BOX,    // lfm3-d1: where something is in the picture (rejected: no libmtmd)
    QUESTION_BOXES,  // lfm3-d1: every instance in the picture (rejected: no libmtmd)
};

struct decision_option {
    std::string key;
    json description; // null if not provided
};

struct decision_question {
    std::string id;
    question_type type;
    json instructions;
    std::vector<decision_option> options; // in the order of the model outputs

    // lfm3-d1
    bool   multiple = false;   // choice: each option is its own yes or no
    double low      = 0.0;     // number: the range of the grid
    double high     = 0.0;
    size_t n_values = 0;       // number: the size of the grid
    json   unit     = nullptr; // number: null or text
    size_t n_blocks = 0;       // boxes: the most instances read
};

// lfm3-d1: the request options of d1 api.py
struct decision_params {
    std::string score_readout = "median"; // a score answer: "mean", "median" or "argmax" level
    double      abstain_below = 0.0;      // a choice picks its "I don't know" option if the best other one is below this share, 0 = off
    size_t      set_size      = 0;        // questions read in one pass, 0 = the model's
};

// One prompt and where to read its outputs. Mirrors server_task::decision plus
// the task's tokens.
struct decision_task {
    llama_tokens tokens;

    std::vector<llama_token> labels;       // logits of these tokens, at the last prompt token
    std::vector<int32_t>     label_groups; // if set, number of labels per output, the output is their max
    std::vector<int32_t>     label_pos;    // if set, prompt position of each output, else the last token
    std::vector<int32_t>     markers;      // embeddings[column] at these prompt positions
    int32_t                  column  = 0;
    // if set, embeddings is [q | k], and the output is instead the scaled dot product of q[pointer] and k[marker]
    int32_t                  pointer = -1;

    // joint head: span ID of each token (0 if unmarked), type of span k at index k - 1
    std::vector<int32_t>              span;
    std::vector<llama_pool_span_type> span_types;

    // packed questions: 0 for the shared state, k > 0 for question k
    std::vector<int32_t> attn_scope;

    // first prompt position that is read, -1 if none
    int32_t pos_first() const {
        int32_t pos = pointer;
        for (const int32_t marker : markers) {
            pos = pos < 0 ? marker : std::min(pos, marker);
        }
        for (size_t i = 0; i < span.size(); i++) {
            if (span[i] != 0) {
                return pos < 0 ? (int32_t) i : std::min(pos, (int32_t) i);
            }
        }
        return pos;
    }
};

const char * question_type_name(question_type type) { // decision_question_type_name
    switch (type) {
        case QUESTION_CHOICE: return "choice";
        case QUESTION_SCORE:  return "score";
        case QUESTION_NOUL:   return "noul";
        case QUESTION_NUMBER: return "number";
        case QUESTION_BOX:    return "box";
        case QUESTION_BOXES:  return "boxes";
    }
    return "";
}

// lev reads noul from a rating scale: 0 = certainly no, 8 = certainly yes
const size_t DECISION_LEV_N_RATINGS = 9;

// h2o-lightning follows serve_config.json and h2o_lightning_shim.py of the model repo
// a longer state keeps its head and its tail
const size_t DECISION_H2O_MAX_STATE_TOKENS = 32000;

// the recursive functions of this file walk request JSON, a deeper value would overflow the stack
// (unreachable through the NIF, which refuses a request nested deeper than 64 levels before parsing it)
const int RECURSIVE_LIMIT = 128;

// lfm3-d1 prompt
const std::string D1_HEAD      = "<|startoftext|><|im_start|>user\n";
const std::string D1_HEADER    = "QUESTION:\n";
const std::string D1_ASSISTANT = "<|im_end|>\n<|im_start|>assistant\n";

// lfm3-d1: a number question has at most this many values (d1 prompt.py Estimate)
const size_t D1_MAX_VALUES = 128;
// lfm3-d1: a boxes question reads this many instances at most (d1 box.py INSTANCES, prompt 1)
const size_t D1_BOX_INSTANCES = 16;
// lfm3-d1: the calibration tables of the typed answers (d1 calibration.json)
const char * const D1_CALIBRATION_TABLES[] = {
    "found:text", "found:number", "found:date", "found:box", "box", "estimate", "multiple", "found:boxes", "boxes"
};

// python bool() of a JSON value
bool is_truthy(const json & val) { // decision_is_truthy
    return !(val.is_null() || (val.is_boolean() && !val.get<bool>()) || (val.is_number() && val.get<double>() == 0.0) ||
        (val.is_string() && val.get<std::string>().empty()) || ((val.is_array() || val.is_object()) && val.empty()));
}

// lfm3-d1: the questions read at their own slots, with their own answer
bool is_typed(const decision_question & question) { // decision_is_typed
    return question.multiple || question.type == QUESTION_NUMBER || question.type == QUESTION_BOX || question.type == QUESTION_BOXES;
}

// lfm3-d1: the values of a number question, d1 grid.py
std::vector<double> decision_grid(const decision_question & question) { // decision_grid
    const double step = (question.high - question.low) / (question.n_values - 1);
    std::vector<double> values;
    for (size_t i = 0; i + 1 < question.n_values; i++) {
        values.push_back(question.low + i * step);
    }
    values.push_back(question.high);
    return values;
}

// lfm3-d1: the codes a number is read with if its values are not number tokens (d1 prompt.py grid_question)
decision_question grid_question(const decision_question & question) { // decision_grid_question
    decision_question out;
    // a score up to 10 values, else a choice
    out.type = question.n_values <= 10 ? QUESTION_SCORE : QUESTION_CHOICE;
    for (size_t i = 0; i < question.n_values; i++) {
        out.options.push_back({std::to_string(i), json()});
    }
    return out;
}

decision_question yes_no() { // decision_yes_no
    decision_question out;
    out.type    = QUESTION_NOUL;
    out.options = {{"true", json()}, {"false", json()}};
    return out;
}

// python math.isclose(a, b, abs_tol=abs_tol)
bool is_close(double a, double b, double abs_tol) { // decision_is_close
    return std::fabs(a - b) <= std::max(1e-9 * std::max(std::fabs(a), std::fabs(b)), abs_tol);
}

// lfm3-d1: a box is read in the one picture of the prompt (d1 runner.py).
// This build has no libmtmd, so n_images is always 0.
void check_box_media(const std::vector<decision_question> & questions) { // decision_check_box_media
    const bool has_box = std::any_of(questions.begin(), questions.end(), [](const decision_question & q) {
        return q.type == QUESTION_BOX || q.type == QUESTION_BOXES;
    });
    if (has_box) {
        throw std::invalid_argument("a box or boxes question reads exactly one picture, this request has 0");
    }
}

// lfm3-d1: the number of prompt positions a question is read at
size_t n_positions(const decision_question & question) { // decision_n_positions
    switch (question.type) {
        case QUESTION_BOX:   return 5;
        case QUESTION_BOXES: return 5 * question.n_blocks;
        default:             return question.multiple ? question.options.size() : 1;
    }
}

// lfm3-d1: number of tokens of the state, then of each question in order, from the tasks of fill_task_set()
std::vector<size_t> decision_set_tokens(const std::vector<decision_task> & tasks) { // server_decision_set_tokens
    std::vector<size_t> n_tokens = { 0 };
    for (const auto & task : tasks) {
        size_t n_state = 0;
        int32_t last = 0;
        for (const int32_t scope : task.attn_scope) {
            if (scope == 0) {
                n_state++;
                continue;
            }
            if (scope != last) {
                n_tokens.push_back(0);
                last = scope;
            }
            n_tokens.back()++;
        }
        n_tokens[0] = n_state;
    }
    return n_tokens;
}

// lfm3-d1: value through increasing knots, linear between them, flat past the ends (d1 calibration.py)
double decision_through(const std::vector<std::pair<double, double>> & knots, double value) { // decision_through
    if (knots.empty()) {
        return value;
    }
    const size_t i = std::lower_bound(knots.begin(), knots.end(), value, [](const auto & knot, double v) { return knot.first < v; }) - knots.begin();
    if (i == 0) {
        return knots.front().second;
    }
    if (i == knots.size()) {
        return knots.back().second;
    }
    const auto & [a, pa] = knots[i - 1];
    const auto & [b, pb] = knots[i];
    return pa + (value - a) * (pb - pa) / (b - a);
}

std::vector<double> decision_softmax(const float * scores, size_t n) { // decision_softmax
    const double s_max = *std::max_element(scores, scores + n);
    std::vector<double> probs(n);
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        probs[i] = std::exp((double) scores[i] - s_max);
        sum += probs[i];
    }
    for (double & p : probs) {
        p /= sum;
    }
    return probs;
}

std::invalid_argument too_deep() {
    return std::invalid_argument("JSON is nested more than " + std::to_string(RECURSIVE_LIMIT) + " levels deep");
}

std::string meta_str(const llama_model * model, const std::string & key) { // decision_meta_str
    char buf[256];
    const int32_t n = llama_model_meta_val_str(model, key.c_str(), buf, sizeof(buf));
    return n < 0 ? "" : std::string(buf);
}

// server-common's json_value(body, key, std::string()): the default when the
// key is missing, null, or not a string.
std::string json_string(const json & body, const std::string & key) {
    if (body.contains(key) && body.at(key).is_string()) {
        return body.at(key).get<std::string>();
    }
    return std::string();
}

// replace text in all strings of a JSON value
json replace_text(const json & val, const std::string & search, const std::string & replace, int depth = 0) { // decision_replace_text
    if (depth >= RECURSIVE_LIMIT) {
        throw too_deep();
    }
    if (val.is_string()) {
        std::string str = val.get<std::string>();
        string_replace_all(str, search, replace);
        return str;
    }
    if (val.is_array()) {
        json out = json::array();
        for (const auto & item : val) {
            out.push_back(replace_text(item, search, replace, depth + 1));
        }
        return out;
    }
    if (val.is_object()) {
        json out = json::object();
        for (const auto & [key, item] : val.items()) {
            out[key] = replace_text(item, search, replace, depth + 1);
        }
        return out;
    }
    return val;
}

// sort the keys of all objects of a JSON value
json sort_keys(const json & val, int depth = 0) { // decision_sort_keys
    if (depth >= RECURSIVE_LIMIT) {
        throw too_deep();
    }
    if (val.is_array()) {
        json out = json::array();
        for (const auto & item : val) {
            out.push_back(sort_keys(item, depth + 1));
        }
        return out;
    }
    if (val.is_object()) {
        std::map<std::string, json> sorted;
        for (const auto & [key, item] : val.items()) {
            sorted[key] = sort_keys(item, depth + 1);
        }
        json out = json::object();
        for (const auto & [key, item] : sorted) {
            out[key] = item;
        }
        return out;
    }
    return val;
}

// kev flattens a JSON value into text, the keys of an object are kept as labels (kev/api.py: render)
std::string kev_render(const json & val, int indent = 0, int depth = 0) { // decision_kev_render
    if (depth >= RECURSIVE_LIMIT) {
        throw too_deep();
    }
    const std::string pad(2 * indent, ' ');
    if (val.is_null()) {
        return "";
    }
    if (val.is_string()) {
        return val.get<std::string>();
    }
    if (val.is_boolean()) {
        return val.get<bool>() ? "True" : "False";
    }
    if (val.is_array()) {
        std::string out;
        for (const auto & item : val) {
            const std::string text = kev_render(item, indent + 1, depth + 1);
            out += (out.empty() ? "" : "\n") + pad + "- " + text.substr(std::min(text.size(), text.find_first_not_of(" \t\n\r")));
        }
        return out;
    }
    if (val.is_object()) {
        std::string out;
        for (const auto & [key, item] : val.items()) {
            const bool is_nested = item.is_object() || item.is_array();
            out += (out.empty() ? "" : "\n") + pad + key + (is_nested ? ":\n" : ": ") + kev_render(item, is_nested ? indent + 1 : 0, depth + 1);
        }
        return out;
    }
    return val.dump();
}

// same result as std::regex_replace with <\|([A-Za-z0-9_]+)\|>
// std::regex is not used: libstdc++ recurses for each char, a long input overflows the stack
std::string escape_special_tokens(const std::string & text) { // server_decision_escape_special_tokens
    const auto is_name = [](char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
    };
    std::string out;
    size_t n_done = 0; // the chars of text that are in out
    for (size_t i = text.find("<|"); i != std::string::npos; i = text.find("<|", std::max(i + 1, n_done))) {
        size_t j = i + 2;
        while (j < text.size() && is_name(text[j])) {
            j++;
        }
        if (j > i + 2 && text.compare(j, 2, "|>") == 0) {
            out.append(text, n_done, i - n_done);
            out += "<\xC2\xA6";
            out.append(text, i + 2, j - i - 2);
            out += "\xC2\xA6>";
            n_done = j + 2;
        }
    }
    if (n_done == 0) {
        return text;
    }
    out.append(text, n_done, std::string::npos);
    return out;
}

// kev text input: special tokens written in the text must not be parsed as such
std::string kev_text(const json & val) { // decision_kev_text
    return escape_special_tokens(kev_render(val));
}

// lfm2-d1-omni, lfm3-d1: special tokens written in the input must not be parsed as such, in keys too
template <typename F>
json escape_json(const json & val, const F & escape, int depth = 0) { // decision_escape
    if (depth >= RECURSIVE_LIMIT) {
        throw too_deep();
    }
    if (val.is_string()) {
        return escape(val.get<std::string>());
    }
    if (val.is_array()) {
        json out = json::array();
        for (const auto & item : val) {
            out.push_back(escape_json(item, escape, depth + 1));
        }
        return out;
    }
    if (val.is_object()) {
        json out = json::object();
        for (const auto & [key, item] : val.items()) {
            out[escape(key)] = escape_json(item, escape, depth + 1);
        }
        return out;
    }
    return val;
}

// lfm3-d1-omni: a spoken question, its instructions are an input_audio part
bool is_spoken(const json & instructions) { // decision_is_spoken
    return instructions.is_object() && json_string(instructions, "type") == "input_audio";
}

//
// h2o-lightning: the texts are rendered the way the reference shim renders them with Python (json.dumps, str.lstrip)
//

// one code point of UTF-8 text at s[i], i moves past it; an invalid byte is read as is
uint32_t utf8_next(const std::string & s, size_t & i) { // decision_utf8_next
    const unsigned char c = s[i];
    size_t n = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xe ? 3 : (c >> 3) == 0x1e ? 4 : 1;
    if (i + n > s.size()) {
        n = 1;
    }
    uint32_t cp = n == 1 ? c : n == 2 ? (c & 0x1f) : n == 3 ? (c & 0x0f) : (c & 0x07);
    for (size_t k = 1; k < n; k++) {
        cp = (cp << 6) | (s[i + k] & 0x3f);
    }
    i += n;
    return cp;
}

// str.isspace() of Python
bool py_isspace(uint32_t cp) { // decision_py_isspace
    return (cp >= 0x09 && cp <= 0x0d) || (cp >= 0x1c && cp <= 0x20) || cp == 0x85 || cp == 0xa0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200a) || cp == 0x2028 || cp == 0x2029 || cp == 0x202f || cp == 0x205f || cp == 0x3000;
}

std::string py_rstrip(const std::string & s) { // decision_py_rstrip
    size_t end = 0;
    for (size_t i = 0; i < s.size();) {
        if (!py_isspace(utf8_next(s, i))) {
            end = i;
        }
    }
    return s.substr(0, end);
}

std::string py_lstrip(const std::string & s) { // decision_py_lstrip
    size_t i = 0;
    while (i < s.size()) {
        size_t next = i;
        if (!py_isspace(utf8_next(s, next))) {
            break;
        }
        i = next;
    }
    return s.substr(i);
}

// a code point as JSON escapes, a surrogate pair above the BMP
std::string py_escape_cp(uint32_t cp) { // decision_py_escape_cp
    if (cp < 0x10000) {
        return string_format("\\u%04x", cp);
    }
    cp -= 0x10000;
    return string_format("\\u%04x\\u%04x", 0xd800 + (cp >> 10), 0xdc00 + (cp & 0x3ff));
}

// repr() of a Python float: the shortest digits that read back the same, in exponent form below 1e-4 and from 1e16
std::string py_float(double v) { // decision_py_float
    char buf[64];
    // the fewest digits that read back the same
    for (int prec = 0; prec < 17; prec++) {
        snprintf(buf, sizeof(buf), "%.*e", prec, v);
        if (std::strtod(buf, nullptr) == v) {
            break;
        }
    }
    const std::string sci(buf); // for example "-1.25e+03"
    const size_t pos_e = sci.find('e');
    const int    exp   = std::atoi(sci.c_str() + pos_e + 1);
    std::string sign;
    std::string digits;
    for (size_t i = 0; i < pos_e; i++) {
        if (sci[i] == '-') {
            sign = "-";
        } else if (sci[i] != '.') {
            digits += sci[i];
        }
    }
    const int n = (int) digits.size();
    if (exp < -4 || exp >= 16) {
        return sign + digits.substr(0, 1) + (n > 1 ? "." + digits.substr(1) : "") + string_format("e%c%02d", exp < 0 ? '-' : '+', std::abs(exp));
    }
    if (exp >= n - 1) {
        return sign + digits + std::string(exp - (n - 1), '0') + ".0";
    }
    if (exp >= 0) {
        return sign + digits.substr(0, exp + 1) + "." + digits.substr(exp + 1);
    }
    return sign + "0." + std::string(-exp - 1, '0') + digits;
}

void py_str(std::string & out, const std::string & s, bool ensure_ascii) { // decision_py_str
    out += '"';
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = s[i];
        switch (c) {
            case '"':  out += "\\\""; i++; continue;
            case '\\': out += "\\\\"; i++; continue;
            case '\b': out += "\\b";  i++; continue;
            case '\f': out += "\\f";  i++; continue;
            case '\n': out += "\\n";  i++; continue;
            case '\r': out += "\\r";  i++; continue;
            case '\t': out += "\\t";  i++; continue;
            default:   break;
        }
        if (c < 0x20 || (ensure_ascii && c == 0x7f)) {
            out += string_format("\\u%04x", c);
            i++;
        } else if (c < 0x80 || !ensure_ascii) {
            out += (char) c;
            i++;
        } else {
            out += py_escape_cp(utf8_next(s, i));
        }
    }
    out += '"';
}

// json.dumps() of Python: indent < 0 is no indent, keys stay in their order
void py_dump(std::string & out, const json & val, int indent, int level, const std::string & item_sep, const std::string & key_sep, bool ensure_ascii) { // decision_py_dump
    if (level >= RECURSIVE_LIMIT) {
        throw too_deep();
    }
    const auto newline = [&](int lvl) {
        return indent < 0 ? std::string() : "\n" + std::string(indent * lvl, ' ');
    };
    if (val.is_null()) {
        out += "null";
    } else if (val.is_boolean()) {
        out += val.get<bool>() ? "true" : "false";
    } else if (val.is_number_float()) {
        out += py_float(val.get<double>());
    } else if (val.is_number()) {
        out += val.dump();
    } else if (val.is_string()) {
        py_str(out, val.get<std::string>(), ensure_ascii);
    } else if (val.is_array()) {
        if (val.empty()) {
            out += "[]";
            return;
        }
        out += "[" + newline(level + 1);
        for (size_t i = 0; i < val.size(); i++) {
            if (i > 0) {
                out += item_sep + newline(level + 1);
            }
            py_dump(out, val.at(i), indent, level + 1, item_sep, key_sep, ensure_ascii);
        }
        out += newline(level) + "]";
    } else if (val.is_object()) {
        if (val.empty()) {
            out += "{}";
            return;
        }
        out += "{" + newline(level + 1);
        bool first = true;
        for (const auto & [key, item] : val.items()) {
            if (!first) {
                out += item_sep + newline(level + 1);
            }
            first = false;
            py_str(out, key, ensure_ascii);
            out += key_sep;
            py_dump(out, item, indent, level + 1, item_sep, key_sep, ensure_ascii);
        }
        out += newline(level) + "}";
    }
}

// python str.isprintable() of a code point above ASCII, for the common characters
bool py_is_printable(uint32_t cpt) { // decision_py_is_printable
    return !(cpt <= 0xA0 || cpt == 0xAD || cpt == 0x1680 || (cpt >= 0x2000 && cpt <= 0x200F) || (cpt >= 0x2028 && cpt <= 0x202F) ||
        (cpt >= 0x205F && cpt <= 0x206F) || cpt == 0x3000 || cpt == 0xFEFF || (cpt >= 0xFFF9 && cpt <= 0xFFFB) ||
        (cpt >= 0xE000 && cpt <= 0xF8FF) || cpt >= 0xF0000);
}

// python repr() of a string
std::string py_quote(const std::string & text) { // decision_py_quote
    const char quote = text.find('\'') != std::string::npos && text.find('"') == std::string::npos ? '"' : '\'';
    std::string out(1, quote);
    for (size_t i = 0; i < text.size();) {
        const size_t start = i;
        const uint32_t c = utf8_next(text, i);
        if (c == (uint32_t) quote || c == '\\') {
            out += std::string("\\") + (char) c;
        } else if (c == '\t') {
            out += "\\t";
        } else if (c == '\n') {
            out += "\\n";
        } else if (c == '\r') {
            out += "\\r";
        } else if (c < 0x20 || c == 0x7F) {
            out += string_format("\\x%02x", c);
        } else if (c < 0x7F || py_is_printable(c)) {
            out.append(text, start, i - start);
        } else {
            out += c <= 0xFF ? string_format("\\x%02x", c) : c <= 0xFFFF ? string_format("\\u%04x", c) : string_format("\\U%08x", c);
        }
    }
    return out + quote;
}

// python repr() of a JSON value
std::string py_repr(const json & val, int depth = 0) { // decision_py_repr
    if (depth >= RECURSIVE_LIMIT) {
        throw too_deep();
    }
    if (val.is_null()) {
        return "None";
    }
    if (val.is_boolean()) {
        return val.get<bool>() ? "True" : "False";
    }
    if (val.is_number_integer()) {
        return val.dump();
    }
    if (val.is_number()) {
        return py_float(val.get<double>());
    }
    if (val.is_string()) {
        return py_quote(val.get<std::string>());
    }
    std::string out;
    if (val.is_array()) {
        for (const auto & item : val) {
            out += (out.empty() ? "" : ", ") + py_repr(item, depth + 1);
        }
        return "[" + out + "]";
    }
    for (const auto & [key, item] : val.items()) {
        out += (out.empty() ? "" : ", ") + py_quote(key) + ": " + py_repr(item, depth + 1);
    }
    return "{" + out + "}";
}

// python str() of a JSON value
std::string py_text(const json & val) { // decision_py_text
    return val.is_string() ? val.get<std::string>() : py_repr(val);
}

// lfm3-d1: the option of a choice that says the answerer does not know (d1 api.py abstain_option), -1 if none
int abstain_option(const decision_question & question, std::string (*text_of)(const json &)) { // decision_abstain_option
    static const std::vector<std::string> idk_texts = { "i don't know", "i do not know", "i don't know the answer", "i do not know the answer" };
    for (size_t i = 0; i < question.options.size(); i++) {
        const json & desc = question.options[i].description;
        std::string text = py_rstrip(py_lstrip(is_truthy(desc) ? text_of(desc) : question.options[i].key));
        std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return std::tolower(c); });
        string_replace_all(text, "\xE2\x80\x99", "'");
        while (!text.empty() && (text.back() == '.' || text.back() == '!')) {
            text.pop_back();
        }
        if (std::find(idk_texts.begin(), idk_texts.end(), text) != idk_texts.end()) {
            return (int) i;
        }
    }
    return -1;
}

std::string py_dumps(const json & val, int indent, const std::string & item_sep, const std::string & key_sep, bool ensure_ascii) { // decision_py_dumps
    std::string out;
    py_dump(out, val, indent, 0, item_sep, key_sep, ensure_ascii);
    return out;
}

// confidence formulas are the ones published by TypeSafe

double confidence_choice(const std::vector<double> & probs) { // decision_confidence_choice
    if (probs.size() < 2) {
        return 1.0;
    }
    const double uniform = 1.0 / probs.size();
    const double p_max   = *std::max_element(probs.begin(), probs.end());
    return std::max(0.0, (p_max - uniform) / (1.0 - uniform));
}

double confidence_score(const std::vector<double> & probs) { // decision_confidence_score
    if (probs.size() < 2) {
        return 1.0;
    }
    const size_t n    = probs.size();
    const size_t mode = std::max_element(probs.begin(), probs.end()) - probs.begin();

    // mean distance to the mode, relative to the one of a uniform distribution around its center
    double dist         = 0.0;
    double dist_uniform = 0.0;
    for (size_t i = 0; i < n; i++) {
        dist         += probs[i] * std::fabs((double) i - (double) mode);
        dist_uniform += std::fabs((double) i - (n - 1) / 2.0) / n;
    }
    return std::max(0.0, 1.0 - dist / dist_uniform);
}

// VLLM_DECISION2, VLLM_D3: normalized entropy, as in the reference implementation
double confidence_entropy(const std::vector<double> & probs) { // decision_confidence_entropy
    if (probs.size() < 2) {
        return 1.0;
    }
    double entropy = 0.0;
    for (const double p : probs) {
        if (p > 0.0) {
            entropy -= p * std::log(p);
        }
    }
    return std::max(0.0, std::min(1.0, 1.0 - entropy / std::log((double) probs.size())));
}

bool is_payload(const json & val) { // decision_is_payload
    return val.is_string() || val.is_object() || val.is_array();
}

// given to the template: text between the pieces of the prompt, and at the start of the span of a question or of an option
const std::string CLEF_MARKER        = "<<clef:";
const std::string CLEF_SEP           = "<<clef:sep>>";
const std::string CLEF_MARK_QUESTION = "<<clef:question>>";
const std::string CLEF_MARK_OPTION   = "<<clef:option>>";

// given to the lfm2-d1-omni template: text between the pieces of the prompt, and at the start of the pieces that are cut to a token budget
const std::string D1OMNI_MARKER        = "<<d1omni:";
const std::string D1OMNI_SEP           = "<<d1omni:sep>>";
const std::string D1OMNI_MARK_STATE    = "<<d1omni:state>>";
const std::string D1OMNI_MARK_QUESTION = "<<d1omni:question>>";
const std::string D1OMNI_MARK_OPTION   = "<<d1omni:option>>";

// max_length of the model config, the converter checks it. Upstream also has
// the image and audio budgets, which only apply to media.
const size_t D1OMNI_MAX_TOKENS = 16384;

//
// caller text (ours, not upstream's: see docs/release-guide.md before porting over it)
//
// A prompt is rendered from the "systemone" template with the caller's state,
// instructions and options in it, and upstream tokenizes the result with
// special parsing: a state holding "<|im_start|>" or "<think>" produced those
// tokens instead of text, so a guard model could not see the markers it is
// asked about. Upstream breaks such text on four paths (kev, lfm2-d1-omni,
// lfm3-d1, h2o-lightning) and only for some tokens.
//
// Here the caller's text goes through llama_cpp_ex::caller_text_guard (strict:
// user-defined tokens too) before rendering, the rendered prompt gets it back as
// caller spans, and tokenize_pieces keeps every special token out of those
// spans. A request with no special-token text renders and tokenizes exactly as
// upstream.

// A rendered prompt and the spans of it that came from the caller.
struct rendered_prompt {
    std::string text;
    std::vector<std::pair<size_t, size_t>> inputs; // [begin, end), in order

    static rendered_prompt from_pieces(const std::vector<llama_cpp_ex::prompt_piece> & pieces) {
        rendered_prompt out;
        for (const auto & piece : pieces) {
            if (piece.is_input) {
                out.inputs.emplace_back(out.text.size(), out.text.size() + piece.text.size());
            }
            out.text += piece.text;
        }
        return out;
    }

    bool overlaps_input(size_t begin, size_t end) const {
        for (const auto & [a, b] : inputs) {
            if (a < end && begin < b) {
                return true;
            }
        }
        return false;
    }

    // text[begin, end) as template and caller pieces
    std::vector<llama_cpp_ex::prompt_piece> pieces(size_t begin, size_t end) const {
        std::vector<llama_cpp_ex::prompt_piece> out;
        size_t pos = begin;
        for (const auto & [a, b] : inputs) {
            if (b <= begin || a >= end) {
                continue;
            }
            const size_t s = std::max(a, begin);
            const size_t e = std::min(b, end);
            if (s > pos) {
                out.push_back({text.substr(pos, s - pos), false});
            }
            out.push_back({text.substr(s, e - s), true});
            pos = e;
        }
        if (end > pos) {
            out.push_back({text.substr(pos, end - pos), false});
        }
        return out;
    }

    // the [begin, end) ranges string_split(text, sep) gives; caller text holds no separator
    std::vector<std::pair<size_t, size_t>> split(const std::string & sep) const {
        std::vector<std::pair<size_t, size_t>> out;
        size_t start = 0;
        size_t from  = 0;
        for (size_t pos = text.find(sep); pos != std::string::npos; pos = text.find(sep, from)) {
            if (overlaps_input(pos, pos + sep.size())) {
                from = pos + 1;
                continue;
            }
            out.emplace_back(start, pos);
            start = from = pos + sep.size();
        }
        out.emplace_back(start, text.size());
        return out;
    }

    // text[begin, end) starts with prefix, as string_starts_with on that piece
    bool starts_with(size_t begin, size_t end, const std::string & prefix) const {
        return end - begin >= prefix.size() && text.compare(begin, prefix.size(), prefix) == 0;
    }

    void append_template(const std::string & s) {
        text += s;
    }

    void append_input(const std::string & s) {
        if (!s.empty()) {
            inputs.emplace_back(text.size(), text.size() + s.size());
            text += s;
        }
    }

    void append(const rendered_prompt & other) {
        const size_t off = text.size();
        text += other.text;
        for (const auto & [a, b] : other.inputs) {
            inputs.emplace_back(off + a, off + b);
        }
    }

    void truncate(size_t len) {
        if (len >= text.size()) {
            return;
        }
        text.resize(len);
        std::vector<std::pair<size_t, size_t>> kept;
        for (const auto & [a, b] : inputs) {
            if (a >= len) {
                break;
            }
            kept.emplace_back(a, std::min(b, len));
        }
        inputs = std::move(kept);
    }
};

// Every string of a JSON value, keys included, through guard.protect.
json protect_all(const llama_cpp_ex::caller_text_guard & guard, const json & val, const std::string & nonce,
                 std::vector<std::string> & originals, int depth = 0) {
    if (depth >= RECURSIVE_LIMIT) {
        throw too_deep();
    }
    if (val.is_string()) {
        return guard.protect(val.get<std::string>(), nonce, originals);
    }
    if (val.is_array()) {
        json out = json::array();
        for (const auto & item : val) {
            out.push_back(protect_all(guard, item, nonce, originals, depth + 1));
        }
        return out;
    }
    if (val.is_object()) {
        json out = json::object();
        for (const auto & [key, item] : val.items()) {
            out[guard.protect(key, nonce, originals)] = protect_all(guard, item, nonce, originals, depth + 1);
        }
        return out;
    }
    return val;
}

// An option's label is the model's own, the rest of it the caller's.
json protect_options(const llama_cpp_ex::caller_text_guard & guard, const json & options, const std::string & nonce,
                     std::vector<std::string> & originals) {
    if (!options.is_array()) {
        return protect_all(guard, options, nonce, originals);
    }
    json out = json::array();
    for (const auto & opt : options) {
        if (!opt.is_object()) {
            out.push_back(protect_all(guard, opt, nonce, originals));
            continue;
        }
        json po = json::object();
        for (const auto & [key, val] : opt.items()) {
            po[key] = key == "label" ? val : protect_all(guard, val, nonce, originals);
        }
        out.push_back(po);
    }
    return out;
}

// The template input with the caller's text guarded. The keys this port adds
// itself are left as they are.
json protect_request(const llama_cpp_ex::caller_text_guard & guard, const json & inp, const std::string & nonce,
                     std::vector<std::string> & originals) {
    json out = json::object();
    for (const auto & [key, val] : inp.items()) {
        if (key == "type" || key == "audio" || key == "images" || key == "sep" ||
            key == "mark_state" || key == "mark_question" || key == "mark_option") {
            out[key] = val;
        } else if (key == "options") {
            out[key] = protect_options(guard, val, nonce, originals);
        } else if (key == "questions" && val.is_array()) {
            json questions = json::array();
            for (const auto & q : val) {
                json pq = json::object();
                for (const auto & [qk, qv] : q.items()) {
                    if (qk == "type") {
                        pq[qk] = qv;
                    } else if (qk == "options") {
                        pq[qk] = protect_options(guard, qv, nonce, originals);
                    } else {
                        pq[qk] = protect_all(guard, qv, nonce, originals);
                    }
                }
                questions.push_back(pq);
            }
            out[key] = questions;
        } else {
            out[key] = protect_all(guard, val, nonce, originals);
        }
    }
    return out;
}

} // namespace

std::string model_type(const llama_model * model) {
    const std::string arch = meta_str(model, "general.architecture");
    if (arch.empty()) {
        return "";
    }
    return meta_str(model, arch + ".decision.type");
}

// Mirrors the decision branch of common_init_result::common_init_result.
bool type_reads_embeddings(const std::string & type) {
    return type == "laya" || type == "kev" || type == "clef" || type == "cloudflare-clef-omni" ||
           type == "lfm2-d1-omni" || type == "vllm-decision2";
}

// Mirrors server_decision_context::can_share_prompt.
bool type_shares_prompt(const std::string & type) {
    return type == "openjev" || type == "granite-switch" || type == "lev" || type == "kev" || type == "nimble" ||
           type == "pplx-decider" || type == "vllm-decision2" || type == "lfm2-d1" || type == "h2o-lightning";
}

struct Engine::Impl {
    llama_context     * ctx   = nullptr;
    const llama_model * model = nullptr;

    common_decision_type type = COMMON_DECISION_TYPE_NONE;
    std::string          type_name;

    const llama_vocab * vocab = nullptr;
    std::shared_ptr<const common_chat_template> tmpl; // the "systemone" template

    std::map<std::string, float> temperatures; // "<type>" or "<type>.<n_options bucket>"
    std::map<size_t, std::vector<float>> score_bias; // added to the scores of a score question, by number of levels
    std::map<std::string, std::vector<std::pair<double, double>>> calibration; // (raw, calibrated) knots of a typed answer, by name
    uint32_t n_spans_max     = 0; // max questions and options in one prompt, see llama_n_spans_max()
    size_t n_options_max    = 0;
    size_t max_input_tokens = 0; // Nemotron decision read limit
    bool   noul_true_first = false; // noul options are [true, false] instead of [false, true]
    bool   noul_criteria_order = false; // noul options are in the order of the criteria keys, if given
    bool   choice_sorted   = false; // choice options are in the order of their keys
    bool   strict_payload  = false; // state, instructions and descriptions must be text, an object or an array
    bool   canonical_legend = false; // non-string score descriptions are returned as canonical JSON text

    // OPENJEV, LEV, NIMBLE, PPLX_DECIDER, VLLM_D3, H2O_LIGHTNING
    std::vector<llama_token> labels;
    std::vector<std::string> label_texts; // only if the label of an option is given to the template

    // LAYA, KEV
    llama_token token_marker      = LLAMA_TOKEN_NULL;
    llama_token token_sep         = LLAMA_TOKEN_NULL;
    std::string text_marker;
    size_t      max_head_tokens   = 0; // question + options
    size_t      max_option_tokens = 48;

    // LFM3_D1
    std::string d1_noul_tail; // what the template writes after the instructions of a noul question without criteria
    std::string d1_lead;      // what the template writes after the assistant header
    decision_question         d1_edge_grid;   // the values of a box edge
    std::vector<llama_tokens> d1_edge_groups; // the label tokens of each value, empty if box questions are not supported
    std::vector<std::string>  d1_edge_codes;  // the label text of each value, empty if the values are number tokens

    // H2O_LIGHTNING, LFM3_D1, LFM3_D1_OMNI
    std::vector<std::string> quoted_spellings; // texts of the special tokens, quoted in the input, longest first
    std::string              quoted_first;     // the first bytes of these texts

    common_batch batch;

    // ours: the caller's text may not produce special tokens (see caller_text_guard)
    std::unique_ptr<llama_cpp_ex::special_tokens> specials;
    std::unique_ptr<llama_cpp_ex::caller_text_guard> guard;

    explicit Impl(llama_context * c) : ctx(c), model(llama_get_model(c)), batch(c) {
        init();
    }

    bool can_share_prompt() const {
        switch (type) {
            case COMMON_DECISION_TYPE_OPENJEV:
            case COMMON_DECISION_TYPE_GRANITE_SWITCH:
            case COMMON_DECISION_TYPE_LEV:
            case COMMON_DECISION_TYPE_KEV:
            case COMMON_DECISION_TYPE_NIMBLE:
            case COMMON_DECISION_TYPE_PPLX_DECIDER:
            case COMMON_DECISION_TYPE_VLLM_DECISION2:
            case COMMON_DECISION_TYPE_LFM2_D1:
            case COMMON_DECISION_TYPE_H2O_LIGHTNING:
                return true;
            default:
                return false;
        }
    }

    bool is_joint() const {
        return type == COMMON_DECISION_TYPE_CLEF || type == COMMON_DECISION_TYPE_CLEF_OMNI;
    }

    bool is_lfm3_d1() const {
        return type == COMMON_DECISION_TYPE_LFM3_D1 || type == COMMON_DECISION_TYPE_LFM3_D1_OMNI;
    }

    bool reads_embeddings() const {
        return type == COMMON_DECISION_TYPE_LAYA || type == COMMON_DECISION_TYPE_KEV || is_joint() ||
               type == COMMON_DECISION_TYPE_LFM2_D1_OMNI || type == COMMON_DECISION_TYPE_VLLM_DECISION2;
    }

    void init() { // server_decision_context::init
        const common_decision_type model_type = common_get_decision_type(model);
        if (model_type == COMMON_DECISION_TYPE_NONE) {
            throw std::runtime_error("the model is not a decision model");
        }

        const std::string prefix = meta_str(model, "general.architecture") + ".decision.";
        type_name = meta_str(model, prefix + "type");

        vocab = llama_model_get_vocab(model);
        specials = std::make_unique<llama_cpp_ex::special_tokens>(vocab);
        guard    = std::make_unique<llama_cpp_ex::caller_text_guard>(*specials, llama_cpp_ex::input_policy::strict);

        const char * tmpl_src = llama_model_chat_template(model, "systemone");
        if (tmpl_src == nullptr) {
            throw std::runtime_error("decision model has no \"systemone\" template");
        }
        tmpl = std::make_shared<const common_chat_template>(tmpl_src, "", "");

        const std::string prefix_temp = prefix + "temperature.";
        for (int32_t i = 0; i < llama_model_meta_count(model); i++) {
            char key[256];
            char val[64];
            if (llama_model_meta_key_by_index(model, i, key, sizeof(key)) < 0 || !string_starts_with(key, prefix_temp)) {
                continue;
            }
            if (llama_model_meta_val_str_by_index(model, i, val, sizeof(val)) < 0) {
                continue;
            }
            const float temp = std::strtof(val, nullptr);
            if (temp <= 0.0f) {
                throw std::runtime_error(string_format("invalid decision temperature: %s = %s", key, val));
            }
            temperatures[key + prefix_temp.size()] = temp;
        }

        // "<n_levels>.<level>" -> offset
        const std::string prefix_bias = prefix + "score_bias.";
        for (int32_t i = 0; i < llama_model_meta_count(model); i++) {
            char key[256];
            char val[64];
            if (llama_model_meta_key_by_index(model, i, key, sizeof(key)) < 0 || !string_starts_with(key, prefix_bias)) {
                continue;
            }
            if (llama_model_meta_val_str_by_index(model, i, val, sizeof(val)) < 0) {
                continue;
            }
            const auto parts = string_split<std::string>(key + prefix_bias.size(), '.');
            const size_t n     = parts.size() == 2 ? std::strtoul(parts[0].c_str(), nullptr, 10) : 0;
            const size_t level = parts.size() == 2 ? std::strtoul(parts[1].c_str(), nullptr, 10) : 0;
            if (n < 2 || n > 255 || level >= n) {
                throw std::runtime_error(string_format("invalid decision score bias: %s", key));
            }
            auto & bias = score_bias[n];
            bias.resize(n, 0.0f);
            bias[level] = std::strtof(val, nullptr);
        }

        // lfm3-d1: "<name>" -> [raw, calibrated, raw, calibrated, ...]
        for (const char * name : D1_CALIBRATION_TABLES) {
            const std::vector<float> values = llama_model_decision_calibration(model, name);
            if (values.size() % 2 != 0) {
                throw std::runtime_error(string_format("invalid decision calibration: %s", name));
            }
            for (size_t j = 0; j < values.size(); j += 2) {
                calibration[name].emplace_back(values[j], values[j + 1]);
            }
        }

        if (model_type == COMMON_DECISION_TYPE_OPENJEV) {
            // one letter per option, each must be a single token
            const std::string letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
            for (const char c : letters) {
                const auto toks = common_tokenize(vocab, std::string(1, c), false, false);
                if (toks.size() != 1) {
                    throw std::runtime_error(string_format("decision label '%c' is not a single token", c));
                }
                labels.push_back(toks[0]);
            }
            n_options_max   = labels.size();
            noul_true_first = true;
        } else if (model_type == COMMON_DECISION_TYPE_LEV || model_type == COMMON_DECISION_TYPE_GRANITE_SWITCH || model_type == COMMON_DECISION_TYPE_NIMBLE || model_type == COMMON_DECISION_TYPE_PPLX_DECIDER || model_type == COMMON_DECISION_TYPE_VLLM_D3) {
            // label codes are A..Z then AA..ZZ, only the ones that are a single token are used
            std::vector<std::string> codes;
            for (char a = 'A'; a <= 'Z'; a++) {
                codes.push_back(std::string(1, a));
            }
            for (char a = 'A'; a <= 'Z'; a++) {
                for (char b = 'A'; b <= 'Z'; b++) {
                    codes.push_back(std::string{a, b});
                }
            }
            for (const auto & code : codes) {
                const auto toks = common_tokenize(vocab, code, false, false);
                if (toks.size() == 1 && labels.size() < 255) {
                    labels.push_back(toks[0]);
                    label_texts.push_back(code);
                }
            }
            n_options_max = labels.size();
            if (model_type == COMMON_DECISION_TYPE_VLLM_D3) {
                canonical_legend = true;
            }
            if (model_type == COMMON_DECISION_TYPE_GRANITE_SWITCH) {
                noul_true_first = true;
            }
        } else if (model_type == COMMON_DECISION_TYPE_KEV) {
            // the hidden state of an option is read at the token that ends it
            const auto toks = common_tokenize(vocab, "<|box_end|>", false, true);
            if (toks.size() != 1) {
                throw std::runtime_error("decision model has no <|box_end|> token");
            }
            token_marker  = toks[0];
            n_options_max = 255;
        } else if (model_type == COMMON_DECISION_TYPE_LAYA) {
            token_marker = llama_vocab_mask(vocab);
            token_sep    = llama_vocab_sep(vocab);
            if (token_marker == LLAMA_TOKEN_NULL || token_sep == LLAMA_TOKEN_NULL) {
                throw std::runtime_error("decision model has no mask or sep token");
            }
            text_marker = common_token_to_piece(vocab, token_marker, true);

            const std::string val = meta_str(model, prefix + "max_head_tokens");
            max_head_tokens = std::strtoul(val.c_str(), nullptr, 10);
            if (max_head_tokens == 0) {
                throw std::runtime_error("decision model has no valid max_head_tokens");
            }
            n_options_max = 255;
        } else if (model_type == COMMON_DECISION_TYPE_CLEF || model_type == COMMON_DECISION_TYPE_CLEF_OMNI) {
            n_options_max   = 255;
            noul_true_first = true;
            choice_sorted   = true;
        } else if (model_type == COMMON_DECISION_TYPE_VLLM_DECISION2) {
            n_options_max       = 255;
            noul_criteria_order = true;
            strict_payload      = true;
            canonical_legend    = true;
        } else if (model_type == COMMON_DECISION_TYPE_LFM2_D1 || model_type == COMMON_DECISION_TYPE_LFM3_D1 || model_type == COMMON_DECISION_TYPE_LFM3_D1_OMNI) {
            n_options_max   = 255;
            noul_true_first = true;
            if (model_type != COMMON_DECISION_TYPE_LFM2_D1) {
                // the texts of the special tokens are broken in the input
                init_quoted_spellings(LLAMA_TOKEN_ATTR_CONTROL, 2);
            }
        } else if (model_type == COMMON_DECISION_TYPE_LFM2_D1_OMNI) {
            token_marker = llama_vocab_mask(vocab);
            if (token_marker == LLAMA_TOKEN_NULL) {
                throw std::runtime_error("decision model has no mask token");
            }
            n_options_max = 255;
        } else if (model_type == COMMON_DECISION_TYPE_H2O_LIGHTNING || model_type == COMMON_DECISION_TYPE_NEMOTRON_DECISION) {
            // the answer is read at the token of a label, its text is given to the template
            for (uint32_t i = 0; llama_model_decision_label(model, i) != nullptr; i++) {
                const std::string text = llama_model_decision_label(model, i);
                const auto toks = common_tokenize(vocab, text, false, false);
                if (toks.size() != 1 || std::find(labels.begin(), labels.end(), toks[0]) != labels.end()) {
                    throw std::runtime_error(string_format("decision label \"%s\" is not a single distinct token", text.c_str()));
                }
                labels.push_back(toks[0]);
                label_texts.push_back(text);
            }
            if (labels.empty()) {
                throw std::runtime_error("decision model has no labels");
            }
            n_options_max = labels.size();
            if (model_type == COMMON_DECISION_TYPE_H2O_LIGHTNING) {
                // the texts of the control and user-defined tokens are quoted in the input, so that they stay text
                init_quoted_spellings(LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED, 1);
                noul_true_first = true;
            } else {
                max_input_tokens = llama_model_n_ctx_train(model);
                token_marker = llama_vocab_mask(vocab);
                if (token_marker == LLAMA_TOKEN_NULL || labels.size() < 2) {
                    throw std::runtime_error("decision model requires a mask token and at least two labels");
                }
                const std::string state_end = meta_str(model, prefix + "state_end_token_id");
                if (!state_end.empty()) {
                    token_sep = std::stoi(state_end);
                    if (token_sep < 0 || token_sep >= llama_vocab_n_tokens(vocab) || token_sep == token_marker) {
                        throw std::runtime_error("invalid decision state-end token");
                    }
                }
            }
        } else {
            throw std::runtime_error("unsupported decision model type: " + type_name);
        }
        type = model_type;
        n_spans_max = llama_n_spans_max(ctx);

        if (is_lfm3_d1()) {
            // the template has no typed questions: they are written after the instructions of a noul question
            decision_question noul;
            noul.type         = QUESTION_NOUL;
            noul.instructions = "";
            noul.options      = {{"true", json()}, {"false", json()}};
            const std::string lone = render(json(), {}, noul, 0).text;
            const size_t pos_lead = lone.rfind(D1_ASSISTANT);
            if (!string_starts_with(lone, D1_HEAD) || pos_lead == std::string::npos) {
                throw std::runtime_error("unexpected layout of the decision prompt");
            }
            d1_noul_tail = lone.substr(D1_HEAD.size());
            d1_lead      = lone.substr(pos_lead + D1_ASSISTANT.size());

            // a box edge is read in thousandths of the picture as number tokens, else on 128 codes (d1 box.py edge_grid)
            d1_edge_grid.low      = 0.0;
            d1_edge_grid.high     = 0.999;
            d1_edge_grid.n_values = 1000;
            if (!d1_number_groups(d1_edge_grid, d1_edge_groups, 1000.0)) {
                d1_edge_grid.high     = 1.0;
                d1_edge_grid.n_values = 128;
                try {
                    d1_labels(grid_question(d1_edge_grid), d1_edge_codes, d1_edge_groups);
                } catch (const std::exception &) {
                    d1_edge_groups.clear();
                }
            }
        }

        // Upstream's common_init_result forces this context shape; here the
        // context comes from Elixir, so check it rather than trust it.
        if (reads_embeddings() && llama_pooling_type(ctx) != LLAMA_POOLING_TYPE_NONE) {
            throw std::runtime_error("a " + type_name + " decision model needs a context with embeddings: true and pooling_type: :none");
        }
    }

    // the texts of the tokens with these attributes, quoted_spellings and quoted_first
    void init_quoted_spellings(uint32_t attrs, size_t min_size) { // server_decision_context::init_quoted_spellings
        for (llama_token id = 0; id < llama_vocab_n_tokens(vocab); id++) {
            if (llama_vocab_get_attr(vocab, id) & attrs) {
                const std::string text = llama_vocab_get_text(vocab, id);
                if (text.size() >= min_size) {
                    quoted_spellings.push_back(text);
                }
            }
        }
        std::stable_sort(quoted_spellings.begin(), quoted_spellings.end(), [](const std::string & a, const std::string & b) {
            return a.size() > b.size();
        });
        for (const auto & spelling : quoted_spellings) {
            if (quoted_first.find(spelling[0]) == std::string::npos) {
                quoted_first += spelling[0];
            }
        }
    }

    //
    // request parsing
    //

    std::vector<decision_question> parse_questions(const json & body) const { // server_decision_context::parse_questions
        const bool is_nemotron = type == COMMON_DECISION_TYPE_NEMOTRON_DECISION;
        // lfm2-d1, lfm2-d1-omni, lfm3-d1 and vllm-d3 accept a null state (for images only upstream; here it just asks about nothing but the questions)
        const bool null_state = type == COMMON_DECISION_TYPE_LFM2_D1 || type == COMMON_DECISION_TYPE_LFM2_D1_OMNI || type == COMMON_DECISION_TYPE_VLLM_D3 || type == COMMON_DECISION_TYPE_LFM3_D1 || type == COMMON_DECISION_TYPE_LFM3_D1_OMNI;
        if (!body.contains("state") || (body.at("state").is_null() && !null_state && !is_nemotron)) {
            throw std::invalid_argument("\"state\" must be provided");
        }
        if (strict_payload && !is_payload(body.at("state"))) {
            throw std::invalid_argument("\"state\" must be text, an object or an array");
        }
        if (!body.contains("questions") || !body.at("questions").is_object() || body.at("questions").empty()) {
            throw std::invalid_argument("\"questions\" must be a non-empty object");
        }
        if (is_nemotron && body.at("questions").size() > 512) {
            throw std::invalid_argument("this model supports at most 512 questions");
        }

        std::vector<decision_question> questions;
        for (const auto & [id, q] : body.at("questions").items()) {
            auto err = [&id = id](const std::string & msg) {
                return std::invalid_argument("questions." + id + ": " + msg);
            };
            if (!q.is_object()) {
                throw err("must be an object");
            }
            if (is_nemotron) {
                if (id.empty() || !q.contains("instructions")) {
                    throw err("a question name and instructions are required");
                }
                for (const auto & field : q.items()) {
                    if (field.key() != "type" && field.key() != "instructions" && field.key() != "criteria") {
                        throw err("unsupported field: " + field.key());
                    }
                }
            }
            // the vllm-d3 prompt has a default question
            // h2o-lightning: the instructions can be left out, the template has a default, and the type defaults to choice
            const bool is_h2o = type == COMMON_DECISION_TYPE_H2O_LIGHTNING;
            const json instructions = q.contains("instructions") ? q.at("instructions") : (is_h2o ? json(std::string()) : json());
            if (instructions.is_null() && type != COMMON_DECISION_TYPE_VLLM_D3 && !is_h2o && !is_nemotron) {
                throw err("\"instructions\" must be provided");
            }
            if (strict_payload && (!is_payload(instructions) || instructions == "")) {
                throw err("\"instructions\" must be non-empty text, an object or an array");
            }
            // this build has no audio encoder, so support_audio_input is false and every non-Nemotron type refuses a spoken question
            if (!is_nemotron && is_spoken(instructions)) {
                throw err("spoken instructions are only supported by lfm3-d1-omni with audio input");
            }

            decision_question question;
            question.id           = id;
            question.instructions = instructions;

            // server-common's json_value(q, "type", default): the default when the key is missing, null, or not a string
            const std::string type_name = q.contains("type") && q.at("type").is_string() ? q.at("type").get<std::string>() : std::string(is_h2o ? "choice" : "");
            const json        criteria  = q.contains("criteria") ? q.at("criteria") : json();

            // lfm3-d1: the typed questions of d1 prompt.py
            const json multiple = q.contains("multiple") ? q.at("multiple") : json(false);
            if (!multiple.is_boolean()) {
                throw err("\"multiple\" must be a boolean");
            }
            if (multiple.get<bool>() && (type_name != "choice" || !is_lfm3_d1())) {
                throw err("\"multiple\" is only supported for a choice question of lfm3-d1 and lfm3-d1-omni");
            }
            question.multiple = multiple.get<bool>();
            if (q.contains("step") && !q.contains("range")) {
                throw err("\"step\" needs a \"range\"");
            }
            if (q.contains("range") && (type_name != "number" || !is_lfm3_d1())) {
                throw err("\"range\" is only supported for a number question of lfm3-d1 and lfm3-d1-omni");
            }
            if (q.contains("max") && (type_name != "boxes" || !is_lfm3_d1())) {
                throw err("\"max\" is only supported for a boxes question of lfm3-d1 and lfm3-d1-omni");
            }

            if (type_name == "choice") {
                question.type = QUESTION_CHOICE;
                if (!criteria.is_object() || criteria.empty()) {
                    throw err("\"criteria\" must be a non-empty object");
                }
                for (const auto & [key, description] : criteria.items()) {
                    if (is_nemotron && key.empty()) {
                        throw err("option keys must be non-empty");
                    }
                    if (strict_payload && (key.empty() || !(description.is_null() || is_payload(description)))) {
                        throw err("option keys must be non-empty, descriptions must be null, text, an object or an array");
                    }
                    question.options.push_back({key, description});
                }
                if ((strict_payload || is_nemotron) && question.options.size() < 2) {
                    throw err("\"criteria\" must have at least 2 options");
                }
                if (choice_sorted) {
                    std::sort(question.options.begin(), question.options.end(), [](const auto & a, const auto & b) {
                        return a.key < b.key;
                    });
                }
            } else if (type_name == "score") {
                question.type = QUESTION_SCORE;
                // h2o-lightning: from 1 level, the maximum is n_options_max
                if (is_h2o && (!criteria.is_array() || criteria.empty())) {
                    throw err("\"criteria\" must be a non-empty array");
                }
                const size_t max_levels = is_nemotron ? n_options_max : 10;
                if (!is_h2o && (!criteria.is_array() || criteria.size() < 2 || criteria.size() > max_levels)) {
                    throw err(string_format("\"criteria\" must be an array of 2 to %zu levels", max_levels));
                }
                for (size_t i = 0; i < criteria.size(); i++) {
                    if (strict_payload && !is_payload(criteria.at(i))) {
                        throw err("level descriptions must be text, an object or an array");
                    }
                    question.options.push_back({std::to_string(i), criteria.at(i)});
                }
            } else if (type_name == "noul") {
                question.type = QUESTION_NOUL;
                if (!criteria.is_null() && !criteria.is_object()) {
                    throw err("\"criteria\" must be an object");
                }
                if ((strict_payload || is_nemotron) && criteria.is_object()) {
                    for (const auto & [key, description] : criteria.items()) {
                        if ((key != "false" && key != "true") || (strict_payload && !is_payload(description))) {
                            throw err(std::string("\"criteria\" may only describe \"false\" and \"true\"") +
                                      (is_nemotron ? "" : " with text, an object or an array"));
                        }
                    }
                }
                for (const char * key : {"false", "true"}) {
                    json description;
                    if (criteria.is_object() && criteria.contains(key)) {
                        description = criteria.at(key);
                    } else if (is_nemotron) {
                        description = std::string(key) == "true" ? "Yes, the condition holds." : "No, the condition does not hold.";
                    } else if (criteria.is_object() && (type == COMMON_DECISION_TYPE_LFM2_D1_OMNI || is_h2o)) {
                        // lfm2-d1-omni and h2o-lightning also read the descriptions under "no" and "yes"
                        const char * alias = std::string(key) == "true" ? "yes" : "no";
                        description = criteria.contains(alias) ? criteria.at(alias) : json();
                    }
                    question.options.push_back({key, description});
                }
                if (noul_true_first || (noul_criteria_order && criteria.is_object() && criteria.size() == 2 && criteria.begin().key() == "true")) {
                    std::swap(question.options[0], question.options[1]);
                }
            } else if (type_name == "number" && is_lfm3_d1()) {
                question.type = QUESTION_NUMBER;
                if (!q.contains("range")) {
                    throw err("a number question needs a \"range\", reading a number from the state is not supported");
                }
                const json & range = q.at("range");
                if (!range.is_array() || range.size() != 2 || !range[0].is_number() || !range[1].is_number()) {
                    throw err("\"range\" must be [low, high]");
                }
                question.low  = range[0].get<double>();
                question.high = range[1].get<double>();
                if (!std::isfinite(question.high - question.low) || question.low >= question.high) {
                    throw err("\"range\" must go from low to high");
                }
                question.n_values = D1_MAX_VALUES;
                if (q.contains("step")) {
                    const json & step = q.at("step");
                    const double n_steps = step.is_number() ? (question.high - question.low) / step.get<double>() : 0.0;
                    // python math.isclose, a finer step is read on the maximum number of values
                    if (!step.is_number() || step.get<double>() <= 0.0 || !std::isfinite(n_steps) || std::round(n_steps) < 1.0 ||
                        std::fabs(n_steps - std::round(n_steps)) > 1e-9 * std::max(std::fabs(n_steps), std::fabs(std::round(n_steps)))) {
                        throw err("\"step\" must be above 0 and divide the range");
                    }
                    question.n_values = (size_t) std::min((double) D1_MAX_VALUES, std::round(n_steps) + 1.0);
                }
                question.unit = q.contains("unit") ? q.at("unit") : json();
                if (!question.unit.is_null() && !question.unit.is_string()) {
                    throw err("\"unit\" must be text");
                }
            } else if (type_name == "box" && is_lfm3_d1()) {
                question.type = QUESTION_BOX;
            } else if (type_name == "boxes" && is_lfm3_d1()) {
                question.type     = QUESTION_BOXES;
                question.n_blocks = D1_BOX_INSTANCES;
                if (q.contains("max")) {
                    const json & max = q.at("max");
                    if (!max.is_number_integer() || max.get<int64_t>() < 1 || max.get<int64_t>() > (int64_t) D1_BOX_INSTANCES) {
                        throw err(string_format("\"max\" must be a whole number from 1 to %zu", D1_BOX_INSTANCES));
                    }
                    question.n_blocks = max.get<int64_t>();
                }
            } else {
                throw err(is_lfm3_d1() ? "\"type\" must be one of: choice, score, noul, number, box, boxes" : "\"type\" must be one of: choice, score, noul");
            }

            if (question.options.size() > n_options_max) {
                throw err(string_format("too many options (%zu), this model supports at most %zu", question.options.size(), n_options_max));
            }

            questions.push_back(std::move(question));
        }
        return questions;
    }

    decision_params parse_params(const json & body) const { // server_decision_context::parse_params
        decision_params params;
        for (const char * key : {"score_readout", "abstain_below", "set_size"}) {
            if (body.contains(key) && !body.at(key).is_null() && !is_lfm3_d1()) {
                throw std::invalid_argument(string_format("\"%s\" is only supported by lfm3-d1 and lfm3-d1-omni", key));
            }
        }
        if (body.contains("score_readout") && !body.at("score_readout").is_null()) {
            const json & readout = body.at("score_readout");
            if (!readout.is_string() || (readout != "mean" && readout != "median" && readout != "argmax")) {
                throw std::invalid_argument("\"score_readout\" must be one of: mean, median, argmax");
            }
            params.score_readout = readout.get<std::string>();
        }
        if (body.contains("abstain_below") && !body.at("abstain_below").is_null()) {
            const json & share = body.at("abstain_below");
            if (!share.is_number() || !(share.get<double>() > 0.0 && share.get<double>() <= 1.0)) {
                throw std::invalid_argument("\"abstain_below\" must be a share in (0, 1]");
            }
            params.abstain_below = share.get<double>();
        }
        if (body.contains("set_size") && !body.at("set_size").is_null()) {
            const json & set_size = body.at("set_size");
            if (!set_size.is_number_integer() || set_size.get<int64_t>() < 1) {
                throw std::invalid_argument("\"set_size\" must be a whole number from 1");
            }
            params.set_size = set_size.get<int64_t>();
        }
        return params;
    }

    // server_decision_context::parse_state, without media loading: this build
    // has no libmtmd, so any image or audio clip is an error instead of being
    // taken out of the state. A state without media comes back unchanged, as
    // upstream.
    json parse_state(const json & body) const {
        if (type == COMMON_DECISION_TYPE_NEMOTRON_DECISION) {
            for (const auto & [key, value] : body.items()) {
                if (key == "assets") {
                    if (!value.is_object() || !value.empty()) {
                        throw std::invalid_argument("\"assets\" must be an empty object for text decisions");
                    }
                    continue;
                }
                if (key != "state" && key != "questions" && key != "model") {
                    throw std::invalid_argument("unsupported field for text decisions: " + key);
                }
            }
            return body.at("state");
        }
        auto reject = [](const char * kind) {
            return std::invalid_argument(std::string(kind) + " input is not supported: LlamaCppEx is built without libmtmd");
        };
        if (body.contains("videos") && !body.at("videos").is_null() && !body.at("videos").empty()) {
            throw std::invalid_argument("\"videos\" is not supported");
        }
        // "images" and "audio" are aliases of "files"
        for (const char * key : {"files", "images", "audio"}) {
            if (!body.contains(key) || body.at(key).is_null()) {
                continue;
            }
            if (!body.at(key).is_array()) {
                throw std::invalid_argument(string_format("\"%s\" must be an array", key));
            }
            if (!body.at(key).empty()) {
                throw reject(std::strcmp(key, "audio") == 0 ? "audio" : "image");
            }
        }

        const json & state = body.at("state");
        const bool is_wrapped = state.is_object() && state.contains("messages");
        const json & messages = is_wrapped ? state.at("messages") : state;
        if (!messages.is_array()) {
            return state;
        }
        for (const auto & msg : messages) {
            if (!msg.is_object() || !msg.contains("content") || !msg.at("content").is_array()) {
                continue;
            }
            for (const auto & part : msg.at("content")) {
                if (part.is_object() && json_string(part, "type") == "image_url" && part.contains("image_url")) {
                    throw reject("image");
                }
                if (part.is_object() && json_string(part, "type") == "input_audio" && part.contains("input_audio")) {
                    throw reject("audio");
                }
                // lfm3-d1 and lfm3-d1-omni also take videos
                if (is_lfm3_d1() && part.is_object() && json_string(part, "type") == "video_url" && part.contains("video_url")) {
                    throw reject("video");
                }
            }
        }
        return state;
    }

    // a state longer than max_state_tokens keeps its head and its tail around a "..." line
    std::string h2o_cut_state(const std::string & text) const { // server_decision_context::h2o_cut_state
        // a byte-level BPE never has more tokens than bytes
        const size_t max_state_tokens = DECISION_H2O_MAX_STATE_TOKENS;
        if (text.size() <= max_state_tokens) {
            return text;
        }
        const llama_tokens tokens = tokenize_caller(text);
        if (tokens.size() <= max_state_tokens) {
            return text;
        }
        // each half is the text of its token pieces, a cut inside a character gives U+FFFD as in a JSON response of the server
        const size_t half = max_state_tokens / 2;
        auto text_of = [&](llama_tokens::const_iterator begin, llama_tokens::const_iterator end) {
            std::string out;
            for (auto it = begin; it != end; ++it) {
                out += common_token_to_piece(vocab, *it, true);
            }
            return json::parse(json::make(out).dump_safe()).get<std::string>();
        };
        return text_of(tokens.begin(), tokens.begin() + half) + "\n...\n" + text_of(tokens.end() - half, tokens.end());
    }

    // the special token texts written in the input are quoted with JSON escapes, so they stay text
    std::string h2o_quote(const std::string & text) const { // server_decision_context::h2o_quote
        std::string out;
        for (size_t i = 0; i < text.size();) {
            bool is_quoted = false;
            if (quoted_first.find(text[i]) == std::string::npos) {
                out += text[i++];
                continue;
            }
            for (const auto & spelling : quoted_spellings) {
                if (text.compare(i, spelling.size(), spelling) == 0) {
                    std::string quoted = spelling;
                    string_replace_all(quoted, "<", "\\u003c");
                    string_replace_all(quoted, ">", "\\u003e");
                    out += quoted;
                    i += spelling.size();
                    is_quoted = true;
                    break;
                }
            }
            if (!is_quoted) {
                out += text[i++];
            }
        }
        return out;
    }

    // LFM3_D1: a zero-width space after the first character of each special token text (d1 prompt.py: plain)
    std::string d1_break(const std::string & text) const { // server_decision_context::d1_break
        static const std::string zwsp = "\xE2\x80\x8B";
        std::string cur = text;
        // again for a match that overlapped the one broken before it
        for (bool changed = true; changed;) {
            changed = false;
            std::string out;
            for (size_t i = 0; i < cur.size();) {
                const std::string * hit = nullptr;
                if (quoted_first.find(cur[i]) != std::string::npos) {
                    for (const auto & spelling : quoted_spellings) {
                        if (cur.compare(i, spelling.size(), spelling) == 0) {
                            hit = &spelling;
                            break;
                        }
                    }
                }
                if (hit == nullptr) {
                    out += cur[i++];
                    continue;
                }
                // after the first character, its UTF-8 bytes
                const unsigned char c = (*hit)[0];
                const size_t n = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
                out += hit->substr(0, n) + zwsp + hit->substr(n);
                i += hit->size();
                changed = true;
            }
            cur = std::move(out);
        }
        return cur;
    }

    // the state as the model reads it, done once per request; returns the state for most models
    json prepare_state(const json & state) const { // server_decision_context::prepare_state
        if (type != COMMON_DECISION_TYPE_H2O_LIGHTNING) {
            return state;
        }
        // done once per request: compact JSON, the cut, the quoting
        return h2o_quote(h2o_cut_state(state.is_string() ? state.get<std::string>() : py_dumps(state, -1, ",", ":", false)));
    }

    //
    // prompt
    //

    size_t n_variants(const decision_question & question) const { // server_decision_context::n_variants
        // lev shows the options of a choice in 2 orders, to cancel the preference for the first label
        if (type == COMMON_DECISION_TYPE_LEV && question.type == QUESTION_CHOICE && question.options.size() > 1) {
            return 2;
        }
        return 1;
    }

    size_t n_outputs(const decision_question & question) const { // server_decision_context::n_outputs
        if (type == COMMON_DECISION_TYPE_LEV && question.type == QUESTION_NOUL) {
            return DECISION_LEV_N_RATINGS;
        }
        // lfm3-d1: yes and no for each option
        if (question.multiple) {
            return 2 * question.options.size();
        }
        if (question.type == QUESTION_NUMBER) {
            return question.n_values;
        }
        // presence (yes, no), then the values of the 4 edges
        if (question.type == QUESTION_BOX || question.type == QUESTION_BOXES) {
            return n_positions(question) / 5 * (2 + 4 * d1_edge_groups.size());
        }
        return question.options.size();
    }

    // label codes follow prompt.py of the model repo
    void d1_labels(const decision_question & question, std::vector<std::string> & texts, std::vector<llama_tokens> & groups) const { // server_decision_context::d1_labels
        const size_t n_options = question.options.size();

        auto get_single_tokens = [&](const std::vector<std::string> & forms) {
            llama_tokens out;
            for (const auto & form : forms) {
                const auto toks = common_tokenize(vocab, form, false, false);
                if (toks.size() == 1 && std::find(out.begin(), out.end(), toks[0]) == out.end()) {
                    out.push_back(toks[0]);
                }
            }
            return out;
        };

        if (question.type != QUESTION_CHOICE) {
            for (const auto & opt : question.options) {
                llama_tokens group;
                if (question.type == QUESTION_SCORE) {
                    group = get_single_tokens({opt.key});
                } else if (opt.key == "true") {
                    group = get_single_tokens({"yes", "Yes", "YES"});
                } else {
                    group = get_single_tokens({"no", "No", "NO"});
                }
                if (group.empty()) {
                    throw std::runtime_error("decision label is not a single token: " + opt.key);
                }
                texts.push_back(opt.key);
                groups.push_back(group);
            }
            return;
        }

        bool is_letters = true;
        for (const auto & opt : question.options) {
            is_letters = is_letters && opt.key.size() == 1 && std::isalpha((unsigned char) opt.key[0]);
        }

        std::vector<std::string> codes;
        for (size_t i = 0; i < n_options; i++) {
            if (is_letters) {
                codes.push_back(question.options[i].key);
            } else if (n_options <= 26) {
                codes.push_back(std::string(1, 'A' + i));
            } else if (is_lfm3_d1()) {
                // A..Z, then AA, AB..
                codes.push_back(i < 26 ? std::string(1, 'A' + i) : std::string{(char) ('A' + (i - 26) / 26), (char) ('A' + (i - 26) % 26)});
            } else {
                codes.push_back(string_format("%02zu", i));
            }
        }

        std::vector<std::string> pool;
        for (char c = 'A'; c <= 'Z'; c++) {
            pool.push_back(std::string(1, c));
        }
        for (int i = 0; i < 100; i++) {
            pool.push_back(string_format("%02d", i));
        }
        for (char c = 'a'; c <= 'z'; c++) {
            pool.push_back(std::string(1, c));
        }
        for (int i = 0; i < 200; i++) {
            pool.push_back(string_format("#%d", i));
        }
        for (char a = 'A'; a <= 'Z'; a++) {
            for (char b = 'A'; b <= 'Z'; b++) {
                pool.push_back(std::string{a, b});
            }
        }

        llama_tokens used;
        auto take = [&](const std::string & code) {
            const auto toks = common_tokenize(vocab, code, false, false);
            if (toks.size() != 1 || std::find(used.begin(), used.end(), toks[0]) != used.end()) {
                return false;
            }
            used.push_back(toks[0]);
            llama_tokens group = {toks[0]};
            for (const llama_token tok : get_single_tokens({" " + code})) {
                if (tok != toks[0]) {
                    group.push_back(tok);
                }
            }
            texts.push_back(code);
            groups.push_back(group);
            return true;
        };
        for (const auto & code : codes) {
            bool is_taken = take(code);
            for (size_t i = 0; !is_taken && i < pool.size(); i++) {
                is_taken = take(pool[i]);
            }
            if (!is_taken) {
                throw std::invalid_argument(string_format("no single-token label left for %zu options", n_options));
            }
        }
    }

    bool d1_number_groups(const decision_question & question, std::vector<llama_tokens> & groups, double scale = 1.0) const { // server_decision_context::d1_number_groups
        groups.clear();
        for (const double value : decision_grid(question)) {
            const double n = std::nearbyint(value * scale);
            if (!is_close(n, value * scale, 1e-6) || std::fabs(n) > 1e15) {
                groups.clear();
                return false;
            }
            const std::string text = std::to_string((long long) n);
            const auto toks = common_tokenize(vocab, text, false, false);
            if (toks.size() != 1) {
                groups.clear();
                return false;
            }
            llama_tokens group = {toks[0]};
            const auto toks_space = common_tokenize(vocab, " " + text, false, false);
            if (toks_space.size() == 1 && toks_space[0] != toks[0]) {
                group.push_back(toks_space[0]);
            }
            groups.push_back(group);
        }
        return true;
    }

    // server_decision_context::d1_typed_text without media; caller text (unit,
    // option keys and descriptions) is marked as input spans so tokenize_prompt
    // keeps special tokens out of it (#109).
    rendered_prompt d1_typed_text(const decision_question & question, std::vector<size_t> * slot_ends = nullptr) const { // server_decision_context::d1_typed_text
        auto user = [&](const json & val) {
            return d1_break(py_text(val));
        };
        if (slot_ends != nullptr) {
            slot_ends->clear();
        }

        rendered_prompt out;
        if (question.type == QUESTION_NUMBER) {
            const std::string low  = string_format("%g", question.low);
            const std::string high = string_format("%g", question.high);
            const std::string step = string_format("%g", (question.high - question.low) / (question.n_values - 1));
            std::vector<llama_tokens> groups;
            out.append_template("\n\nEstimate from " + low + " to " + high);
            if (!question.unit.is_null()) {
                out.append_template(" ");
                out.append_input(user(question.unit));
            }
            if (d1_number_groups(question, groups)) {
                out.append_template(", in steps of " + step + ". Reply with the number only." + D1_ASSISTANT + d1_lead);
                return out;
            }
            std::vector<std::string> codes;
            d1_labels(grid_question(question), codes, groups);
            out.append_template(" on " + std::to_string(question.n_values) + " equally spaced values, step " + step + ": " +
                codes.front() + " is " + low + ", " + codes.back() + " is " + high + ". Reply with the code only." + D1_ASSISTANT + d1_lead);
            return out;
        }

        if (question.type == QUESTION_BOX || question.type == QUESTION_BOXES) {
            if (d1_edge_groups.empty()) {
                throw std::invalid_argument("this model does not support box questions");
            }
            // Box questions always require 1 image; this build has no libmtmd.
            check_box_media({ question });
            return out;
        }

        // question.multiple
        out.append_template("\n\nOptions:\n");
        std::vector<std::string> names;
        for (size_t i = 0; i < question.options.size(); i++) {
            const auto & opt = question.options[i];
            const std::string name = user(json(opt.key).dump_safe());
            if (i > 0) {
                out.append_template("\n");
            }
            out.append_input(name);
            out.append_template(": ");
            // python: the description, or the name if it is empty
            out.append_input(user(is_truthy(opt.description) ? opt.description : json(opt.key)));
            names.push_back(name);
        }
        out.append_template("\n\nReply with yes or no for each option." + D1_ASSISTANT + d1_lead);
        for (size_t i = 0; i < names.size(); i++) {
            if (i > 0) {
                out.append_template("\n");
            }
            out.append_input(names[i]);
            out.append_template(":");
            if (slot_ends != nullptr) {
                slot_ends->push_back(out.text.size());
            }
        }
        return out;
    }

    void d1_readout(const decision_question & question, std::vector<llama_tokens> & groups, std::vector<int32_t> & offsets) const { // server_decision_context::d1_readout
        std::vector<std::string> texts;
        groups.clear();
        offsets.clear();
        if (question.type == QUESTION_NUMBER) {
            if (!d1_number_groups(question, groups)) {
                d1_labels(grid_question(question), texts, groups);
            }
            offsets.assign(groups.size(), 0);
            return;
        }
        if (!is_typed(question)) {
            d1_labels(question, texts, groups);
            offsets.assign(groups.size(), 0);
            return;
        }

        // the other typed answers are read at the colon of each slot, after the assistant header
        std::vector<size_t> slot_ends;
        const rendered_prompt typed = d1_typed_text(question, &slot_ends);
        const size_t pos_tail = typed.text.rfind(D1_ASSISTANT);
        const std::string tail = typed.text.substr(pos_tail);
        const llama_tokens toks = tokenize_prompt(typed, pos_tail, typed.text.size());
        std::vector<size_t> ends; // the end of each token in tail
        std::string pieces;
        for (const llama_token tok : toks) {
            pieces += common_token_to_piece(vocab, tok, true);
            ends.push_back(pieces.size());
        }
        if (pieces != tail) {
            throw std::runtime_error("unexpected tokens of the decision prompt");
        }

        std::vector<llama_tokens> yes_no_groups;
        d1_labels(yes_no(), texts, yes_no_groups);
        for (size_t i = 0; i < slot_ends.size(); i++) {
            // the token of the colon, the rest of it is whitespace
            const size_t pos = slot_ends[i] - pos_tail;
            const size_t j = std::upper_bound(ends.begin(), ends.end(), pos - 1) - ends.begin();
            if (j >= toks.size() || tail[pos - 1] != ':' || tail.find_first_not_of(" \t\n", pos) < ends[j]) {
                throw std::runtime_error("unexpected tokens of the decision prompt");
            }
            groups.insert(groups.end(), yes_no_groups.begin(), yes_no_groups.end());
            offsets.insert(offsets.end(), yes_no_groups.size(), (int32_t) j - (int32_t) (toks.size() - 1));
        }
    }

    json render_options(const decision_question & question, size_t variant) const { // server_decision_context::render_options
        const size_t n_options = question.options.size();

        std::vector<std::string>  d1_texts;
        std::vector<llama_tokens> d1_groups;
        if (type == COMMON_DECISION_TYPE_LFM2_D1 || is_lfm3_d1()) {
            d1_labels(question, d1_texts, d1_groups);
        }
        // the second variant shows the options in the reverse order
        json options = json::array();
        for (size_t i = 0; i < n_options; i++) {
            const auto & opt = question.options[variant == 0 ? i : n_options - 1 - i];
            json option = json{
                {"key",         opt.key},
                {"description", opt.description},
            };
            if (type == COMMON_DECISION_TYPE_KEV) {
                option["key"] = kev_text(opt.key);
                if (!opt.description.is_null()) {
                    option["description"] = kev_text(opt.description);
                }
            }
            if (!label_texts.empty()) {
                option["label"] = label_texts[i];
            }
            if (!d1_texts.empty()) {
                option["label"] = d1_texts[i];
            }
            options.push_back(option);
        }
        return options;
    }

    // H2O_LIGHTNING: the input of the template, its texts are rendered as the reference shim does
    json render_h2o(const json & state, const decision_question & question) const { // server_decision_context::render_h2o
        // the instructions are JSON with an indent of 1, the descriptions are default JSON, the state is from prepare_state()
        const std::string instructions = py_lstrip(question.instructions.is_string() ?
                question.instructions.get<std::string>() : py_dumps(question.instructions, 1, ",", ": ", true));

        json options = json::array();
        for (size_t i = 0; i < question.options.size(); i++) {
            const auto & opt = question.options[i];
            json description; // null if not provided, the template has a default, except a score level that is shown as JSON null
            if (question.type == QUESTION_SCORE && opt.description.is_null()) {
                description = "null";
            } else if (!opt.description.is_null()) {
                description = h2o_quote(opt.description.is_string() ? opt.description.get<std::string>() : py_dumps(opt.description, -1, ", ", ": ", false));
            }
            const std::string key = h2o_quote(opt.key);

            // the user turn is stripped like Python's str.strip(), the template only trims ASCII whitespace
            // so the text that ends the turn is stripped here, a space keeps a description that is only whitespace
            if (i + 1 == question.options.size()) {
                const bool is_key = question.type == QUESTION_CHOICE && description.is_null();
                if (is_key || description.is_string()) {
                    const std::string text = is_key ? key : description.get<std::string>();
                    const std::string stripped = py_rstrip(text);
                    if (stripped != text) {
                        description = stripped.empty() ? " " : stripped;
                    }
                }
            }

            json option = json::object();
            option["label"]       = label_texts[i];
            option["key"]         = key;
            option["description"] = description;
            options.push_back(option);
        }

        json inp = json::object();
        inp["type"]         = question_type_name(question.type);
        inp["state"]        = state;
        inp["instructions"] = h2o_quote(instructions);
        inp["options"]      = options;
        return inp;
    }

    // ours: renders with the caller's text guarded, see caller_text_guard
    rendered_prompt run_template(const json & inp) const {
        std::vector<std::string> originals;
        const std::string nonce = llama_cpp_ex::random_nonce();
        const json guarded = protect_request(*guard, inp, nonce, originals);

        jinja::context jctx(tmpl->source());
        jinja::global_from_json(jctx, guarded, false);
        jinja::runtime runtime(jctx);
        const jinja::value results = runtime.execute(tmpl->prog);
        std::string text = jinja::runtime::gather_string_parts(results)->as_string().str();
        if (originals.empty()) {
            return {std::move(text), {}};
        }
        return rendered_prompt::from_pieces(llama_cpp_ex::restore_pieces({{std::move(text), false}}, nonce, originals));
    }

    // ours: as common_tokenize(vocab, text, false, true), except that no
    // special token comes from the caller's spans
    llama_tokens tokenize_prompt(const rendered_prompt & prompt, size_t begin, size_t end) const {
        return tokenize_pieces(prompt.pieces(begin, end));
    }

    // ours: as common_tokenize(vocab, <the pieces joined>, false, true), except
    // that no special token comes from the caller's pieces
    llama_tokens tokenize_pieces(const std::vector<llama_cpp_ex::prompt_piece> & pieces) const {
        return llama_cpp_ex::tokenize_pieces(vocab, *specials, pieces, false, llama_cpp_ex::input_policy::strict);
    }

    // ours: caller text alone, tokenized so that it produces no special token
    llama_tokens tokenize_caller(const std::string & text) const {
        return llama_cpp_ex::tokenize_pieces(vocab, *specials, {{text, true}}, false,
                                             llama_cpp_ex::input_policy::strict);
    }

    // server_decision_context::render with n_images == 0 (so is_audio == false)
    rendered_prompt render(
            const json & state,
            const std::vector<decision_question> & questions,
            const decision_question & question,
            size_t variant) const {
        // lfm3-d1: the template writes the prompt up to the instructions of a typed question, the rest is written here
        if (is_lfm3_d1() && is_typed(question)) {
            decision_question noul = yes_no();
            noul.instructions = question.instructions;
            rendered_prompt head = render(state, questions, noul, variant);
            if (!string_ends_with(head.text, d1_noul_tail)) {
                throw std::runtime_error("unexpected layout of the decision prompt");
            }
            head.truncate(head.text.size() - d1_noul_tail.size());
            head.append(d1_typed_text(question));
            return head;
        }

        // the template is given raw JSON values, it serializes the ones that are not strings
        // h2o-lightning: the template is given texts
        json inp = type == COMMON_DECISION_TYPE_H2O_LIGHTNING ? render_h2o(state, question) : json{
            {"id",           question.id},
            {"type",         question_type_name(question.type)},
            {"instructions", question.instructions},
            {"state",        state},
            {"options",      render_options(question, variant)},
        };

        // the nimble prompt lists all the questions of the request
        if (type == COMMON_DECISION_TYPE_NIMBLE) {
            inp["questions"] = json::array();
            for (const auto & q : questions) {
                inp["questions"].push_back(json{
                    {"id",           q.id},
                    {"type",         question_type_name(q.type)},
                    {"instructions", q.instructions},
                    {"options",      render_options(q, 0)},
                });
            }
        }

        // lev was trained with sorted keys
        if (type == COMMON_DECISION_TYPE_LEV) {
            inp = sort_keys(inp);
        }

        // the kev template only takes text
        if (type == COMMON_DECISION_TYPE_KEV) {
            inp["state"]        = kev_text(state);
            inp["instructions"] = kev_text(question.instructions);
        }

        // the input must not contain the marker of the options
        if (!text_marker.empty()) {
            inp = replace_text(inp, text_marker, " ");
        }

        // spoken questions are refused in parse_questions, so upstream's is_spoken branches never apply here
        if (is_lfm3_d1()) {
            // the d1 prompt writes the values of a question with python str()
            if (!inp["instructions"].is_string()) {
                inp["instructions"] = py_text(inp["instructions"]);
            }
            for (auto & opt : inp["options"]) {
                const json & desc = opt["description"];
                // a choice option without a description is written with its key
                const bool keep = desc.is_string() || desc.is_null() || (question.type == QUESTION_CHOICE && !is_truthy(desc));
                if (!keep) {
                    opt["description"] = py_text(desc);
                }
            }
            inp = escape_json(inp, [this](const std::string & text) { return d1_break(text); });
        }

        if (type == COMMON_DECISION_TYPE_LFM2_D1_OMNI) {
            inp = replace_text(escape_json(inp, escape_special_tokens), D1OMNI_MARKER, "<<d1omni ");
            inp["audio"]         = false;
            inp["sep"]           = D1OMNI_SEP;
            inp["mark_state"]    = D1OMNI_MARK_STATE;
            inp["mark_question"] = D1OMNI_MARK_QUESTION;
            inp["mark_option"]   = D1OMNI_MARK_OPTION;
        }

        inp["images"] = json::array();

        return run_template(inp);
    }

    // server_decision_context::fill_task without files
    decision_task fill_task(
            const json & state,
            const std::vector<decision_question> & questions,
            const decision_question & question,
            size_t variant) const {
        // each question has its own prompt, with the spans that the head reads
        if (type == COMMON_DECISION_TYPE_VLLM_DECISION2) {
            return fill_task_joint(state, { question });
        }
        if (type == COMMON_DECISION_TYPE_LFM2_D1_OMNI) {
            return fill_task_d1omni(state, questions, question, variant);
        }
        if (type == COMMON_DECISION_TYPE_NEMOTRON_DECISION) {
            return fill_task_nemotron(state, question);
        }

        decision_task task;
        const rendered_prompt prompt = render(state, questions, question, variant);

        if (type == COMMON_DECISION_TYPE_OPENJEV || type == COMMON_DECISION_TYPE_GRANITE_SWITCH || type == COMMON_DECISION_TYPE_LEV || type == COMMON_DECISION_TYPE_NIMBLE || type == COMMON_DECISION_TYPE_PPLX_DECIDER || type == COMMON_DECISION_TYPE_VLLM_D3 ||
            type == COMMON_DECISION_TYPE_H2O_LIGHTNING) {
            // lev reads the ratings of a noul question at its first labels, not at the digits
            task.labels.assign(labels.begin(), labels.begin() + n_outputs(question));
        }
        // lfm3-d1: the position of each output from the last token
        std::vector<int32_t> offsets;
        if (type == COMMON_DECISION_TYPE_LFM2_D1 || is_lfm3_d1()) {
            std::vector<llama_tokens> groups;
            d1_readout(question, groups, offsets);
            for (const auto & group : groups) {
                task.labels.insert(task.labels.end(), group.begin(), group.end());
                task.label_groups.push_back(group.size());
            }
        }

        llama_tokens tokens = tokenize_prompt(prompt, 0, prompt.text.size());
        if (type == COMMON_DECISION_TYPE_LAYA) {
            fill_task_laya(tokens, question, task);
        }
        if (type == COMMON_DECISION_TYPE_KEV) {
            // an option is read at its end token, the question at the last token
            for (size_t i = 0; i < tokens.size(); i++) {
                if (tokens[i] == token_marker) {
                    task.markers.push_back(i);
                }
            }
            if (task.markers.size() != question.options.size()) {
                throw std::runtime_error("unexpected layout of the decision prompt");
            }
            task.pointer = tokens.size() - 1;
        }
        task.tokens = std::move(tokens);
        if (is_lfm3_d1()) {
            for (const int32_t offset : offsets) {
                task.label_pos.push_back((int32_t) task.tokens.size() - 1 + offset);
            }
            check_box_media({ question });
        }
        return task;
    }

    // server_decision_context::fill_task_nemotron; caller text goes through
    // caller_text_guard + tokenize_pieces(strict) instead of upstream's
    // control-only fallback, keeping each prompt part's tokenization boundary
    // identical to upstream when no special-token text is present.
    decision_task fill_task_nemotron(const json & state, const decision_question & question) const {
        decision_task task;
        json options = json::array();
        for (size_t i = 0; i < question.options.size(); ++i) {
            const auto & opt = question.options[i];
            options.push_back(json{{"code", label_texts[i]}, {"label", opt.key}, {"meaning", opt.description}});
        }
        llama_tokens tokens;
        const auto append_part = [&](const char * part_name, std::string content) {
            // Transformers removes its private marking characters from user input.
            constexpr const char * control_token_start = "\xF3\xB0\x80\x80"; // U+F0000
            constexpr const char * control_token_end   = "\xF3\xB0\x80\x81"; // U+F0001
            string_replace_all(content, control_token_start, "");
            string_replace_all(content, control_token_end, "");

            std::vector<std::string> originals;
            const std::string nonce = llama_cpp_ex::random_nonce();
            std::string guarded = guard->protect(content, nonce, originals);

            autoparser::generation_params inputs;
            inputs.extra_context = {{"decision_content", std::move(guarded)}, {"decision_part", part_name}};
            const auto prompt = common_chat_template_direct_apply(*tmpl, inputs);
            for (const auto & part : prompt.parts) {
                std::vector<llama_cpp_ex::prompt_piece> pieces;
                if (originals.empty()) {
                    pieces.push_back({part.text, part.is_input()});
                } else {
                    pieces = llama_cpp_ex::restore_pieces({{part.text, part.is_input()}}, nonce, originals);
                }
                const auto part_tokens = tokenize_pieces(pieces);
                tokens.insert(tokens.end(), part_tokens.begin(), part_tokens.end());
            }
        };

        auto prefix = py_dumps(json{{"state", state}}, -1, ", ", ": ", false);
        auto suffix = py_dumps(json{{"question", question.instructions}, {"options", std::move(options)}}, -1, ", ", ": ", false);
        prefix.pop_back();          // leave the outer JSON object open
        suffix.replace(0, 1, ", ");
        if (token_sep == LLAMA_TOKEN_NULL) {
            append_part("full", prefix + suffix);
        } else {
            append_part("state", std::move(prefix));
            tokens.push_back(token_sep);
            append_part("question", std::move(suffix));
            if (std::count(tokens.begin(), tokens.end(), token_sep) != 1) {
                throw std::runtime_error("decision prompt requires a single state-end token");
            }
        }
        if (tokens.empty() || tokens.back() != token_marker || std::count(tokens.begin(), tokens.end(), token_marker) != 1) {
            throw std::runtime_error("decision prompt requires a single trailing mask token");
        }
        if (tokens.size() > max_input_tokens) {
            throw std::invalid_argument(string_format("decision prompt exceeds the model limit of %zu tokens", max_input_tokens));
        }
        task.labels.assign(labels.begin(), labels.begin() + question.options.size());
        task.tokens = std::move(tokens);
        return task;
    }

    // the prompt is: [cls] question [sep] ([marker] option)* [sep] state [sep]
    // options and question are cut to fit max_head_tokens, the same way the model was trained
    void fill_task_laya(llama_tokens & tokens, const decision_question & question, decision_task & task) const { // server_decision_context::fill_task_laya
        const size_t n_options = question.options.size();

        std::vector<size_t> markers;
        for (size_t i = 0; i < tokens.size(); i++) {
            if (tokens[i] == token_marker) {
                markers.push_back(i);
            }
        }
        const auto invalid = std::runtime_error("unexpected layout of the decision prompt");
        if (markers.size() != n_options || markers[0] < 2 || tokens[markers[0] - 1] != token_sep || tokens.back() != token_sep) {
            throw invalid;
        }
        const size_t head_end = markers[0] - 1;
        const size_t opts_end = std::find(tokens.begin() + markers.back(), tokens.end(), token_sep) - tokens.begin();
        if (opts_end + 1 >= tokens.size()) {
            throw invalid;
        }

        // marker + text of each option
        std::vector<llama_tokens> options;
        size_t n_options_tokens = 0;
        auto set_max = [&](size_t n_max) {
            n_options_tokens = 0;
            for (auto & opt : options) {
                opt.resize(std::min(opt.size(), n_max));
                n_options_tokens += opt.size();
            }
        };
        for (size_t i = 0; i < n_options; i++) {
            const size_t end = i + 1 < n_options ? markers[i + 1] : opts_end;
            options.emplace_back(tokens.begin() + markers[i], tokens.begin() + end);
        }
        set_max(max_option_tokens + 1);
        if (n_options_tokens + 16 > max_head_tokens) {
            // too many or too long options, shrink them evenly
            set_max(std::max((size_t) 4, (max_head_tokens - std::min(max_head_tokens, (size_t) 16)) / n_options));
        }
        const size_t n_question_max = std::max((size_t) 8, max_head_tokens - std::min(max_head_tokens, n_options_tokens));

        llama_tokens out;
        out.push_back(tokens[0]);
        out.insert(out.end(), tokens.begin() + 1, tokens.begin() + std::min(head_end, 1 + n_question_max));
        out.push_back(token_sep);
        for (const auto & opt : options) {
            task.markers.push_back(out.size());
            out.insert(out.end(), opt.begin(), opt.end());
        }
        out.insert(out.end(), tokens.begin() + opts_end, tokens.end());
        tokens = std::move(out);

        // the output has one score per question type
        task.column = question.type;
    }

    // server_decision_context::fill_task_d1omni without files: no media
    // prefix, so the text gets the whole D1OMNI_MAX_TOKENS budget.
    // each piece is cut to its budget as the model was trained (d1-omni prompt.py: encode), the state gets the room that is left
    decision_task fill_task_d1omni(
            const json & state,
            const std::vector<decision_question> & questions,
            const decision_question & question,
            size_t variant) const {
        decision_task task;
        const auto invalid = std::runtime_error("unexpected layout of the decision prompt");

        // with no files the media markers before the first separator are empty
        const rendered_prompt prompt = render(state, questions, question, variant);
        const auto pieces = prompt.split(D1OMNI_SEP);
        if (pieces.empty() || pieces[0].first != pieces[0].second) {
            throw invalid;
        }

        const size_t n_max = D1OMNI_MAX_TOKENS;

        // the options get max(96, min(24 n + 32, max / 2)) tokens, shared evenly
        const int64_t n_options      = question.options.size();
        const int64_t n_budget       = std::max<int64_t>(96, std::min<int64_t>(24 * n_options + 32, n_max / 2));
        const int64_t n_option_max   = std::max<int64_t>(2, (n_budget - 3 * n_options) / n_options);
        const int64_t n_question_max = std::max<int64_t>(16, n_budget);

        llama_tokens head;  // before the state
        llama_tokens body;  // the state
        llama_tokens tail;  // after the state
        bool has_state = false;
        for (size_t i_piece = 1; i_piece < pieces.size(); i_piece++) {
            auto [begin, end] = pieces[i_piece];
            int64_t n_piece_max = -1;
            bool is_state = false;
            if (prompt.starts_with(begin, end, D1OMNI_MARK_STATE)) {
                begin   += D1OMNI_MARK_STATE.size();
                is_state = true;
            } else if (prompt.starts_with(begin, end, D1OMNI_MARK_QUESTION)) {
                begin += D1OMNI_MARK_QUESTION.size();
                n_piece_max = n_question_max;
            } else if (prompt.starts_with(begin, end, D1OMNI_MARK_OPTION)) {
                begin += D1OMNI_MARK_OPTION.size();
                n_piece_max = n_option_max;
            }

            llama_tokens tokens = tokenize_prompt(prompt, begin, end);
            if (n_piece_max >= 0 && (int64_t) tokens.size() > n_piece_max) {
                tokens.resize(n_piece_max);
            }

            if (is_state) {
                if (has_state) {
                    throw invalid;
                }
                body      = std::move(tokens);
                has_state = true;
            } else {
                llama_tokens & dst = has_state ? tail : head;
                dst.insert(dst.end(), tokens.begin(), tokens.end());
            }
        }
        if (!has_state) {
            throw invalid;
        }

        const size_t n_room = n_max - std::min(n_max, head.size() + tail.size());
        body.resize(std::min(body.size(), n_room));

        llama_tokens tokens = std::move(head);
        tokens.insert(tokens.end(), body.begin(), body.end());
        tokens.insert(tokens.end(), tail.begin(), tail.end());
        tokens.resize(std::min(tokens.size(), n_max));

        for (size_t i = 0; i < tokens.size(); i++) {
            if (tokens[i] == token_marker) {
                task.markers.push_back(i);
            }
        }
        if ((int64_t) task.markers.size() != n_options) {
            throw std::invalid_argument("the options do not fit in the context");
        }

        // the output has one score per question type
        task.column = question.type;
        task.tokens = std::move(tokens);
        return task;
    }

    // lfm3-d1: the end of each set of questions packed in one prompt, empty if each question has its own prompt
    std::vector<size_t> split_sets(
            const std::vector<decision_question> & questions,
            const decision_params & params,
            const std::vector<size_t> & n_tokens = {},
            size_t n_ubatch = 0) const { // server_decision_context::split_sets
        if (!is_lfm3_d1()) {
            return {};
        }
        // the logits of a prompt are kept for at most COMMON_DECISION_LFM3_D1_MAX_OUTPUTS positions
        auto n_max_positions = [&](size_t set_size) {
            size_t n_max = 0;
            for (size_t i = 0; i < questions.size(); i += set_size) {
                size_t n = 0;
                for (size_t j = i; j < std::min(questions.size(), i + set_size); j++) {
                    n += n_positions(questions[j]);
                }
                n_max = std::max(n_max, n);
            }
            return n_max;
        };
        auto fits_ubatch = [&](size_t set_size) {
            for (size_t i = 0; i < questions.size() && !n_tokens.empty(); i += set_size) {
                size_t n = n_tokens[0];
                for (size_t j = i; j < std::min(questions.size(), i + set_size); j++) {
                    n += n_tokens[j + 1];
                }
                if (n > n_ubatch) {
                    return false;
                }
            }
            return true;
        };
        // the largest set size that fits, so that the answers are the ones of the reference with this set size
        size_t set_size = params.set_size > 0 ? params.set_size : COMMON_DECISION_LFM3_D1_SET_SIZE;
        while (set_size > 1 && n_max_positions(set_size) > COMMON_DECISION_LFM3_D1_MAX_OUTPUTS) {
            if (params.set_size > 0) {
                throw std::invalid_argument(string_format("the questions of a set are read at more than %d positions, use a smaller \"set_size\"", COMMON_DECISION_LFM3_D1_MAX_OUTPUTS));
            }
            set_size--;
        }
        while (params.set_size == 0 && set_size > 1 && !fits_ubatch(set_size)) {
            set_size--;
        }

        std::vector<size_t> ends;
        for (size_t i = set_size; i < questions.size(); i += set_size) {
            ends.push_back(i);
        }
        ends.push_back(questions.size());
        return ends;
    }

    // server_decision_context::fill_task_set without files (no media markers
    // in the head). Upstream tokenizes the tail of each lone prompt with
    // common_tokenize(vocab, text, false, true); this keeps it as template and
    // caller pieces and tokenizes it through tokenize_pieces.
    decision_task fill_task_set(const json & state, const std::vector<decision_question> & questions) const {
        if (questions.empty()) {
            throw std::runtime_error("no decision question to pack");
        }

        auto suffix = [&](const decision_question & question) {
            const rendered_prompt lone = render(json(), questions, question, 0);
            if (!string_starts_with(lone.text, D1_HEAD)) {
                throw std::runtime_error("unexpected layout of the decision prompt");
            }
            return lone.pieces(D1_HEAD.size(), lone.text.size());
        };

        // the first question is its lone prompt
        decision_task task = fill_task(state, questions, questions[0], 0);
        const llama_tokens first = tokenize_pieces(suffix(questions[0]));
        // the group of the first question must be the end of its prompt, the tokenizer must not merge across it
        const size_t n_first = first.size();
        if (n_first >= task.tokens.size()) {
            throw std::runtime_error("unexpected layout of the decision prompt");
        }
        for (size_t i = 0; i < n_first; i++) {
            if (task.tokens[task.tokens.size() - n_first + i] != first[i]) {
                throw std::runtime_error("unexpected layout of the decision prompt");
            }
        }
        task.attn_scope.assign(task.tokens.size(), 0);
        std::fill(task.attn_scope.end() - n_first, task.attn_scope.end(), 1);

        for (size_t k = 1; k < questions.size(); k++) {
            std::vector<llama_cpp_ex::prompt_piece> pieces;
            if (!state.is_null()) {
                pieces.push_back({D1_HEADER, false});
            }
            const auto tail = suffix(questions[k]);
            pieces.insert(pieces.end(), tail.begin(), tail.end());
            for (const llama_token token : tokenize_pieces(pieces)) {
                task.tokens.push_back(token);
            }
            task.attn_scope.resize(task.tokens.size(), k + 1);

            std::vector<llama_tokens> groups;
            std::vector<int32_t>      offsets;
            d1_readout(questions[k], groups, offsets);
            for (size_t i = 0; i < groups.size(); i++) {
                task.labels.insert(task.labels.end(), groups[i].begin(), groups[i].end());
                task.label_groups.push_back(groups[i].size());
                task.label_pos.push_back((int32_t) task.tokens.size() - 1 + offsets[i]);
            }
        }
        check_box_media(questions);
        return task;
    }

    // server_decision_context::fill_task_joint without files
    decision_task fill_task_joint(const json & state, const std::vector<decision_question> & questions) const {
        decision_task task;

        json inp_questions = json::array();
        for (const auto & question : questions) {
            json options = json::array();
            for (const auto & opt : question.options) {
                options.push_back(json{
                    {"key",         opt.key},
                    {"description", opt.description},
                });
            }
            inp_questions.push_back(json{
                {"id",           question.id},
                {"type",         question_type_name(question.type)},
                {"instructions", question.instructions},
                {"options",      options},
            });
        }

        // the template is given raw JSON values with sorted keys, and no marker in the input
        json inp = json{
            {"state",     state},
            {"questions", inp_questions},
        };
        inp = replace_text(sort_keys(inp), CLEF_MARKER, "<<clef ");

        inp["images"]        = json::array();
        inp["sep"]           = CLEF_SEP;
        inp["mark_question"] = CLEF_MARK_QUESTION;
        inp["mark_option"]   = CLEF_MARK_OPTION;

        const rendered_prompt prompt = run_template(inp);

        const auto invalid = std::runtime_error("unexpected layout of the decision prompt");

        // the model was trained with the pieces tokenized one by one
        const auto pieces = prompt.split(CLEF_SEP);

        size_t i_question = 0;
        size_t n_scores   = 0;
        for (size_t i_piece = 0; i_piece < pieces.size(); i_piece++) {
            auto [begin, end] = pieces[i_piece];
            llama_pool_span_type span_type = LLAMA_POOL_SPAN_TYPE_DEFAULT;
            if (prompt.starts_with(begin, end, CLEF_MARK_QUESTION)) {
                begin += CLEF_MARK_QUESTION.size();
                if (i_question >= questions.size()) {
                    throw invalid;
                }
                switch (questions[i_question++].type) {
                    case QUESTION_NOUL:   span_type = LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL;   break;
                    case QUESTION_CHOICE: span_type = LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE; break;
                    case QUESTION_SCORE:  span_type = LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE;  break;
                    case QUESTION_NUMBER:
                    case QUESTION_BOX:
                    case QUESTION_BOXES:  throw invalid;
                }
            } else if (prompt.starts_with(begin, end, CLEF_MARK_OPTION)) {
                begin += CLEF_MARK_OPTION.size();
                span_type = LLAMA_POOL_SPAN_TYPE_DECISION_OPTION;
                n_scores++;
            }

            const llama_tokens piece_tokens = tokenize_prompt(prompt, begin, end);
            if (span_type != LLAMA_POOL_SPAN_TYPE_DEFAULT && piece_tokens.empty()) {
                throw std::invalid_argument("the instructions and the options of a question must not be empty");
            }
            task.tokens.insert(task.tokens.end(), piece_tokens.begin(), piece_tokens.end());

            int32_t span = 0;
            if (span_type != LLAMA_POOL_SPAN_TYPE_DEFAULT) {
                task.span_types.push_back(span_type);
                span = task.span_types.size();
            }
            task.span.resize(task.tokens.size(), span);
        }

        size_t n_options = 0;
        for (const auto & question : questions) {
            n_options += question.options.size();
        }
        if (i_question != questions.size() || n_scores != n_options) {
            throw invalid;
        }
        if (n_spans_max > 0 && task.span_types.size() > n_spans_max) {
            throw std::invalid_argument(string_format("too many questions and options (%zu), the maximum is %u",
                task.span_types.size(), n_spans_max));
        }
        return task;
    }

    //
    // answer
    //

    float get_temperature(const decision_question & question) const { // server_decision_context::get_temperature
        const size_t n = question.options.size();
        const std::string type_name = question_type_name(question.type);

        // the temperature can depend on the number of options, the buckets are the ones used to fit it
        std::string bucket;
        if (type == COMMON_DECISION_TYPE_LEV) {
            bucket = n <= 8 ? "small" : n <= 26 ? "mid" : "large";
        } else {
            bucket = n <= 2 ? "2" : n <= 5 ? "3_5" : n <= 10 ? "6_10" : "11";
        }

        for (const auto & name : {type_name + "." + bucket, type_name}) {
            const auto it = temperatures.find(name);
            if (it != temperatures.end()) {
                return it->second;
            }
        }
        return 1.0f;
    }

    // server_decision_context::format_answer with has_media == false, so
    // lfm2-d1-omni keeps its calibrated temperatures (upstream uses 1.0 for
    // media) and a model's "image" temperature is never used
    json format_answer(
            const decision_question & question,
            const std::vector<std::vector<float>> & scores,
            const decision_params & params = {}) const { // server_decision_context::format_answer
        const size_t n = n_outputs(question);
        if (scores.size() != n_variants(question)) {
            throw std::runtime_error("decision result does not match the number of variants");
        }

        // lfm3-d1: a typed answer is read without temperature, then through its calibration table (d1 api.py)
        if (is_typed(question)) {
            const auto & s = scores[0];
            if (s.size() != n) {
                throw std::runtime_error("decision result does not match the number of options");
            }
            if (std::any_of(s.begin(), s.end(), [](float v) { return std::isnan(v) || v == INFINITY; })) {
                throw std::runtime_error("the model could not evaluate the decision");
            }
            auto get_table = [&](const std::string & name) {
                const auto it = calibration.find(name);
                return it == calibration.end() ? std::vector<std::pair<double, double>>() : it->second;
            };

            if (question.multiple) {
                const auto table = get_table("multiple");
                json choices       = json::array();
                json probabilities = json::object();
                for (size_t i = 0; i < question.options.size(); i++) {
                    const double p = decision_through(table, 1.0 / (1.0 + std::exp((double) s[2 * i + 1] - s[2 * i])));
                    if (p >= 0.5) {
                        choices.push_back(question.options[i].key);
                    }
                    probabilities[question.options[i].key] = p;
                }
                return json{
                    {"type",          "choice"},
                    {"choices",       choices},
                    {"probabilities", probabilities},
                };
            }

            // QUESTION_NUMBER: the quantiles are read at the levels the table gives (d1 grid.py)
            auto table = get_table("estimate");
            for (auto & knot : table) {
                std::swap(knot.first, knot.second);
            }
            const std::vector<double> probs  = decision_softmax(s.data(), n);
            const std::vector<double> values = decision_grid(question);
            const double levels[3] = { decision_through(table, 0.1), decision_through(table, 0.5), decision_through(table, 0.9) };
            double quantiles[3] = { values.back(), values.back(), values.back() };
            bool   is_set[3]    = { false, false, false };
            double mass = 0.0;
            for (size_t i = 0; i < n; i++) {
                mass += probs[i];
                for (size_t k = 0; k < 3; k++) {
                    if (!is_set[k] && mass >= levels[k]) {
                        quantiles[k] = values[i];
                        is_set[k]    = true;
                    }
                }
            }
            return json{
                {"type",     "number"},
                {"number",   quantiles[1]},
                {"interval", json::array({quantiles[0], quantiles[2]})},
                {"unit",     question.unit},
            };
        }

        // softmax over the outputs of each variant, then the average of the variants
        const float temperature = get_temperature(question);
        std::vector<double> probs(n, 0.0);
        for (size_t v = 0; v < scores.size(); v++) {
            const auto & s = scores[v];
            if (s.size() != n) {
                throw std::runtime_error("decision result does not match the number of options");
            }
            // a joint head returns NaN if it could not use the spans; +inf would make the softmax NaN
            if (std::any_of(s.begin(), s.end(), [](float v) { return std::isnan(v) || v == INFINITY; })) {
                throw std::runtime_error("the model could not evaluate the decision");
            }
            std::vector<double> logits(s.begin(), s.end());
            if (question.type == QUESTION_SCORE && score_bias.count(n) > 0) {
                for (size_t i = 0; i < n; i++) {
                    logits[i] += score_bias.at(n)[i];
                }
            }
            const double logit_max = *std::max_element(logits.begin(), logits.end());
            std::vector<double> p(n);
            double sum = 0.0;
            for (size_t i = 0; i < n; i++) {
                p[i] = std::exp((logits[i] - logit_max) / temperature);
                sum += p[i];
            }
            for (size_t i = 0; i < n; i++) {
                // the second variant is in the reverse order
                probs[v == 0 ? i : n - 1 - i] += p[i] / sum / scores.size();
            }
        }

        json answer = json{{"type", question_type_name(question.type)}};

        if (question.type == QUESTION_NOUL) {
            if (type == COMMON_DECISION_TYPE_LEV) {
                double expected = 0.0;
                for (size_t i = 0; i < n; i++) {
                    expected += probs[i] * i / (n - 1);
                }
                answer["noul"] = expected;
                return answer;
            }
            for (size_t i = 0; i < n; i++) {
                if (question.options[i].key == "true") {
                    answer["noul"] = probs[i];
                }
            }
            return answer;
        }

        json probabilities = json::object();
        for (size_t i = 0; i < n; i++) {
            probabilities[question.options[i].key] = probs[i];
        }

        if (question.type == QUESTION_CHOICE) {
            size_t best = std::max_element(probs.begin(), probs.end()) - probs.begin();
            // lfm3-d1: the "I don't know" option if the best other option has less than abstain_below of their mass (d1 api.py choice_index)
            const int abstain = params.abstain_below > 0.0 ? abstain_option(question, py_text) : -1;
            if (abstain >= 0) {
                double total = 0.0;
                double p_max = 0.0;
                for (size_t i = 0; i < n; i++) {
                    if ((int) i != abstain) {
                        total += probs[i];
                        p_max  = std::max(p_max, probs[i]);
                    }
                }
                if (total <= 0.0 || p_max < params.abstain_below * total) {
                    best = abstain;
                }
            }
            answer["choice"]        = question.options[best].key;
            answer["probabilities"] = probabilities;
            answer["confidence"]    = abstain >= 0 ? probs[best] : get_confidence(question.type, probs);
        } else {
            double expected = 0.0;
            json legend = json::object();
            for (size_t i = 0; i < n; i++) {
                expected += i * probs[i];
                const json & description = question.options[i].description;
                legend[question.options[i].key] = canonical_legend && !description.is_string() ? json(sort_keys(description).dump()) : description;
            }
            // lfm3-d1: by default the median level, the first whose cumulative probability reaches one half (d1 api.py score_level)
            if (is_lfm3_d1() && params.score_readout == "median") {
                double mass = 0.0;
                size_t level = n - 1;
                for (size_t i = 0; i < n && mass < 0.5; i++) {
                    mass += probs[i];
                    level = i;
                }
                expected = (double) level;
            } else if (is_lfm3_d1() && params.score_readout == "argmax") {
                expected = (double) (std::max_element(probs.begin(), probs.end()) - probs.begin());
            }
            answer["score"]         = expected;
            answer["legend"]        = legend;
            answer["probabilities"] = probabilities;
            answer["confidence"]    = get_confidence(question.type, probs);
        }
        return answer;
    }

    double get_confidence(question_type qtype, const std::vector<double> & probs) const { // server_decision_context::get_decision_confidence
        if (type == COMMON_DECISION_TYPE_VLLM_DECISION2 || type == COMMON_DECISION_TYPE_VLLM_D3) {
            return confidence_entropy(probs);
        }
        // lfm3-d1: the probability of the answer (d1 api.py)
        if (is_lfm3_d1()) {
            return *std::max_element(probs.begin(), probs.end());
        }
        switch (qtype) {
            case QUESTION_CHOICE: return confidence_choice(probs);
            case QUESTION_SCORE:  return confidence_score(probs);
            case QUESTION_NOUL:
            case QUESTION_NUMBER:
            case QUESTION_BOX:
            case QUESTION_BOXES:  break;
        }
        throw std::runtime_error("no confidence for this question type");
    }

    //
    // evaluation
    //
    // Replaces upstream's slots. Upstream runs the tasks of a request on
    // n_parallel slots and shares a prompt prefix by evaluating it on one slot
    // and seq_cp'ing it to the others (server_decision_group_tasks,
    // server_slot::copy_prompt_to). This runs them one after another on one
    // context: the shared prefix is decoded once on seq 0 and copied to seq 1
    // for each task. A whole-sequence copy works on recurrent and hybrid
    // memory too, where a partial seq_rm back to the prefix would not.
    //

    // The positions that must come out of the last batch of a task, as
    // upstream's batch layout rules (server-context.cpp, "the outputs of a
    // decision are read from one batch"): the last token for label readouts,
    // everything from the first read position for embedding readouts, and the
    // whole prompt for the models that read every position (laya and
    // lfm2-d1-omni score markers anywhere in it; clef's joint head reads the
    // whole batch).
    int32_t first_output(const decision_task & task) const {
        if (type == COMMON_DECISION_TYPE_LAYA || is_joint() || type == COMMON_DECISION_TYPE_LFM2_D1_OMNI) {
            return 0;
        }
        if (!task.label_pos.empty()) {
            // Only the explicit label_pos positions are read (not every token after the first one).
            return (int32_t) task.tokens.size();
        }
        if (!task.labels.empty()) {
            return (int32_t) task.tokens.size() - 1;
        }
        return task.pos_first();
    }

    // The position from which the prompt must be in the last batch: the first
    // output, or the whole prompt over a non-causal or memoryless context
    // (laya, lfm2-d1-omni, vllm-d3, lfm3-d1), whose tokens only attend within
    // their batch (server_slot::can_split).
    int32_t first_batched(const decision_task & task) const {
        if (llama_get_memory(ctx) == nullptr || !llama_get_causal_attn(ctx)) {
            return 0;
        }
        if (!task.label_pos.empty()) {
            return task.label_pos.front();
        }
        return first_output(task);
    }

    void check_fits(const decision_task & task) const {
        const int32_t n_tokens = (int32_t) task.tokens.size();
        const int32_t n_ctx    = (int32_t) llama_n_ctx(ctx);
        const int32_t n_batch  = (int32_t) llama_n_batch(ctx);
        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx);

        if (n_tokens == 0) {
            throw std::runtime_error("the decision prompt is empty");
        }
        if (n_tokens > n_ctx) {
            throw std::invalid_argument(string_format(
                "the prompt (%d tokens) does not fit in the context, increase n_ctx (current: %d)", n_tokens, n_ctx));
        }
        if (first_batched(task) == 0) {
            const int32_t n_max = std::min(n_batch, n_ubatch);
            if (n_tokens > n_max) {
                throw std::invalid_argument(string_format(
                    "the prompt (%d tokens) must be evaluated in one batch, increase n_batch and n_ubatch (current: %d)", n_tokens, n_max));
            }
            return;
        }
        const int32_t n_read = n_tokens - first_batched(task);
        if (n_read > n_batch) {
            throw std::invalid_argument(string_format(
                "the question and its options (%d tokens) are too large to process. "
                "increase the batch size (current batch size: %d)", n_read, n_batch));
        }
    }

    // Decodes tokens [from, to) of `task` on `seq`, at positions equal to their
    // index. Every position from `batch_from` on lands in the last batch
    // (check_fits guarantees they fit in one). Every position from `out_from`
    // (>= batch_from) on is an output, so is the answer of each packed question
    // (label_pos), and every position is for the types that read embeddings:
    // upstream's server_task::need_embd, and what llama_decode forces anyway
    // when embeddings are on. Returns the position of the first entry of that
    // last batch.
    int32_t decode(const decision_task & task, int32_t from, int32_t to, llama_seq_id seq, int32_t batch_from, int32_t out_from) {
        const int32_t n_batch = (int32_t) llama_n_batch(ctx);
        const int32_t last    = std::max(from, std::min(batch_from, to - n_batch));

        auto run = [&](int32_t off, int32_t end) {
            batch.clear();
            for (int32_t i = off; i < end; i++) {
                // label_pos is non-decreasing: the first question's outputs, then each packed one's
                const bool output = reads_embeddings() || i >= out_from ||
                                    std::binary_search(task.label_pos.begin(), task.label_pos.end(), i);
                batch.add(task.tokens[i], i, seq, output);
                if (!task.span.empty() && task.span[i] != 0) {
                    batch.tokens.back().span      = task.span[i];
                    batch.tokens.back().span_type = task.span_types[task.span[i] - 1];
                }
                if (!task.attn_scope.empty()) {
                    batch.tokens.back().attn_scope = task.attn_scope[i];
                }
            }
            const int32_t ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                throw std::runtime_error(string_format("decision decode failed with code: %d", ret));
            }
        };

        for (int32_t off = from; off < last; off += n_batch) {
            run(off, std::min(last, off + n_batch));
        }
        run(last, to);
        return last;
    }

    // server_context::send_decision: the raw scores of one evaluated task
    std::vector<float> read_scores(const decision_task & task, int32_t batch_start) const {
        const int32_t n_tokens = (int32_t) task.tokens.size();
        std::vector<float> scores;

        if (!task.labels.empty()) {
            const int32_t n_vocab = llama_vocab_n_tokens(vocab);
            const size_t  n_out   = task.label_groups.empty() ? task.labels.size() : task.label_groups.size();
            if (!task.label_pos.empty() && task.label_pos.size() != n_out) {
                throw std::runtime_error("decision label positions do not match the outputs");
            }
            size_t i = 0;
            for (size_t o = 0; o < n_out; o++) {
                const int32_t pos = task.label_pos.empty() ? n_tokens - 1 : task.label_pos[o];
                const float * logits = pos >= batch_start ? llama_get_logits_ith(ctx, pos - batch_start) : nullptr;
                if (logits == nullptr) {
                    throw std::runtime_error("failed to get logits");
                }
                const size_t n = task.label_groups.empty() ? 1 : task.label_groups[o];
                if (n == 0 || i + n > task.labels.size()) {
                    throw std::runtime_error("decision label groups do not match the labels");
                }
                float score = -INFINITY;
                for (size_t j = i; j < i + n; j++) {
                    if (task.labels[j] < 0 || task.labels[j] >= n_vocab) {
                        throw std::runtime_error("decision label is outside the vocabulary");
                    }
                    score = std::max(score, logits[task.labels[j]]);
                }
                scores.push_back(score);
                i += n;
            }
            return scores;
        }

        const int32_t out_from = first_output(task);
        auto get_embd = [&](int32_t pos) -> const float * {
            return pos >= out_from && pos < n_tokens ? llama_get_embeddings_ith(ctx, pos - batch_start) : nullptr;
        };

        // Joint heads return one score per option span, in template order.
        for (size_t i = 0; i < task.span_types.size(); i++) {
            if (task.span_types[i] != LLAMA_POOL_SPAN_TYPE_DECISION_OPTION) {
                continue;
            }
            const float * embd = llama_get_embeddings_pool_span(ctx, i + 1);
            if (embd == nullptr) {
                throw std::runtime_error("failed to get embeddings");
            }
            scores.push_back(embd[0]);
        }

        const int32_t n_embd_out = llama_model_n_embd_out(model);
        const int32_t n_pointer  = n_embd_out / 2;
        const float * embd_q = task.pointer >= 0 ? get_embd(task.pointer) : nullptr;
        if (task.column < 0 || task.column >= n_embd_out) {
            throw std::runtime_error("decision output column is outside the embeddings");
        }

        for (const int32_t marker : task.markers) {
            const float * embd = get_embd(marker);
            if (embd == nullptr || (task.pointer >= 0 && embd_q == nullptr)) {
                throw std::runtime_error("failed to get embeddings, the question and its options must fit in one batch");
            }
            if (task.pointer < 0) {
                scores.push_back(embd[task.column]);
                continue;
            }
            float dot = 0.0f;
            for (int32_t i = 0; i < n_pointer; i++) {
                dot += embd_q[i] * embd[n_pointer + i];
            }
            scores.push_back(dot / sqrtf((float) n_pointer));
        }
        return scores;
    }

    // Tokens every task starts with, capped so each task keeps at least one
    // token of its own and stops at its first read position
    // (server_decision_group_tasks, #30710), and so no output of the last batch
    // falls inside the prefix.
    int32_t shared_prefix(const std::vector<decision_task> & tasks) const {
        if (!can_share_prompt() || tasks.size() < 2 || llama_n_seq_max(ctx) < 2) {
            return 0;
        }
        const llama_tokens & first = tasks[0].tokens;
        size_t n_shared = first.size() - 1;
        for (const auto & task : tasks) {
            size_t n_common = 0;
            while (n_common < n_shared && n_common < task.tokens.size() && task.tokens[n_common] == first[n_common]) {
                n_common++;
            }
            n_shared = std::min({n_shared, n_common, task.tokens.size() - 1});
            // upstream casts pos_first() to size_t, so -1 (nothing read) caps nothing
            if (task.pos_first() >= 0) {
                n_shared = std::min(n_shared, (size_t) task.pos_first());
            }
            n_shared = std::min(n_shared, (size_t) first_batched(task));
        }
        return (int32_t) n_shared;
    }

    llama_tokens cached_seq0;
    bool cached_seq0_embeddings = false;

    static size_t common_prefix_len(const llama_tokens & a, const llama_tokens & b, size_t limit) {
        const size_t n = std::min({a.size(), b.size(), limit});
        size_t k = 0;
        while (k < n && a[k] == b[k]) {
            k++;
        }
        return k;
    }

    std::vector<std::vector<float>> evaluate(const std::vector<decision_task> & tasks) {
        for (const auto & task : tasks) {
            check_fits(task);
        }

        const bool want_embd = reads_embeddings();
        llama_set_embeddings(ctx, want_embd);
        llama_memory_t mem = llama_get_memory(ctx);
        auto clear = [&]() {
            cached_seq0.clear();
            if (mem != nullptr) {
                llama_memory_clear(mem, false);
            }
        };

        std::vector<std::vector<float>> results;
        results.reserve(tasks.size());

        const int32_t n_shared = mem != nullptr ? shared_prefix(tasks) : 0;

        if (n_shared > 0) {
            // Reuse seq 0's cached prefix from the previous decide() call when
            // possible instead of wiping and re-prefilling the shared state.
            int32_t reuse = 0;
            if (!cached_seq0.empty() && cached_seq0_embeddings == want_embd) {
                const size_t lcp = common_prefix_len(tasks[0].tokens, cached_seq0, (size_t) n_shared);
                if (lcp > 0 && llama_memory_seq_pos_max(mem, 0) + 1 >= (llama_pos) lcp) {
                    if (lcp == cached_seq0.size() || llama_memory_seq_rm(mem, 0, (llama_pos) lcp, -1)) {
                        reuse = (int32_t) lcp;
                    }
                }
            }
            if (reuse == 0) {
                clear();
            } else {
                // Drop any leftover seq 1 cells before copying from seq 0.
                llama_memory_seq_rm(mem, 1, -1, -1);
            }

            if (reuse < n_shared) {
                cached_seq0.clear();
                decode(tasks[0], reuse, n_shared, 0, n_shared, n_shared);
            }
            cached_seq0.assign(tasks[0].tokens.begin(), tasks[0].tokens.begin() + n_shared);
            cached_seq0_embeddings = want_embd;

            for (const auto & task : tasks) {
                llama_memory_seq_rm(mem, 1, -1, -1);
                llama_memory_seq_cp(mem, 0, 1, -1, -1);
                const int32_t start = decode(task, n_shared, (int32_t) task.tokens.size(), 1, first_batched(task), first_output(task));
                results.push_back(read_scores(task, start));
            }
            // Release seq 1, keep seq 0's shared prefix warm for the next call.
            llama_memory_seq_rm(mem, 1, -1, -1);
            return results;
        }

        // Single-task or non-shared path: for a single task on a cacheable
        // model, reuse any matching prefix already on seq 0 across decide() calls.
        if (mem != nullptr && tasks.size() == 1 && can_share_prompt()) {
            const auto & task = tasks[0];
            size_t max_reuse = task.tokens.size() > 0 ? task.tokens.size() - 1 : 0;
            if (task.pos_first() >= 0) {
                max_reuse = std::min(max_reuse, (size_t) task.pos_first());
            }
            max_reuse = std::min(max_reuse, (size_t) first_batched(task));

            int32_t reuse = 0;
            if (max_reuse > 0 && !cached_seq0.empty() && cached_seq0_embeddings == want_embd) {
                const size_t lcp = common_prefix_len(task.tokens, cached_seq0, max_reuse);
                if (lcp > 0 && llama_memory_seq_pos_max(mem, 0) + 1 >= (llama_pos) lcp) {
                    if (lcp == cached_seq0.size() || llama_memory_seq_rm(mem, 0, (llama_pos) lcp, -1)) {
                        reuse = (int32_t) lcp;
                    }
                }
            }
            if (reuse == 0) {
                clear();
            }
            cached_seq0.clear();
            const int32_t start = decode(task, reuse, (int32_t) task.tokens.size(), 0, first_batched(task), first_output(task));
            results.push_back(read_scores(task, start));
            cached_seq0 = task.tokens;
            cached_seq0_embeddings = want_embd;
            return results;
        }

        clear();
        for (const auto & task : tasks) {
            clear();
            const int32_t start = decode(task, 0, (int32_t) task.tokens.size(), 0, first_batched(task), first_output(task));
            results.push_back(read_scores(task, start));
        }
        clear();
        return results;
    }

    // The /v1/systemone handler (server-context.cpp, post_systemone), minus
    // HTTP and slots.
    std::string decide(const std::string & text) {
        json body;
        try {
            body = json::parse(text);
        } catch (const std::exception & e) {
            throw std::invalid_argument(std::string("invalid request JSON: ") + e.what());
        }
        if (!body.is_object()) {
            throw std::invalid_argument("the request must be a JSON object");
        }

        const auto params    = parse_params(body);
        const auto questions = parse_questions(body);
        auto set_ends        = split_sets(questions, params);
        const json state     = prepare_state(parse_state(body));

        // one task per variant of each question, or one task for all the questions, or per packed set
        const bool is_packed = is_joint() || !set_ends.empty();
        std::vector<decision_task> tasks;
        if (is_joint()) {
            tasks.push_back(fill_task_joint(state, questions));
        } else if (!set_ends.empty()) {
            auto fill_sets = [&]() {
                tasks.clear();
                for (size_t i = 0; i < set_ends.size(); i++) {
                    const std::vector<decision_question> set(
                        questions.begin() + (i == 0 ? 0 : set_ends[i - 1]),
                        questions.begin() + set_ends[i]);
                    tasks.push_back(fill_task_set(state, set));
                }
            };
            fill_sets();
            // the sizes are only known once tokenized, use smaller sets if one does not fit in a ubatch
            const auto set_ends_fit = split_sets(questions, params, decision_set_tokens(tasks), llama_n_ubatch(ctx));
            if (set_ends_fit != set_ends) {
                set_ends = set_ends_fit;
                fill_sets();
            }
        } else {
            for (const auto & question : questions) {
                for (size_t variant = 0; variant < n_variants(question); variant++) {
                    tasks.push_back(fill_task(state, questions, question, variant));
                }
            }
        }

        const auto results = evaluate(tasks);

        size_t n_tokens = 0;
        for (const auto & task : tasks) {
            n_tokens += task.tokens.size();
        }

        json answers = json::object();
        size_t i_result = 0;
        size_t i_score  = 0;
        for (const auto & question : questions) {
            std::vector<std::vector<float>> scores;
            if (is_packed) {
                // a result has the scores of the questions of its task, in order
                const auto & all = results.at(i_result);
                const size_t n_scores = n_outputs(question);
                if (i_score + n_scores > all.size()) {
                    throw std::runtime_error("decision result does not match the number of options");
                }
                scores.emplace_back(all.begin() + i_score, all.begin() + i_score + n_scores);
                i_score += n_scores;
                if (i_score == all.size()) {
                    i_result++;
                    i_score = 0;
                }
            }
            for (size_t variant = 0; !is_packed && variant < n_variants(question); variant++) {
                scores.push_back(results[i_result++]);
            }
            answers[question.id] = format_answer(question, scores, params);
        }

        return json{
            {"answers", answers},
            {"usage",   json{
                {"input_tokens",  n_tokens},
                {"output_tokens", 0},
            }},
        }.dump();
    }
};

Engine::Engine(llama_context * ctx) : impl(std::make_unique<Impl>(ctx)) {}

Engine::~Engine() = default;

const std::string & Engine::type() const {
    return impl->type_name;
}

std::string Engine::decide(const std::string & body) {
    return impl->decide(body);
}

} // namespace llama_cpp_ex::decision

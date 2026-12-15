#pragma once

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace hm_portal {

class JsonValue;
using JsonArray = std::vector<JsonValue>;
using JsonObject = std::map<std::string, JsonValue>;

class JsonValue {
public:
    using Variant = std::variant<std::nullptr_t, bool, int64_t, double, std::string, JsonArray, JsonObject>;

    JsonValue() : data_(nullptr) {}
    JsonValue(std::nullptr_t) : data_(nullptr) {}
    JsonValue(bool v) : data_(v) {}
    JsonValue(int v) : data_(static_cast<int64_t>(v)) {}
    JsonValue(int64_t v) : data_(v) {}
    JsonValue(double v) : data_(v) {}
    JsonValue(const char* v) : data_(std::string(v ? v : "")) {}
    JsonValue(std::string v) : data_(std::move(v)) {}
    JsonValue(JsonArray v) : data_(std::move(v)) {}
    JsonValue(JsonObject v) : data_(std::move(v)) {}

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(data_); }
    bool is_bool() const { return std::holds_alternative<bool>(data_); }
    bool is_int() const { return std::holds_alternative<int64_t>(data_); }
    bool is_double() const { return std::holds_alternative<double>(data_); }
    bool is_string() const { return std::holds_alternative<std::string>(data_); }
    bool is_array() const { return std::holds_alternative<JsonArray>(data_); }
    bool is_object() const { return std::holds_alternative<JsonObject>(data_); }

    bool as_bool(bool def = false) const {
        if (auto p = std::get_if<bool>(&data_)) return *p;
        if (auto p = std::get_if<std::string>(&data_)) {
            return *p == "true" || *p == "1" || *p == "True" || *p == "TRUE";
        }
        if (auto p = std::get_if<int64_t>(&data_)) return *p != 0;
        return def;
    }

    int64_t as_int(int64_t def = 0) const {
        if (auto p = std::get_if<int64_t>(&data_)) return *p;
        if (auto p = std::get_if<double>(&data_)) return static_cast<int64_t>(*p);
        if (auto p = std::get_if<bool>(&data_)) return *p ? 1 : 0;
        if (auto p = std::get_if<std::string>(&data_)) {
            if (p->empty()) return def;
            char* end = nullptr;
            long long v = std::strtoll(p->c_str(), &end, 10);
            if (end && *end == '\0') return static_cast<int64_t>(v);
        }
        return def;
    }

    double as_double(double def = 0.0) const {
        if (auto p = std::get_if<double>(&data_)) return *p;
        if (auto p = std::get_if<int64_t>(&data_)) return static_cast<double>(*p);
        return def;
    }

    std::string as_string(const std::string& def = "") const {
        if (auto p = std::get_if<std::string>(&data_)) return *p;
        if (auto p = std::get_if<int64_t>(&data_)) return std::to_string(*p);
        if (auto p = std::get_if<bool>(&data_)) return *p ? "true" : "false";
        return def;
    }

    const JsonArray* as_array() const { return std::get_if<JsonArray>(&data_); }
    JsonArray* as_array_mut() { return std::get_if<JsonArray>(&data_); }
    const JsonObject* as_object() const { return std::get_if<JsonObject>(&data_); }
    JsonObject* as_object_mut() { return std::get_if<JsonObject>(&data_); }

    const JsonValue* get(const std::string& key) const {
        auto obj = as_object();
        if (!obj) return nullptr;
        auto it = obj->find(key);
        return it == obj->end() ? nullptr : &it->second;
    }

    std::string get_string(const std::string& key, const std::string& def = "") const {
        const JsonValue* v = get(key);
        return v ? v->as_string(def) : def;
    }

    bool get_bool(const std::string& key, bool def = false) const {
        const JsonValue* v = get(key);
        return v ? v->as_bool(def) : def;
    }

    int64_t get_int(const std::string& key, int64_t def = 0) const {
        const JsonValue* v = get(key);
        return v ? v->as_int(def) : def;
    }

    static std::string escape_string(const std::string& s) {
        std::string out;
        out.reserve(s.size() + 8);
        out.push_back('"');
        for (unsigned char c : s) {
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[7];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
            }
        }
        out.push_back('"');
        return out;
    }

    std::string dump() const {
        std::string out;
        dump_into(out);
        return out;
    }

    void dump_into(std::string& out) const {
        if (is_null()) {
            out += "null";
        } else if (auto pb = std::get_if<bool>(&data_)) {
            out += (*pb ? "true" : "false");
        } else if (auto pi = std::get_if<int64_t>(&data_)) {
            out += std::to_string(*pi);
        } else if (auto pd = std::get_if<double>(&data_)) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.6g", *pd);
            out += buf;
        } else if (auto ps = std::get_if<std::string>(&data_)) {
            out += escape_string(*ps);
        } else if (auto pa = std::get_if<JsonArray>(&data_)) {
            out.push_back('[');
            for (size_t i = 0; i < pa->size(); ++i) {
                if (i > 0) out.push_back(',');
                (*pa)[i].dump_into(out);
            }
            out.push_back(']');
        } else if (auto po = std::get_if<JsonObject>(&data_)) {
            out.push_back('{');
            bool first = true;
            for (const auto& [k, v] : *po) {
                if (!first) out.push_back(',');
                first = false;
                out += escape_string(k);
                out.push_back(':');
                v.dump_into(out);
            }
            out.push_back('}');
        }
    }

private:
    Variant data_;
};

class JsonParser {
public:
    static JsonValue parse(const std::string& input) {
        JsonParser p(input);
        p.skip_ws();
        JsonValue val = p.parse_value(0);
        p.skip_ws();
        if (p.pos_ != p.src_.size()) {
            throw std::runtime_error("Trailing characters in JSON");
        }
        return val;
    }

    static bool try_parse(const std::string& input, JsonValue& out, std::string* err = nullptr) {
        try {
            out = parse(input);
            return true;
        } catch (const std::exception& exc) {
            if (err) *err = exc.what();
            return false;
        }
    }

    // Return byte length of a complete leading JSON object/array, or 0 if incomplete.
    static size_t find_complete_prefix_length(const std::string& buf, size_t start = 0) {
        size_t i = start;
        while (i < buf.size() && std::isspace(static_cast<unsigned char>(buf[i]))) {
            ++i;
        }
        if (i >= buf.size() || (buf[i] != '{' && buf[i] != '[')) {
            return 0;
        }
        int depth = 0;
        bool in_str = false;
        bool escape = false;
        for (; i < buf.size(); ++i) {
            char c = buf[i];
            if (in_str) {
                if (escape) {
                    escape = false;
                } else if (c == '\\') {
                    escape = true;
                } else if (c == '"') {
                    in_str = false;
                }
                continue;
            }
            if (c == '"') {
                in_str = true;
            } else if (c == '{' || c == '[') {
                ++depth;
            } else if (c == '}' || c == ']') {
                --depth;
                if (depth == 0) {
                    return i + 1;
                }
                if (depth < 0) return 0;
            }
        }
        return 0;
    }

private:
    explicit JsonParser(const std::string& src) : src_(src), pos_(0) {}

    const std::string& src_;
    size_t pos_;

    void skip_ws() {
        while (pos_ < src_.size() && std::isspace(static_cast<unsigned char>(src_[pos_]))) {
            ++pos_;
        }
    }

    char peek() const { return pos_ < src_.size() ? src_[pos_] : '\0'; }
    char get_char() {
        if (pos_ >= src_.size()) throw std::runtime_error("Unexpected end of JSON");
        return src_[pos_++];
    }

    JsonValue parse_value(int depth) {
        if (depth > 256) throw std::runtime_error("JSON nesting depth exceeded");
        skip_ws();
        char c = peek();
        if (c == '{') return parse_object(depth + 1);
        if (c == '[') return parse_array(depth + 1);
        if (c == '"') return JsonValue(parse_string());
        if (c == 't') { expect_literal("true"); return JsonValue(true); }
        if (c == 'f') { expect_literal("false"); return JsonValue(false); }
        if (c == 'n') { expect_literal("null"); return JsonValue(nullptr); }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_number();
        throw std::runtime_error(std::string("Unexpected JSON char: ") + c);
    }

    void expect_literal(const char* lit) {
        for (const char* p = lit; *p; ++p) {
            if (get_char() != *p) throw std::runtime_error("Invalid JSON literal");
        }
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    uint32_t parse_hex4() {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = get_char();
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else throw std::runtime_error("Invalid \\u escape");
        }
        return v;
    }

    std::string parse_string() {
        if (get_char() != '"') throw std::runtime_error("Expected '\"'");
        std::string out;
        while (pos_ < src_.size()) {
            char c = get_char();
            if (c == '"') return out;
            if (c == '\\') {
                char esc = get_char();
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 2 <= src_.size() && src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            uint32_t low = parse_hex4();
                            if (low >= 0xDC00 && low <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(esc); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated string");
    }

    JsonValue parse_number() {
        size_t start = pos_;
        if (src_[pos_] == '-') ++pos_;
        bool is_float = false;
        while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        if (pos_ < src_.size() && src_[pos_] == '.') {
            is_float = true;
            ++pos_;
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        }
        std::string sub = src_.substr(start, pos_ - start);
        if (is_float) return JsonValue(std::strtod(sub.c_str(), nullptr));
        return JsonValue(static_cast<int64_t>(std::strtoll(sub.c_str(), nullptr, 10)));
    }

    JsonValue parse_array(int depth) {
        get_char();  // '['
        JsonArray arr;
        skip_ws();
        if (peek() == ']') { get_char(); return JsonValue(std::move(arr)); }
        while (true) {
            arr.push_back(parse_value(depth));
            skip_ws();
            char c = get_char();
            if (c == ']') break;
            if (c != ',') throw std::runtime_error("Expected ',' or ']' in JSON array");
        }
        return JsonValue(std::move(arr));
    }

    JsonValue parse_object(int depth) {
        get_char();  // '{'
        JsonObject obj;
        skip_ws();
        if (peek() == '}') { get_char(); return JsonValue(std::move(obj)); }
        while (true) {
            skip_ws();
            std::string key = parse_string();
            skip_ws();
            if (get_char() != ':') throw std::runtime_error("Expected ':' in JSON object");
            obj.emplace(std::move(key), parse_value(depth));
            skip_ws();
            char c = get_char();
            if (c == '}') break;
            if (c != ',') throw std::runtime_error("Expected ',' or '}' in JSON object");
        }
        return JsonValue(std::move(obj));
    }
};

}  // namespace hm_portal

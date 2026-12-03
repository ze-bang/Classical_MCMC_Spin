/**
 * json_lite.h — a small, strict JSON reader (RFC 8259) for model files.
 *
 * Only what spin_solver needs to read a `spin_model/1` file without any
 * dependency: a document tree of null, booleans, numbers, strings, arrays and
 * objects. Errors are json_lite::ParseError with the line and column.
 *
 *   - Numbers keep their source text; `number()` converts it with strtod
 *     (correctly rounded, as Python's json does), and `is_integer_literal()`
 *     tells "3" from "3.0" (a site index must be written as an integer).
 *   - Objects keep their keys in file order; a repeated key is an error.
 *   - Nesting deeper than 512 levels is an error (no stack exhaustion).
 */
#pragma once

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace json_lite {

class ParseError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class Value {
public:
    enum class Kind { Null, Bool, Number, String, Array, Object };

    Kind kind = Kind::Null;
    bool boolean = false;
    std::string text;   // Number: the literal as written; String: the decoded string
    std::vector<Value> items;                              // Array
    std::vector<std::pair<std::string, Value>> members;    // Object, in file order

    bool is_null() const { return kind == Kind::Null; }
    bool is_bool() const { return kind == Kind::Bool; }
    bool is_number() const { return kind == Kind::Number; }
    bool is_string() const { return kind == Kind::String; }
    bool is_array() const { return kind == Kind::Array; }
    bool is_object() const { return kind == Kind::Object; }

    /// The number as a double (strtod of the literal: correctly rounded).
    double number() const {
        if (!is_number()) throw std::invalid_argument("JSON value is not a number");
        errno = 0;
        const double x = std::strtod(text.c_str(), nullptr);
        if (errno == ERANGE && std::isinf(x)) throw std::invalid_argument("JSON number " + text + " overflows");
        return x;
    }
    /// True for a number written without fraction or exponent ("3", "-2").
    bool is_integer_literal() const {
        return is_number() && text.find_first_of(".eE") == std::string::npos;
    }
    /// Object member by key, or nullptr.
    const Value* find(const std::string& key) const {
        for (const auto& m : members)
            if (m.first == key) return &m.second;
        return nullptr;
    }
    const char* kind_name() const {
        switch (kind) {
            case Kind::Null: return "null";
            case Kind::Bool: return "a boolean";
            case Kind::Number: return "a number";
            case Kind::String: return "a string";
            case Kind::Array: return "an array";
            case Kind::Object: return "an object";
        }
        return "?";
    }
};

namespace detail {

class Parser {
public:
    explicit Parser(const std::string& s) : s_(s) {}

    Value document() {
        ws();
        Value v = value(0);
        ws();
        if (p_ != s_.size()) fail("unexpected text after the JSON document");
        return v;
    }

private:
    const std::string& s_;
    size_t p_ = 0;
    static constexpr int kMaxDepth = 512;

    [[noreturn]] void fail(const std::string& why) const {
        size_t line = 1, col = 1;
        for (size_t i = 0; i < p_ && i < s_.size(); ++i) {
            if (s_[i] == '\n') {
                ++line;
                col = 1;
            } else {
                ++col;
            }
        }
        throw ParseError("JSON line " + std::to_string(line) + ", column " + std::to_string(col) + ": " + why);
    }

    void ws() {
        while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\t' || s_[p_] == '\n' || s_[p_] == '\r')) ++p_;
    }

    bool literal(const char* word) {
        size_t n = 0;
        while (word[n]) ++n;
        if (s_.compare(p_, n, word) == 0) {
            p_ += n;
            return true;
        }
        return false;
    }

    Value value(int depth) {
        if (depth > kMaxDepth) fail("nesting deeper than 512 levels");
        if (p_ >= s_.size()) fail("unexpected end of input");
        Value v;
        const char c = s_[p_];
        if (c == '{') {
            v.kind = Value::Kind::Object;
            ++p_;
            ws();
            if (p_ < s_.size() && s_[p_] == '}') {
                ++p_;
                return v;
            }
            for (;;) {
                ws();
                if (p_ >= s_.size() || s_[p_] != '"') fail("expected a string key");
                std::string key = string_body();
                for (const auto& m : v.members)
                    if (m.first == key) fail("repeated key \"" + key + "\"");
                ws();
                if (p_ >= s_.size() || s_[p_] != ':') fail("expected ':' after a key");
                ++p_;
                ws();
                v.members.emplace_back(std::move(key), value(depth + 1));
                ws();
                if (p_ < s_.size() && s_[p_] == ',') {
                    ++p_;
                    continue;
                }
                if (p_ < s_.size() && s_[p_] == '}') {
                    ++p_;
                    return v;
                }
                fail("expected ',' or '}' in an object");
            }
        }
        if (c == '[') {
            v.kind = Value::Kind::Array;
            ++p_;
            ws();
            if (p_ < s_.size() && s_[p_] == ']') {
                ++p_;
                return v;
            }
            for (;;) {
                ws();
                v.items.push_back(value(depth + 1));
                ws();
                if (p_ < s_.size() && s_[p_] == ',') {
                    ++p_;
                    continue;
                }
                if (p_ < s_.size() && s_[p_] == ']') {
                    ++p_;
                    return v;
                }
                fail("expected ',' or ']' in an array");
            }
        }
        if (c == '"') {
            v.kind = Value::Kind::String;
            v.text = string_body();
            return v;
        }
        if (literal("true")) {
            v.kind = Value::Kind::Bool;
            v.boolean = true;
            return v;
        }
        if (literal("false")) {
            v.kind = Value::Kind::Bool;
            return v;
        }
        if (literal("null")) return v;
        if (c == '-' || (c >= '0' && c <= '9')) {
            v.kind = Value::Kind::Number;
            v.text = number_literal();
            return v;
        }
        fail(std::string("unexpected character '") + c + "'");
    }

    std::string number_literal() {
        const size_t start = p_;
        auto digit = [&] { return p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9'; };
        if (s_[p_] == '-') ++p_;
        if (!digit()) fail("invalid number");
        if (s_[p_] == '0') {
            ++p_;
        } else {
            while (digit()) ++p_;
        }
        if (p_ < s_.size() && s_[p_] == '.') {
            ++p_;
            if (!digit()) fail("invalid number: digits must follow '.'");
            while (digit()) ++p_;
        }
        if (p_ < s_.size() && (s_[p_] == 'e' || s_[p_] == 'E')) {
            ++p_;
            if (p_ < s_.size() && (s_[p_] == '+' || s_[p_] == '-')) ++p_;
            if (!digit()) fail("invalid number: digits must follow the exponent");
            while (digit()) ++p_;
        }
        return s_.substr(start, p_ - start);
    }

    static void put_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) {
            out += char(cp);
        } else if (cp < 0x800) {
            out += char(0xC0 | (cp >> 6));
            out += char(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += char(0xE0 | (cp >> 12));
            out += char(0x80 | ((cp >> 6) & 0x3F));
            out += char(0x80 | (cp & 0x3F));
        } else {
            out += char(0xF0 | (cp >> 18));
            out += char(0x80 | ((cp >> 12) & 0x3F));
            out += char(0x80 | ((cp >> 6) & 0x3F));
            out += char(0x80 | (cp & 0x3F));
        }
    }

    uint32_t hex4() {
        if (p_ + 4 > s_.size()) fail("truncated \\u escape");
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            const char h = s_[p_++];
            v <<= 4;
            if (h >= '0' && h <= '9') v |= uint32_t(h - '0');
            else if (h >= 'a' && h <= 'f') v |= uint32_t(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') v |= uint32_t(h - 'A' + 10);
            else fail("invalid \\u escape");
        }
        return v;
    }

    std::string string_body() {
        ++p_;   // opening quote
        std::string out;
        for (;;) {
            if (p_ >= s_.size()) fail("unterminated string");
            const char c = s_[p_++];
            if (c == '"') return out;
            if (static_cast<unsigned char>(c) < 0x20) fail("control character in a string");
            if (c != '\\') {
                out += c;
                continue;
            }
            if (p_ >= s_.size()) fail("unterminated escape");
            const char e = s_[p_++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t cp = hex4();
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (p_ + 2 > s_.size() || s_[p_] != '\\' || s_[p_ + 1] != 'u')
                            fail("unpaired surrogate in \\u escape");
                        p_ += 2;
                        const uint32_t lo = hex4();
                        if (lo < 0xDC00 || lo > 0xDFFF) fail("invalid surrogate pair");
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        fail("unpaired surrogate in \\u escape");
                    }
                    put_utf8(out, cp);
                    break;
                }
                default: fail(std::string("invalid escape \\") + e);
            }
        }
    }
};

}  // namespace detail

/// Parse a whole JSON document; throws ParseError naming line and column.
inline Value parse(const std::string& text) {
    detail::Parser p(text);
    return p.document();
}

}  // namespace json_lite

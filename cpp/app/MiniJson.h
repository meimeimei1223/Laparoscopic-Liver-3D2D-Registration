#pragma once

#include <string>
#include <vector>
#include <map>
#include <memory>
#include <stdexcept>
#include <cmath>
#include <cstdlib>
#include <cstdint>

namespace cm {

struct JsonValue {
    enum Type { Null = 0, Bool, Number, String, Array, Object };
    Type type = Null;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<JsonValue> arr;
    std::map<std::string, JsonValue> obj;

    bool isNull() const { return type == Null; }
    bool isArr() const { return type == Array; }
    bool isObj() const { return type == Object; }
    bool isNum() const { return type == Number; }
    bool isStr() const { return type == String; }
    size_t size() const { return type == Array ? arr.size() : (type == Object ? obj.size() : 0); }
    bool has(const std::string& k) const { return type == Object && obj.find(k) != obj.end(); }
    static const JsonValue& nullValue() { static const JsonValue n; return n; }
    const JsonValue& operator[](const std::string& k) const { if (type != Object) return nullValue(); auto it = obj.find(k); return it == obj.end() ? nullValue() : it->second; }
    const JsonValue& operator[](size_t i) const { return (type == Array && i < arr.size()) ? arr[i] : nullValue(); }
    double asNum(double def = 0) const { return type == Number ? num : (type == Bool ? (b ? 1 : 0) : def); }
    int asInt(int def = 0) const { return type == Number ? (int)std::llround(num) : def; }
    bool asBool(bool def = false) const { return type == Bool ? b : (type == Number ? num != 0 : def); }
    const std::string& asStr() const { static const std::string e; return type == String ? str : e; }
};

class JsonParser {
public:
    static JsonValue parse(const std::string& text) {
        JsonParser p(text);
        p.ws();
        if (p.i < p.s.size() && (uint8_t)p.s[p.i] == 0xEF) p.i += 3;
        JsonValue v = p.value();
        p.ws();
        if (p.i != p.s.size()) p.fail("extra characters at the end");
        return v;
    }
private:
    const std::string& s; size_t i = 0;
    explicit JsonParser(const std::string& t) : s(t) {}
    [[noreturn]] void fail(const char* what) const {
        size_t line = 1, col = 1; for (size_t k = 0; k < i && k < s.size(); ++k) { if (s[k] == '\n') { ++line; col = 1; } else ++col; }
        throw std::runtime_error(std::string("JSON: ") + what + " (line " + std::to_string(line) + ", column " + std::to_string(col) + ")");
    }
    void ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i; }
    bool lit(const char* w) { size_t n = std::char_traits<char>::length(w); if (s.compare(i, n, w) == 0) { i += n; return true; } return false; }
    JsonValue value() {
        ws();
        if (i >= s.size()) fail("missing value");
        const char c = s[i];
        JsonValue v;
        if (c == '{') { v.type = JsonValue::Object; object(v); }
        else if (c == '[') { v.type = JsonValue::Array; array(v); }
        else if (c == '"') { v.type = JsonValue::String; v.str = string(); }
        else if (lit("true")) { v.type = JsonValue::Bool; v.b = true; }
        else if (lit("false")) { v.type = JsonValue::Bool; v.b = false; }
        else if (lit("null")) { v.type = JsonValue::Null; }
        else if (c == '-' || (c >= '0' && c <= '9')) { v.type = JsonValue::Number; v.num = number(); }
        else fail("invalid character");
        return v;
    }
    void object(JsonValue& v) {
        ++i; ws();
        if (i < s.size() && s[i] == '}') { ++i; return; }
        for (;;) {
            ws(); if (i >= s.size() || s[i] != '"') fail("object key is not a string");
            std::string k = string();
            ws(); if (i >= s.size() || s[i] != ':') fail("missing ':'"); ++i;
            v.obj[k] = value();
            ws();
            if (i < s.size() && s[i] == ',') { ++i; continue; }
            if (i < s.size() && s[i] == '}') { ++i; return; }
            fail("unterminated object");
        }
    }
    void array(JsonValue& v) {
        ++i; ws();
        if (i < s.size() && s[i] == ']') { ++i; return; }
        for (;;) {
            v.arr.push_back(value());
            ws();
            if (i < s.size() && s[i] == ',') { ++i; continue; }
            if (i < s.size() && s[i] == ']') { ++i; return; }
            fail("unterminated array");
        }
    }
    double number() {
        const char* b = s.c_str() + i; char* e = nullptr;
        const double d = std::strtod(b, &e);
        if (e == b) fail("invalid number");
        i += size_t(e - b);
        return d;
    }
    static void putUtf8(std::string& o, unsigned cp) {
        if (cp < 0x80) o += (char)cp;
        else if (cp < 0x800) { o += (char)(0xC0 | (cp >> 6)); o += (char)(0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) { o += (char)(0xE0 | (cp >> 12)); o += (char)(0x80 | ((cp >> 6) & 0x3F)); o += (char)(0x80 | (cp & 0x3F)); }
        else { o += (char)(0xF0 | (cp >> 18)); o += (char)(0x80 | ((cp >> 12) & 0x3F)); o += (char)(0x80 | ((cp >> 6) & 0x3F)); o += (char)(0x80 | (cp & 0x3F)); }
    }
    unsigned hex4() {
        if (i + 4 > s.size()) fail("\\u too short");
        unsigned v = 0;
        for (int k = 0; k < 4; ++k) { const char c = s[i++]; v <<= 4; if (c >= '0' && c <= '9') v |= c - '0'; else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10; else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10; else fail("\\u is not hexadecimal"); }
        return v;
    }
    std::string string() {
        ++i; std::string o;
        for (;;) {
            if (i >= s.size()) fail("unterminated string");
            const char c = s[i++];
            if (c == '"') return o;
            if (c != '\\') { o += c; continue; }
            if (i >= s.size()) fail("incomplete escape");
            const char e = s[i++];
            switch (e) {
                case '"': o += '"'; break; case '\\': o += '\\'; break; case '/': o += '/'; break;
                case 'b': o += '\b'; break; case 'f': o += '\f'; break; case 'n': o += '\n'; break; case 'r': o += '\r'; break; case 't': o += '\t'; break;
                case 'u': {
                    unsigned cp = hex4();
                    if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') { i += 2; const unsigned lo = hex4(); cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00); }
                    putUtf8(o, cp); break;
                }
                default: fail("unknown escape");
            }
        }
    }
};

}

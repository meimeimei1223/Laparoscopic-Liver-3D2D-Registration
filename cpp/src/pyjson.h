#pragma once
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pj {

struct V {
    enum T { Null, Bool, Int, Float, Str, Arr, Obj } t = Null;
    bool b = false; long long i = 0; double f = 0.0; std::string s;
    std::vector<V> a; std::vector<std::pair<std::string, V>> o;
    static V null() { return V(); }
    static V boolean(bool x) { V v; v.t = Bool; v.b = x; return v; }
    static V integer(long long x) { V v; v.t = Int; v.i = x; return v; }
    static V number(double x) { V v; v.t = Float; v.f = x; return v; }
    static V str(const std::string& x) { V v; v.t = Str; v.s = x; return v; }
    static V arr() { V v; v.t = Arr; return v; }
    static V obj() { V v; v.t = Obj; return v; }
    const V* get(const std::string& k) const { if (t != Obj) return nullptr; for (const auto& kv : o) if (kv.first == k) return &kv.second; return nullptr; }
    V* getm(const std::string& k) { if (t != Obj) return nullptr; for (auto& kv : o) if (kv.first == k) return &kv.second; return nullptr; }
    void set(const std::string& k, const V& v) { if (V* p = getm(k)) *p = v; else o.emplace_back(k, v); }
    double num() const { return t == Int ? (double)i : f; }
    bool isNum() const { return t == Int || t == Float; }
};

struct Parser {
    const std::string& s; size_t p = 0;
    explicit Parser(const std::string& x) : s(x) {}
    void ws() { while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p; }
    [[noreturn]] void err(const char* m) { throw std::runtime_error(std::string("json: ") + m + " at " + std::to_string(p)); }
    static void putUtf8(std::string& o, unsigned cp) {
        if (cp < 0x80) o += (char)cp;
        else if (cp < 0x800) { o += (char)(0xC0 | (cp >> 6)); o += (char)(0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) { o += (char)(0xE0 | (cp >> 12)); o += (char)(0x80 | ((cp >> 6) & 0x3F)); o += (char)(0x80 | (cp & 0x3F)); }
        else { o += (char)(0xF0 | (cp >> 18)); o += (char)(0x80 | ((cp >> 12) & 0x3F)); o += (char)(0x80 | ((cp >> 6) & 0x3F)); o += (char)(0x80 | (cp & 0x3F)); }
    }
    unsigned hex4() { if (p + 4 > s.size()) err("\\u"); unsigned v = 0; for (int k = 0; k < 4; ++k) { char c = s[p++]; v = v * 16 + (unsigned)(c >= 'a' ? c - 'a' + 10 : c >= 'A' ? c - 'A' + 10 : c - '0'); } return v; }
    std::string string() {
        if (s[p] != '"') err("expected string"); ++p; std::string o;
        while (true) {
            if (p >= s.size()) err("unterminated string");
            char c = s[p++];
            if (c == '"') break;
            if (c != '\\') { o += c; continue; }
            char e = s[p++];
            switch (e) {
                case '"': o += '"'; break; case '\\': o += '\\'; break; case '/': o += '/'; break; case 'b': o += '\b'; break;
                case 'f': o += '\f'; break; case 'n': o += '\n'; break; case 'r': o += '\r'; break; case 't': o += '\t'; break;
                case 'u': { unsigned cp = hex4(); if (cp >= 0xD800 && cp < 0xDC00 && p + 6 <= s.size() && s[p] == '\\' && s[p + 1] == 'u') { p += 2; unsigned lo = hex4(); cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00); } putUtf8(o, cp); break; }
                default: err("bad escape");
            }
        }
        return o;
    }
    V value() {
        ws(); if (p >= s.size()) err("eof");
        char c = s[p];
        if (c == '{') { ++p; V v = V::obj(); ws(); if (s[p] == '}') { ++p; return v; }
            while (true) { ws(); std::string k = string(); ws(); if (s[p] != ':') err("expected :"); ++p; V x = value(); v.o.emplace_back(k, x); ws();
                if (s[p] == ',') { ++p; continue; } if (s[p] == '}') { ++p; return v; } err("expected , or }"); } }
        if (c == '[') { ++p; V v = V::arr(); ws(); if (s[p] == ']') { ++p; return v; }
            while (true) { v.a.push_back(value()); ws(); if (s[p] == ',') { ++p; continue; } if (s[p] == ']') { ++p; return v; } err("expected , or ]"); } }
        if (c == '"') return V::str(string());
        if (s.compare(p, 4, "true") == 0) { p += 4; return V::boolean(true); }
        if (s.compare(p, 5, "false") == 0) { p += 5; return V::boolean(false); }
        if (s.compare(p, 4, "null") == 0) { p += 4; return V::null(); }
        size_t q = p; bool isF = false;
        if (s[q] == '-') ++q;
        while (q < s.size() && (isdigit((unsigned char)s[q]) || s[q] == '.' || s[q] == 'e' || s[q] == 'E' || s[q] == '+' || s[q] == '-')) { if (s[q] == '.' || s[q] == 'e' || s[q] == 'E') isF = true; ++q; }
        const std::string tok = s.substr(p, q - p); p = q;
        if (isF) { double d = 0; auto r = std::from_chars(tok.data(), tok.data() + tok.size(), d); if (r.ec != std::errc()) err("bad float"); return V::number(d); }
        long long x = 0; auto r = std::from_chars(tok.data(), tok.data() + tok.size(), x); if (r.ec != std::errc()) err("bad int"); return V::integer(x);
    }
};
inline V parse(const std::string& text) { Parser ps(text); V v = ps.value(); return v; }

inline std::string repr(double x) {
    if (std::isnan(x)) return "NaN";
    if (std::isinf(x)) return x > 0 ? "Infinity" : "-Infinity";
    char buf[64]; auto r = std::to_chars(buf, buf + sizeof buf, x, std::chars_format::scientific);
    std::string t(buf, r.ptr);
    bool neg = false; if (!t.empty() && t[0] == '-') { neg = true; t = t.substr(1); }
    const size_t e = t.find('e');
    std::string mant = t.substr(0, e); const int ex = std::atoi(t.c_str() + e + 1);
    std::string digits; for (char c : mant) if (c != '.') digits += c;
    while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
    if (digits == "0") return neg ? "-0.0" : "0.0";
    const int decpt = ex + 1;
    std::string out;
    if (decpt <= -4 || decpt > 16) {
        out = digits.substr(0, 1);
        if (digits.size() > 1) out += "." + digits.substr(1);
        const int e10 = decpt - 1; char eb[16]; std::snprintf(eb, sizeof eb, "e%c%02d", e10 < 0 ? '-' : '+', e10 < 0 ? -e10 : e10);
        out += eb;
    } else if (decpt <= 0) {
        out = "0." + std::string((size_t)(-decpt), '0') + digits;
    } else if ((size_t)decpt >= digits.size()) {
        out = digits + std::string((size_t)decpt - digits.size(), '0') + ".0";
    } else {
        out = digits.substr(0, (size_t)decpt) + "." + digits.substr((size_t)decpt);
    }
    return neg ? "-" + out : out;
}

inline void dumpStr(std::string& o, const std::string& s, bool ensureAscii) {
    o += '"';
    for (size_t k = 0; k < s.size();) {
        unsigned char c = (unsigned char)s[k];
        if (c == '"') { o += "\\\""; ++k; continue; }
        if (c == '\\') { o += "\\\\"; ++k; continue; }
        if (c == '\n') { o += "\\n"; ++k; continue; } if (c == '\r') { o += "\\r"; ++k; continue; } if (c == '\t') { o += "\\t"; ++k; continue; }
        if (c == '\b') { o += "\\b"; ++k; continue; } if (c == '\f') { o += "\\f"; ++k; continue; }
        if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; ++k; continue; }
        if (c < 0x80 || !ensureAscii) { o += (char)c; ++k; continue; }
        unsigned cp; int len;
        if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; len = 2; } else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; len = 3; } else { cp = c & 0x07; len = 4; }
        for (int j = 1; j < len; ++j) cp = (cp << 6) | ((unsigned char)s[k + (size_t)j] & 0x3F);
        k += (size_t)len;
        char b[16];
        if (cp >= 0x10000) { cp -= 0x10000; std::snprintf(b, sizeof b, "\\u%04x\\u%04x", 0xD800 + (cp >> 10), 0xDC00 + (cp & 0x3FF)); }
        else std::snprintf(b, sizeof b, "\\u%04x", cp);
        o += b;
    }
    o += '"';
}
inline void dumpV(std::string& o, const V& v, int indent, bool ensureAscii, int level) {
    switch (v.t) {
        case V::Null: o += "null"; return;
        case V::Bool: o += v.b ? "true" : "false"; return;
        case V::Int: o += std::to_string(v.i); return;
        case V::Float: o += repr(v.f); return;
        case V::Str: dumpStr(o, v.s, ensureAscii); return;
        case V::Arr: case V::Obj: {
            const bool isA = v.t == V::Arr; const size_t n = isA ? v.a.size() : v.o.size();
            o += isA ? '[' : '{';
            if (n == 0) { o += isA ? ']' : '}'; return; }
            const std::string nl = indent >= 0 ? "\n" + std::string((size_t)indent * (size_t)(level + 1), ' ') : std::string();
            for (size_t k = 0; k < n; ++k) {
                if (k) o += indent >= 0 ? "," : ", ";
                o += nl;
                if (isA) dumpV(o, v.a[k], indent, ensureAscii, level + 1);
                else { dumpStr(o, v.o[k].first, ensureAscii); o += ": "; dumpV(o, v.o[k].second, indent, ensureAscii, level + 1); }
            }
            if (indent >= 0) o += "\n" + std::string((size_t)indent * (size_t)level, ' ');
            o += isA ? ']' : '}';
            return;
        }
    }
}
inline std::string dump(const V& v, int indent, bool ensureAscii) { std::string o; dumpV(o, v, indent, ensureAscii, 0); return o; }

}

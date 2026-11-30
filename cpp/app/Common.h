#pragma once

#include <string>
#include <vector>
#include <array>
#include <cstdio>
#include <cstdarg>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <mutex>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <glm/glm.hpp>
#include "stb_image.h"

namespace cm {

struct Log {
    std::vector<std::string> lines;
    std::mutex mu;
    void add(const char* fmt, ...) {

        va_list ap; va_start(ap, fmt);
        va_list ap2; va_copy(ap2, ap);
        const int n = vsnprintf(nullptr, 0, fmt, ap); va_end(ap);
        std::string buf(n > 0 ? size_t(n) : 0, '\0');
        if (n > 0) vsnprintf(&buf[0], size_t(n) + 1, fmt, ap2);
        va_end(ap2);
        std::lock_guard<std::mutex> lk(mu);
        lines.push_back(buf);
        std::printf("%s\n", buf.c_str()); std::fflush(stdout);
        if (lines.size() > 6000) lines.erase(lines.begin(), lines.begin() + 1000);
    }
    void addRaw(const std::string& s) {
        std::lock_guard<std::mutex> lk(mu);
        lines.push_back(s);
        if (lines.size() > 6000) lines.erase(lines.begin(), lines.begin() + 1000);
    }
    std::vector<std::string> snapshot() { std::lock_guard<std::mutex> lk(mu); return lines; }
    void clear() { std::lock_guard<std::mutex> lk(mu); lines.clear(); }
};
inline Log& log() { static Log L; return L; }

constexpr int kNumClass = 8;
constexpr uint8_t kUnlabeled = 255;
inline const uint8_t CLASS_RGB[kNumClass][3] = {
    {230, 80, 80},
    {80, 140, 230},
    {240, 160, 60},
    {160, 100, 200},
    {60, 180, 180},
    {200, 200, 60},
    {255, 120, 180},
    {120, 220, 120},
};
inline const uint8_t UNLABELED_RGB[3] = {128, 128, 128};

struct Intrinsics {
    double fx = 0, fy = 0, cx = 0, cy = 0; int W = 0, H = 0;
    bool ok() const { return fx > 0 && fy > 0 && W > 0 && H > 0; }
};
inline bool loadK(const std::string& path, Intrinsics& K) {
    std::ifstream f(path); Intrinsics k;
    if (!(f >> k.fx >> k.fy >> k.cx >> k.cy >> k.W >> k.H)) return false;
    K = k; return true;
}

inline bool projectCv(const Intrinsics& K, const double p[3], double& u, double& v) {
    if (!(p[2] > 1e-9)) return false;
    u = K.fx * p[0] / p[2] + K.cx; v = K.fy * p[1] / p[2] + K.cy; return true;
}

struct Pose {
    double s = 1.0;
    double R[9] = {1,0,0, 0,1,0, 0,0,1};
    double t[3] = {0,0,0};
};
inline void matVec3(const double A[9], const double v[3], double o[3]) {
    for (int r = 0; r < 3; ++r) o[r] = A[r*3]*v[0] + A[r*3+1]*v[1] + A[r*3+2]*v[2];
}
inline void transformPoint(const Pose& P, const double p[3], double o[3]) {
    matVec3(P.R, p, o);
    for (int k = 0; k < 3; ++k) o[k] = P.s * o[k] + P.t[k];
}

inline glm::vec3 cvToGl(double x, double y, double z) { return glm::vec3((float)x, (float)-y, (float)-z); }

struct Mesh {
    std::vector<float>    V;
    std::vector<double>   Vd;
    std::vector<uint32_t> F;
    size_t nV() const { return V.size() / 3; }
    size_t nF() const { return F.size() / 3; }
    void clear() { V.clear(); Vd.clear(); F.clear(); }
};
inline bool loadObj(const std::string& path, Mesh& m) {
    std::ifstream f(path);
    if (!f) return false;
    m.clear();
    std::string line;
    while (std::getline(f, line)) {
        if (line.size() < 2) continue;
        if (line[0] == 'v' && line[1] == ' ') {
            std::istringstream is(line.substr(2)); double x, y, z; is >> x >> y >> z;
            m.V.push_back((float)x); m.V.push_back((float)y); m.V.push_back((float)z);
            m.Vd.push_back(x); m.Vd.push_back(y); m.Vd.push_back(z);
        } else if (line[0] == 'f' && line[1] == ' ') {
            std::istringstream is(line.substr(2)); std::string tok; std::vector<long> ids;
            while (is >> tok) ids.push_back(std::atol(tok.substr(0, tok.find('/')).c_str()) - 1);
            for (size_t k = 1; k + 1 < ids.size(); ++k) { m.F.push_back((uint32_t)ids[0]); m.F.push_back((uint32_t)ids[k]); m.F.push_back((uint32_t)ids[k+1]); }
        }
    }
    return !m.V.empty();
}

inline bool fileExists(const std::string& p) { std::ifstream f(p, std::ios::binary); return (bool)f; }
inline bool dirExists(const std::string& p);
inline bool makeDirs(const std::string& p);

inline bool loadGray(const std::string& path, std::vector<uint8_t>& out, int& W, int& H) {
    int w, h, n;
    unsigned char* d = stbi_load(path.c_str(), &w, &h, &n, 1);
    if (!d) return false;
    out.assign(d, d + size_t(w) * h); stbi_image_free(d); W = w; H = h; return true;
}

inline bool loadRgba(const std::string& path, std::vector<uint8_t>& out, int& W, int& H) {
    int w, h, n;
    unsigned char* d = stbi_load(path.c_str(), &w, &h, &n, 4);
    if (!d) return false;
    out.assign(d, d + size_t(w) * h * 4); stbi_image_free(d); W = w; H = h; return true;
}

inline std::string joinPath(const std::string& a, const std::string& b) {
    if (a.empty()) return b; if (b.empty()) return a;
    char c = a.back(); return (c == '/' || c == '\\') ? a + b : a + "/" + b;
}
inline std::string baseName(const std::string& p) { size_t k = p.find_last_of("/\\"); return k == std::string::npos ? p : p.substr(k + 1); }
inline std::string dirName(const std::string& p) { size_t k = p.find_last_of("/\\"); return k == std::string::npos ? "." : p.substr(0, k); }
inline std::string toSlash(std::string p) { std::replace(p.begin(), p.end(), '\\', '/'); return p; }
inline std::string toBackslash(std::string p) { std::replace(p.begin(), p.end(), '/', '\\'); return p; }

inline std::string fmt(const char* f, ...) {
    va_list ap; va_start(ap, f);
    va_list ap2; va_copy(ap2, ap);
    const int n = vsnprintf(nullptr, 0, f, ap); va_end(ap);
    std::string s(n > 0 ? size_t(n) : 0, '\0');
    if (n > 0) vsnprintf(&s[0], size_t(n) + 1, f, ap2);
    va_end(ap2);
    return s;
}
inline bool readTextFile(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary); if (!f) return false;
    std::ostringstream ss; ss << f.rdbuf(); out = ss.str(); return true;
}

}

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
namespace cm {
inline bool dirExists(const std::string& p) { DWORD a = GetFileAttributesA(p.c_str()); return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY); }
inline bool makeDirs(const std::string& p) {
    std::string s = toSlash(p); if (s.empty()) return false;
    for (size_t i = 1; i <= s.size(); ++i) {
        if (i == s.size() || s[i] == '/') {
            std::string sub = s.substr(0, i);
            if (sub.size() <= 2 && sub.find(':') != std::string::npos) continue;
            if (!dirExists(sub)) CreateDirectoryA(sub.c_str(), nullptr);
        }
    }
    return dirExists(s);
}

inline std::string absPath(const std::string& p) {
    char buf[MAX_PATH]; DWORD n = GetFullPathNameA(toBackslash(p).c_str(), MAX_PATH, buf, nullptr);
    return (n > 0 && n < MAX_PATH) ? toSlash(buf) : p;
}
}
#else

#include <filesystem>
#include <unistd.h>
namespace cm {
inline bool dirExists(const std::string& p) { std::error_code ec; return std::filesystem::is_directory(p, ec); }
inline bool makeDirs(const std::string& p) { if (p.empty()) return false; std::error_code ec; std::filesystem::create_directories(toSlash(p), ec); return dirExists(p); }
inline std::string absPath(const std::string& p) {
    if (p.empty()) return p;
    std::error_code ec; std::filesystem::path a = std::filesystem::absolute(toSlash(p), ec);
    if (ec) return p;
    std::string s = a.lexically_normal().string(); while (s.size() > 1 && s.back() == '/') s.pop_back(); return s;
}
}
#endif

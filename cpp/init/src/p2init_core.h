#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace p2init {

constexpr int RES = 128;
constexpr int TAU = 8;
constexpr int DIV = 4;
constexpr double ZNEAR = 10.0;
constexpr int MINSIDE = 16;
constexpr double PLACE_ZMIN = 5.0;
constexpr int NDX = 7, NDY = 6, NDIR = NDX * NDY, NROLL = 13, NFILL = 3, NPT = 9;
constexpr int NCOMBO = NDIR * NROLL;
constexpr int NPER = NFILL * NPT;
constexpr int NTPL = NCOMBO * NPER;
static const double FILLS[NFILL] = {0.55, 1.0, 1.4};

struct GridItem { int id, c, d, r, dx, dy, inp, fi, pi, ui, vi; };
inline GridItem grid_item(int id) {
    GridItem g{}; g.id = id; g.c = id / NPER; const int k = id % NPER; g.fi = k / NPT; g.pi = k % NPT; g.vi = g.pi / 3; g.ui = g.pi % 3;
    g.d = g.c / NROLL; g.r = g.c % NROLL; g.dx = g.d / NDY - 3; g.dy = g.d % NDY + 1; g.inp = -60 + 10 * g.r;
    return g;
}
inline void matmul3(const double* A, const double* B, double* C) {
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) { double s = 0; for (int k = 0; k < 3; ++k) s += A[3 * i + k] * B[3 * k + j]; C[3 * i + j] = s; }
}

inline void combo_R(int dx, int dy, int inp, double* Rout) {
    const double pi = 3.14159265358979323846, a = dx * 20.0 * pi / 180.0, b = -dy * 20.0 * pi / 180.0, c = -inp * pi / 180.0;
    const double F[9] = {-1, 0, 0, 0, -1, 0, 0, 0, 1};
    const double Ry[9] = {std::cos(a), 0, std::sin(a), 0, 1, 0, -std::sin(a), 0, std::cos(a)};
    const double Rx[9] = {1, 0, 0, 0, std::cos(b), -std::sin(b), 0, std::sin(b), std::cos(b)};
    const double Rz[9] = {std::cos(c), -std::sin(c), 0, std::sin(c), std::cos(c), 0, 0, 0, 1};
    double T1[9], T2[9], T3[9];
    matmul3(F, Ry, T1); matmul3(T1, Rx, T2); matmul3(T2, F, T3); matmul3(Rz, T3, Rout);
}

struct Model6 {
    std::string pt;
    int nV = 0, nF = 0, W = 0, H = 0;
    double fx = 0, fy = 0, cx = 0, cy = 0, c0[3] = {0, 0, 0}, diag = 0;
    std::vector<double> Vc;
    std::vector<int32_t> F;
    std::vector<uint8_t> fz;
    std::vector<uint8_t> fp;
    std::vector<std::vector<int32_t>> paths[3];
};
static const char MODEL_MAGIC[8] = {'P', '2', 'I', '6', 'M', 'D', 'L', '1'};
template <class T> inline void wr(std::FILE* f, const T* p, size_t n) { if (n && std::fwrite(p, sizeof(T), n, f) != n) throw std::runtime_error("write failed"); }
template <class T> inline void rd(std::FILE* f, T* p, size_t n) { if (n && std::fread(p, sizeof(T), n, f) != n) throw std::runtime_error("read failed (short file)"); }
inline void write_model(const Model6& M, const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "wbx");
    if (!f) throw std::runtime_error("cannot create (exists?): " + path);
    wr(f, MODEL_MAGIC, 8);
    const int32_t hdr[4] = {M.nV, M.nF, M.W, M.H}; wr(f, hdr, 4);
    const double d[10] = {M.fx, M.fy, M.cx, M.cy, M.c0[0], M.c0[1], M.c0[2], M.diag, 0, 0}; wr(f, d, 10);
    wr(f, M.Vc.data(), M.Vc.size()); wr(f, M.F.data(), M.F.size()); wr(f, M.fz.data(), M.fz.size()); wr(f, M.fp.data(), M.fp.size());
    for (int k = 0; k < 3; ++k) {
        const int32_t n = (int32_t)M.paths[k].size(); wr(f, &n, 1);
        for (const auto& p : M.paths[k]) { const int32_t m = (int32_t)p.size(); wr(f, &m, 1); wr(f, p.data(), p.size()); }
    }
    const int32_t ptn = (int32_t)M.pt.size(); wr(f, &ptn, 1); wr(f, M.pt.data(), M.pt.size());
    std::fclose(f);
}
inline Model6 read_model(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    Model6 M; char mg[8]; rd(f, mg, 8);
    if (std::memcmp(mg, MODEL_MAGIC, 8) != 0) { std::fclose(f); throw std::runtime_error("not an init model file: " + path); }
    int32_t hdr[4]; rd(f, hdr, 4); M.nV = hdr[0]; M.nF = hdr[1]; M.W = hdr[2]; M.H = hdr[3];
    double d[10]; rd(f, d, 10); M.fx = d[0]; M.fy = d[1]; M.cx = d[2]; M.cy = d[3]; M.c0[0] = d[4]; M.c0[1] = d[5]; M.c0[2] = d[6]; M.diag = d[7];
    M.Vc.resize((size_t)M.nV * 3); rd(f, M.Vc.data(), M.Vc.size());
    M.F.resize((size_t)M.nF * 3); rd(f, M.F.data(), M.F.size());
    M.fz.resize(M.nF); rd(f, M.fz.data(), M.fz.size()); M.fp.resize(M.nF); rd(f, M.fp.data(), M.fp.size());
    for (int k = 0; k < 3; ++k) {
        int32_t n; rd(f, &n, 1); M.paths[k].resize(n);
        for (auto& p : M.paths[k]) { int32_t m; rd(f, &m, 1); p.resize(m); rd(f, p.data(), p.size()); }
    }
    int32_t ptn; rd(f, &ptn, 1); M.pt.resize(ptn); rd(f, &M.pt[0], (size_t)ptn);
    std::fclose(f);
    return M;
}

inline void grid_pose(const Model6& M, int id, double* R, double* t, double& Z, double& u, double& v) {
    const GridItem g = grid_item(id);
    combo_R(g.dx, g.dy, g.inp, R);
    Z = M.fx * M.diag / (FILLS[g.fi] * (double)M.W);
    u = (double)M.W * (g.ui + 1) / 4.0; v = (double)M.H * (g.vi + 1) / 4.0;
    t[0] = Z * (u - M.cx) / M.fx; t[1] = Z * (v - M.cy) / M.fy; t[2] = Z;
}
inline double zmin_of(const Model6& M, const double* R, const double* t) {
    double zm = 1e300;
    for (int n = 0; n < M.nV; ++n) { const double* p = &M.Vc[3 * (size_t)n]; const double z = R[6] * p[0] + R[7] * p[1] + R[8] * p[2] + t[2]; if (z < zm) zm = z; }
    return zm;
}

static const char TPL_MAGIC[8] = {'P', '2', 'I', '6', 'T', 'P', 'L', '1'};
struct TplHead {
    int32_t id, dx, dy, inp, fi, pi, status, pad;
    double Z, u, v, R[9], t[3], zmin;
    uint8_t rest[256 - 32 - 8 * 16];
};
static_assert(sizeof(TplHead) == 256, "TplHead size");
struct TplFileHead { char magic[8]; int32_t n, W, H, scale; double fx, fy, cx, cy; char pt[32]; uint8_t rest[72]; };
static_assert(sizeof(TplFileHead) == 160, "TplFileHead size");

}

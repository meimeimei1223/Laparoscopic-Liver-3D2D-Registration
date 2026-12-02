#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "pyjson.h"
#include "p2init_core.h"

namespace fs = std::filesystem;
using pj::V;

namespace p2init {
namespace {

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error(m); }
struct Args { std::map<std::string, std::string> kv; std::string get(const std::string& k, const std::string& d = "") const { auto it = kv.find(k); return it == kv.end() ? d : it->second; } };
Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 2; i < argc; ++i) {
        std::string k = argv[i];
        if (k.rfind("--", 0) != 0) fail("unexpected argument " + k);
        if (i + 1 >= argc) fail("missing value for " + k);
        a.kv[k] = argv[++i];
    }
    return a;
}
std::string read_text(const std::string& p) {
    std::ifstream f(p, std::ios::binary); if (!f) fail("cannot read " + p);
    std::ostringstream s; s << f.rdbuf(); return s.str();
}
void write_new_text(const std::string& p, const std::string& s) {
    std::FILE* f = std::fopen(p.c_str(), "wbx"); if (!f) fail("cannot create (exists?): " + p);
    if (!s.empty() && std::fwrite(s.data(), 1, s.size(), f) != s.size()) { std::fclose(f); fail("write failed " + p); }
    std::fclose(f);
}
void write_new_png(const std::string& p, const cv::Mat& m) {
    if (fs::exists(p)) fail("exists (never overwrite): " + p);
    if (!cv::imwrite(p, m)) fail("imwrite failed " + p);
}
std::vector<std::string> split(const std::string& s, char c) {
    std::vector<std::string> out; std::string cur;
    for (char ch : s) { if (ch == c) { if (!cur.empty()) out.push_back(cur); cur.clear(); } else cur += ch; }
    if (!cur.empty()) out.push_back(cur);
    return out;
}
void parallel_for(int n, int threads, const std::function<void(int, int)>& fn) {
    std::atomic<int> next{0}; std::vector<std::thread> th;
    for (int w = 0; w < std::max(1, threads); ++w) th.emplace_back([&, w]() { for (int i; (i = next++) < n;) fn(i, w); });
    for (auto& t : th) t.join();
}
V num(double x) { return V::number(x); }
V inum(long long x) { return V::integer(x); }
V vec_num(const double* x, int n) { V a = V::arr(); for (int i = 0; i < n; ++i) a.a.push_back(num(x[i])); return a; }

long long wrap(long long i, long long n) { if (i < 0) i += n; if (i < 0 || i >= n) fail("index outside"); return i; }
std::vector<long long> int_list(const V* v, const char* what) {
    if (!v || v->t != V::Arr) fail(std::string("missing list ") + what);
    std::vector<long long> o; for (const V& x : v->a) o.push_back((long long)x.num()); return o;
}
Model6 load_model(const std::string& ds, const std::string& pt) {
    Model6 M; M.pt = pt;
    const std::string obj = read_text(ds + "/" + pt + "/model/liver.obj");
    std::vector<double> Vv; std::vector<long long> Fl;
    std::istringstream is(obj); std::string line;
    while (std::getline(is, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("v ", 0) == 0) { std::istringstream ls(line.substr(2)); double x, y, z; if (!(ls >> x >> y >> z)) fail("bad v line"); Vv.push_back(x); Vv.push_back(y); Vv.push_back(z); }
        else if (line.rfind("f ", 0) == 0) {
            std::istringstream ls(line.substr(2)); std::string tok; std::vector<long long> ids;
            while (ls >> tok) ids.push_back(std::stoll(tok.substr(0, tok.find('/'))) - 1);
            for (size_t k = 1; k + 1 < ids.size(); ++k) { Fl.push_back(ids[0]); Fl.push_back(ids[k]); Fl.push_back(ids[k + 1]); }
        }
    }
    M.nV = (int)(Vv.size() / 3); M.nF = (int)(Fl.size() / 3);
    M.F.resize(Fl.size()); for (size_t k = 0; k < Fl.size(); ++k) M.F[k] = (int32_t)wrap(Fl[k], M.nV);
    double s[3] = {0, 0, 0}; for (int n = 0; n < M.nV; ++n) for (int j = 0; j < 3; ++j) s[j] += Vv[3 * (size_t)n + j];
    for (int j = 0; j < 3; ++j) M.c0[j] = s[j] / (double)M.nV;
    M.Vc.resize(Vv.size()); double mx[3] = {-HUGE_VAL, -HUGE_VAL, -HUGE_VAL}, mn[3] = {HUGE_VAL, HUGE_VAL, HUGE_VAL};
    for (int n = 0; n < M.nV; ++n) for (int j = 0; j < 3; ++j) { const double x = Vv[3 * (size_t)n + j] - M.c0[j]; M.Vc[3 * (size_t)n + j] = x; mx[j] = std::max(mx[j], x); mn[j] = std::min(mn[j], x); }
    const double d0 = mx[0] - mn[0], d1 = mx[1] - mn[1], d2 = mx[2] - mn[2]; M.diag = std::sqrt((d0 * d0 + d1 * d1) + d2 * d2);
    const V J = pj::parse(read_text(ds + "/" + pt + "/model/labels.json"));
    const auto lab = int_list(J.get("labels_region"), "labels_region");
    for (long long x : lab) if (x < 0 || x > 5) fail("labels_region outside 0..5");
    const V* rp = J.get("rim_paths"); if (!rp) fail("rim_paths missing");
    const V* srcs[3] = {rp->get("R"), rp->get("L"), J.get("falc_paths")};
    for (int k = 0; k < 3; ++k) {
        if (!srcs[k] || srcs[k]->t != V::Arr) fail("path list missing");
        for (const V& p : srcs[k]->a) { std::vector<int32_t> pp; for (long long v : int_list(&p, "path")) pp.push_back((int32_t)wrap(v, M.nV)); M.paths[k].push_back(pp); }
    }
    const long long nl = (long long)lab.size();
    M.fz.resize(M.nF); M.fp.assign(M.nF, 0);
    std::vector<uint8_t> on[3]; for (int k = 0; k < 3; ++k) { on[k].assign(M.nV, 0); for (auto& pp : M.paths[k]) for (int v : pp) on[k][v] = 1; }
    for (int f = 0; f < M.nF; ++f) {
        const int a = M.F[3 * (size_t)f], b = M.F[3 * (size_t)f + 1], c = M.F[3 * (size_t)f + 2];
        const long long l0 = lab[wrap(a, nl)], l1 = lab[wrap(b, nl)], l2 = lab[wrap(c, nl)];
        M.fz[f] = (uint8_t)((l1 == l2) ? l1 : l0);
        for (int k = 0; k < 3; ++k) if (on[k][a] || on[k][b] || on[k][c]) M.fp[f] |= (uint8_t)(1u << k);
    }

    std::istringstream st(read_text(ds + "/" + pt + "/frame_stems.txt")); std::string fr0; st >> fr0; if (fr0.empty()) fail("frame_stems.txt empty");
    std::istringstream ks(read_text(ds + "/" + pt + "/" + fr0 + "/K.txt")); double kv[6]; for (double& x : kv) if (!(ks >> x)) fail("K.txt short");
    M.fx = kv[0]; M.fy = kv[1]; M.cx = kv[2]; M.cy = kv[3]; M.W = (int)kv[4]; M.H = (int)kv[5];
    return M;
}

struct TplFile {
    TplFileHead h{}; std::vector<uint8_t> buf; size_t rec = 0;
    const TplHead& head(int i) const { return *reinterpret_cast<const TplHead*>(&buf[rec * (size_t)i]); }
    const uint8_t* map(int i) const { return &buf[rec * (size_t)i + sizeof(TplHead)]; }
};
TplFile read_tpl(const std::string& p) {
    TplFile T; std::FILE* f = std::fopen(p.c_str(), "rb"); if (!f) fail("cannot open " + p);
    rd(f, &T.h, 1); if (std::memcmp(T.h.magic, TPL_MAGIC, 8) != 0) { std::fclose(f); fail("not an init template file: " + p); }
    T.rec = sizeof(TplHead) + (size_t)T.h.W * (size_t)T.h.H; T.buf.resize(T.rec * (size_t)T.h.n);
    const size_t chunk = (size_t)1 << 26;
    for (size_t off = 0; off < T.buf.size(); off += chunk) rd(f, &T.buf[off], std::min(chunk, T.buf.size() - off));
    std::fclose(f);
    return T;
}

struct FrameView { cv::Mat valid; double ccx = 0, ccy = 0, r = 0; int icx = 0, icy = 0, ir = 0; };
FrameView frame_view(const std::string& fdir) {
    FrameView F;   // the valid view is the whole image (no scope circle); the circle fields are -1
    const cv::Mat mk = cv::imread(fdir + "/mask.png", cv::IMREAD_GRAYSCALE); if (mk.empty()) fail("mask unreadable " + fdir);
    F.valid = cv::Mat::ones(mk.size(), CV_8U); F.ccx = F.ccy = F.r = -1; F.icx = F.icy = F.ir = -1;
    return F;
}
cv::Mat reduce_valid(const cv::Mat& valid01, int Ws, int Hs) {
    cv::Mat v255 = valid01 * 255, r; cv::resize(v255, r, cv::Size(Ws, Hs), 0, 0, cv::INTER_AREA);
    return (r > 127) / 255;
}

struct Box { double cx = 0, cy = 0, half = 0; bool ok = false; };
Box bbox_half(const cv::Mat& reg8) {
    int x0 = INT32_MAX, x1 = -1, y0 = INT32_MAX, y1 = -1;
    for (int y = 0; y < reg8.rows; ++y) { const int8_t* r = reg8.ptr<int8_t>(y); for (int x = 0; x < reg8.cols; ++x) if (r[x] >= 0) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; y1 = y; } }
    Box b; if (x1 < 0) return b;
    b.ok = true; b.cx = (x0 + x1) / 2.0; b.cy = (y0 + y1) / 2.0; b.half = std::max(x1 - x0, y1 - y0) / 2.0;
    return b;
}

void area_weights(int nin, double a, double b, std::vector<std::vector<std::pair<int, double>>>& W) {
    W.assign(RES, {});
    for (int j = 0; j < RES; ++j) {
        const double X0 = (j - 0.5 - b) / a + 0.5, X1 = (j + 0.5 - b) / a + 0.5;
        for (int k = (int)std::floor(X0); k < (int)std::ceil(X1); ++k) {
            if (k < 0 || k >= nin) continue;
            const double ov = std::min(X1, (double)k + 1) - std::max(X0, (double)k);
            if (ov > 0) W[j].push_back({k, ov * a});
        }
    }
}
struct Crop { cv::Mat reg; cv::Mat l[5]; };
Crop crop128(const cv::Mat& regc8, const cv::Mat* lines01, const Box& b) {
    Crop C;
    const double a = RES / (2.0 * b.half), bx = RES / 2.0 - b.cx * a, by = RES / 2.0 - b.cy * a;
    const cv::Mat Mx = (cv::Mat_<double>(2, 3) << a, 0, bx, 0, a, by);
    cv::Mat r1; cv::Mat regp1; regc8.convertTo(regp1, CV_8U, 1, 1);
    cv::warpAffine(regp1, r1, Mx, cv::Size(RES, RES), cv::INTER_NEAREST);
    r1.convertTo(C.reg, CV_8S, 1, -1);
    std::vector<std::vector<std::pair<int, double>>> wx, wy; area_weights(regc8.cols, a, bx, wx); area_weights(regc8.rows, a, by, wy);
    int ylo = INT32_MAX, yhi = -1; for (int i = 0; i < RES; ++i) for (auto& p : wy[i]) { ylo = std::min(ylo, p.first); yhi = std::max(yhi, p.first); }
    for (int c = 0; c < 5; ++c) {
        C.l[c] = cv::Mat::zeros(RES, RES, CV_8U);
        if (yhi < 0) continue;
        std::vector<std::vector<double>> hx((size_t)(yhi - ylo + 1));
        for (int k = ylo; k <= yhi; ++k) {
            const uint8_t* row = lines01[c].ptr<uint8_t>(k); auto& h = hx[(size_t)(k - ylo)]; h.assign(RES, 0.0); bool any = false;
            for (int j = 0; j < RES; ++j) { double s = 0; for (auto& p : wx[j]) if (row[p.first]) s += p.second; h[j] = s; any = any || s > 0; }
            if (!any) h.clear();
        }
        for (int i = 0; i < RES; ++i) {
            uint8_t* o = C.l[c].ptr<uint8_t>(i);
            for (int j = 0; j < RES; ++j) { double s = 0; for (auto& p : wy[i]) { const auto& h = hx[(size_t)(p.first - ylo)]; if (!h.empty()) s += p.second * h[j]; } o[j] = (uint8_t)(s > 0.15); }
        }
    }
    return C;
}

static const char* LKEYS[5] = {"sil_R", "sil_L", "lig", "rim_R", "rim_L"};
struct Query { Crop c; cv::Mat qdt[5]; int nq[5] = {0, 0, 0, 0, 0}; Box box; int th = 0; std::vector<int> qpix[5]; };
void finish_query(Query& Q) {
    for (int k = 0; k < 5; ++k) {
        Q.nq[k] = cv::countNonZero(Q.c.l[k]); Q.qpix[k].clear();
        for (int p = 0; p < RES * RES; ++p) if (Q.c.l[k].data[p]) Q.qpix[k].push_back(p);
        if (Q.nq[k]) { cv::Mat inv = (Q.c.l[k] == 0) / 255, dt; cv::distanceTransform(inv, dt, cv::DIST_L2, 3); Q.qdt[k] = cv::min(dt, (double)TAU); }
        else Q.qdt[k] = cv::Mat(RES, RES, CV_32F, cv::Scalar((float)TAU));
    }
}
Query real_query(const std::string& fdir, const V& linesFrame) {
    Query Q;
    const cv::Mat z = cv::imread(fdir + "/label_gt.png", cv::IMREAD_UNCHANGED), mk = cv::imread(fdir + "/mask.png", cv::IMREAD_GRAYSCALE);
    if (z.empty() || mk.empty() || z.type() != CV_8U || z.size() != mk.size()) fail("label / mask unreadable or not 8-bit " + fdir);
    cv::Mat reg(z.size(), CV_8S);
    for (int y = 0; y < z.rows; ++y) { const uint8_t* zr = z.ptr<uint8_t>(y); const uint8_t* mr = mk.ptr<uint8_t>(y); int8_t* o = reg.ptr<int8_t>(y);
        for (int x = 0; x < z.cols; ++x) { const int v = zr[x]; if (v == 6 || v == 7) fail("zone 6/7 in " + fdir); o[x] = (int8_t)((v == 255 || v == 5 || !(mr[x] > 127) || v > 5) ? -1 : v); } }
    Q.box = bbox_half(reg); if (!Q.box.ok) fail("no zone pixel inside the mask " + fdir);
    Q.th = std::max(2, (int)std::nearbyint(1.5 * 2 * Q.box.half / RES));
    cv::Mat full[5];
    for (int k = 0; k < 5; ++k) {
        full[k] = cv::Mat::zeros(z.size(), CV_8U);
        const V* e = linesFrame.get(LKEYS[k]); if (!e) fail(std::string("lines entry without ") + LKEYS[k]);
        const V* ls = e->get("lines"); if (!ls || ls->t != V::Arr) fail("lines list missing");
        for (const V& p : ls->a) {
            if (p.a.size() < 2) continue;
            std::vector<cv::Point> pts; for (const V& q : p.a) pts.push_back(cv::Point((int)std::nearbyint(q.a[0].num()), (int)std::nearbyint(q.a[1].num())));
            const std::vector<std::vector<cv::Point>> one{pts}; cv::polylines(full[k], one, false, cv::Scalar(1), Q.th, cv::LINE_8);
        }
    }
    Q.c = crop128(reg, full, Q.box); finish_query(Q);
    return Q;
}

struct Pre { cv::Mat reg, fg, cnt; std::vector<std::vector<cv::Point>> runs[3]; };

Pre preprocess(const Model6& M, const uint8_t* map, int W, int H, const double* K4, const double* R, const double* t, int bw) {
    Pre P; P.reg.create(H, W, CV_8S); P.fg.create(H, W, CV_8U);
    for (int p = 0; p < W * H; ++p) { const int z = map[p] & 7; const int r = (z <= 4) ? z : -1; P.reg.data[p] = (uchar)(int8_t)r; P.fg.data[p] = (uchar)(r >= 0); }
    P.cnt = cv::Mat::zeros(H, W, CV_8U);
    std::vector<std::vector<cv::Point>> cs; cv::findContours(P.fg.clone(), cs, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    cv::drawContours(P.cnt, cs, -1, cv::Scalar(1), 1);
    P.cnt.rowRange(0, bw).setTo(0); P.cnt.rowRange(H - bw, H).setTo(0); P.cnt.colRange(0, bw).setTo(0); P.cnt.colRange(W - bw, W).setTo(0);
    for (int k = 0; k < 3; ++k) {
        for (const auto& pp : M.paths[k]) {
            const size_t m = pp.size(); std::vector<cv::Point> pi(m); std::vector<char> vis(m, 0);
            for (size_t q = 0; q < m; ++q) {
                const double* v = &M.Vc[3 * (size_t)pp[q]];
                const double X = R[0] * v[0] + R[1] * v[1] + R[2] * v[2] + t[0], Y = R[3] * v[0] + R[4] * v[1] + R[5] * v[2] + t[1], Z = R[6] * v[0] + R[7] * v[1] + R[8] * v[2] + t[2];
                const double dz = Z > 1e-6 ? Z : 1.0;
                const double u = std::nearbyint((K4[0] * X + K4[2] * Z) / dz), w = std::nearbyint((K4[1] * Y + K4[3] * Z) / dz);
                const bool ins = u >= 0 && u < W && w >= 0 && w < H;
                pi[q] = cv::Point((int)std::max(-30000.0, std::min(30000.0, u)), (int)std::max(-30000.0, std::min(30000.0, w)));
                if (ins) {
                    bool any = false;
                    for (int yy = std::max(0, pi[q].y - 2); yy <= std::min(H - 1, pi[q].y + 2) && !any; ++yy)
                        for (int xx = std::max(0, pi[q].x - 2); xx <= std::min(W - 1, pi[q].x + 2); ++xx) {
                            const uint8_t b = map[(size_t)yy * W + xx]; if ((b & 7) != 7 && (b >> (3 + k)) & 1) { any = true; break; } }
                    vis[q] = any;
                }
            }
            size_t q = 0;
            while (q + 1 < m) {
                if (vis[q] && vis[q + 1]) { size_t e = q + 1; while (e + 1 < m && vis[e] && vis[e + 1]) ++e; P.runs[k].emplace_back(pi.begin() + (long long)q, pi.begin() + (long long)e + 1); q = e; }
                else ++q;
            }
        }
    }
    return P;
}

void lines_s(const Pre& P, int th, int nb, const cv::Mat& keep01, cv::Mat* out) {
    const int H = P.reg.rows, W = P.reg.cols; cv::Mat L3[3];

    for (int k = 0; k < 3; ++k) { cv::Mat L = cv::Mat::zeros(H, W, CV_8U); if (!P.runs[k].empty()) cv::polylines(L, P.runs[k], false, cv::Scalar(1), th, cv::LINE_8); cv::Mat L01 = (L > 0) / 255; L3[k] = L01 & P.fg; }
    cv::Mat rim = L3[0] | L3[1], nearm; cv::dilate(rim, nearm, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * nb + 1, 2 * nb + 1)));
    cv::Mat edge = P.cnt & (nearm == 0) / 255;
    cv::Mat e0 = edge & ((P.reg == 0) / 255), e1 = edge & ((P.reg == 1) / 255), s0, s1;
    const cv::Mat DK = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(th, th));
    cv::dilate(e0, s0, DK); cv::dilate(e1, s1, DK);
    const cv::Mat* src[5] = {&s0, &s1, &L3[2], &L3[0], &L3[1]};
    for (int c = 0; c < 5; ++c) { cv::Mat s01 = ((*src[c]) > 0) / 255; out[c] = s01 & keep01; }
}
cv::Mat cut_reg(const cv::Mat& reg, const cv::Mat& keep01) { cv::Mat r = reg.clone(); r.setTo(-1, keep01 == 0); return r; }

struct Score { float regU = 0, bandF = 0, total = 0; };
Score score(const Query& Q, const Crop& T) {
    Score s; int same = 0, uni = 0;
    for (int p = 0; p < RES * RES; ++p) { const int t = (int8_t)T.reg.data[p], q = (int8_t)Q.c.reg.data[p]; if (t >= 0 || q >= 0) ++uni; if (t >= 0 && t == q) ++same; }
    s.regU = (float)((double)same / std::max(uni, 1));
    double sc = 0; int cf = 0;
    for (int c = 0; c < 5; ++c) {
        if (Q.nq[c] < 3) continue;
        ++cf; const int nt = cv::countNonZero(T.l[c]);
        if (nt < 3) continue;
        double dtq = 0; const float* qd = Q.qdt[c].ptr<float>(); for (int p = 0; p < RES * RES; ++p) if (T.l[c].data[p]) dtq += qd[p]; dtq /= nt;
        cv::Mat inv = (T.l[c] == 0) / 255, tdt; cv::distanceTransform(inv, tdt, cv::DIST_C, 3);
        double dqt = 0; const float* td = tdt.ptr<float>(); for (int p : Q.qpix[c]) dqt += std::min(td[p], (float)TAU); dqt /= (double)Q.qpix[c].size();
        sc += 1.0 - (0.75 * dqt + 0.25 * dtq) / TAU;
    }
    s.bandF = (float)(cf ? sc / cf : 0.0); s.total = (float)((s.regU + s.bandF) / 2.0);
    return s;
}

struct Cut { int status = 0; Box box; int th = 0; Crop crop; };
Cut cut_template(const Pre& P, const cv::Mat& valid_s) {
    Cut C; cv::Mat regc = cut_reg(P.reg, valid_s); C.box = bbox_half(regc);
    if (!C.box.ok) { C.status = 2; return C; }
    if (2 * C.box.half < MINSIDE) { C.status = 3; return C; }
    C.th = std::max(1, (int)std::nearbyint(1.5 * 2 * C.box.half / RES));
    cv::Mat L[5]; lines_s(P, C.th, 2, valid_s, L);
    C.crop = crop128(regc, L, C.box);
    return C;
}
double Ks4(const Model6& M, int i) {
    const double d = (DIV - 1) / 2.0;
    return i == 0 ? M.fx / DIV : i == 1 ? M.fy / DIV : i == 2 ? (M.cx - d) / DIV : (M.cy - d) / DIV;
}

struct ScoreRec { float regU, bandF, total, bcx, bcy, bhalf; int32_t status, th; };
static const char SCORE_MAGIC[8] = {'P', '2', 'I', '6', 'S', 'C', 'R', '1'};
void write_scores(const std::string& p, const std::vector<ScoreRec>& S) {
    std::FILE* f = std::fopen(p.c_str(), "wbx"); if (!f) fail("cannot create (exists?): " + p);
    wr(f, SCORE_MAGIC, 8); const int32_t n = (int32_t)S.size(); wr(f, &n, 1); wr(f, S.data(), S.size()); std::fclose(f);
}
std::vector<ScoreRec> read_scores(const std::string& p) {
    std::FILE* f = std::fopen(p.c_str(), "rb"); if (!f) fail("cannot open " + p);
    char mg[8]; rd(f, mg, 8); if (std::memcmp(mg, SCORE_MAGIC, 8) != 0) { std::fclose(f); fail("not a score file " + p); }
    int32_t n; rd(f, &n, 1); std::vector<ScoreRec> S((size_t)n); rd(f, S.data(), S.size()); std::fclose(f); return S;
}
void write_query_files(const std::string& base, const Query& Q) {
    cv::Mat bits = cv::Mat::zeros(RES, RES, CV_8U);
    for (int c = 0; c < 5; ++c) bits |= Q.c.l[c] * (1 << c);
    cv::Mat regp1; Q.c.reg.convertTo(regp1, CV_8U, 1, 1);
    write_new_png(base + "_reg_plus1.png", regp1); write_new_png(base + "_linebits.png", bits);
}
V query_json(const Query& Q) {
    V o = V::obj(); o.set("box_cx", num(Q.box.cx)); o.set("box_cy", num(Q.box.cy)); o.set("box_half", num(Q.box.half)); o.set("th", inum(Q.th));
    V nq = V::arr(); for (int c = 0; c < 5; ++c) nq.a.push_back(inum(Q.nq[c])); o.set("nq", nq); return o;
}

std::vector<std::string> frame_list(const std::string& ds, const std::string& pt, const std::string& spec) {
    std::vector<std::string> all; std::istringstream st(read_text(ds + "/" + pt + "/frame_stems.txt")); std::string s; while (st >> s) all.push_back(s);
    if (spec == "all") return all;
    const auto want = split(spec, ',');
    for (const auto& w : want) if (std::find(all.begin(), all.end(), w) == all.end()) fail("frame not in frame_stems.txt: " + w);
    return want;
}
int cmd_model(const Args& a) {
    const Model6 M = load_model(a.get("--ds"), a.get("--pt"));
    write_model(M, a.get("--out"));
    int np[3]; for (int k = 0; k < 3; ++k) { np[k] = 0; for (auto& p : M.paths[k]) np[k] += (int)p.size(); }
    std::printf("model %s nV %d nF %d W %d H %d fx %.6f cx %.6f cy %.6f diag %.6f c0 %.6f %.6f %.6f path vertices %d %d %d\n",
                M.pt.c_str(), M.nV, M.nF, M.W, M.H, M.fx, M.cx, M.cy, M.diag, M.c0[0], M.c0[1], M.c0[2], np[0], np[1], np[2]);
    return 0;
}
int cmd_score(const Args& a) {
    const auto t0 = std::chrono::steady_clock::now();
    const Model6 M = read_model(a.get("--model")); const TplFile T = read_tpl(a.get("--tpl"));
    if (T.h.scale != DIV || T.h.W != M.W / DIV || T.h.H != M.H / DIV || T.h.n != NTPL) fail("template file does not match the model / grid");
    const std::string ds = a.get("--ds"), out = a.get("--out"), set = a.get("--set"), pt = a.get("--pt");
    if (pt != M.pt) fail("--pt differs from the model");
    const int threads = std::stoi(a.get("--threads", "8"));
    const V LJ = pj::parse(read_text(a.get("--lines"))); const V* LF = LJ.get("frames"); if (!LF) fail("lines JSON has no frames");
    const auto frames = frame_list(ds, pt, a.get("--frames", "all"));
    fs::create_directories(out);
    const int nf = (int)frames.size(); std::vector<Query> Q(nf); std::vector<cv::Mat> vs(nf); std::vector<FrameView> FV(nf);
    for (int i = 0; i < nf; ++i) {
        const std::string fdir = ds + "/" + pt + "/" + frames[i];
        FV[i] = frame_view(fdir); vs[i] = reduce_valid(FV[i].valid, T.h.W, T.h.H);
        const V* e = LF->get(pt + "/" + frames[i]); if (!e) fail("lines JSON has no entry " + pt + "/" + frames[i]);
        Q[i] = real_query(fdir, *e);
        write_query_files(out + "/query_" + set + "_" + pt + "_" + frames[i], Q[i]);
    }
    std::vector<std::vector<ScoreRec>> S(nf, std::vector<ScoreRec>(NTPL));
    const double K4[4] = {Ks4(M, 0), Ks4(M, 1), Ks4(M, 2), Ks4(M, 3)};
    parallel_for(NTPL, threads, [&](int id, int) {
        const TplHead& h = T.head(id);
        if (h.status != 0) { for (int i = 0; i < nf; ++i) S[i][id] = ScoreRec{0, 0, 0, 0, 0, 0, 1, 0}; return; }
        const Pre P = preprocess(M, T.map(id), T.h.W, T.h.H, K4, h.R, h.t, 1);
        for (int i = 0; i < nf; ++i) {
            const Cut C = cut_template(P, vs[i]);
            ScoreRec r{0, 0, 0, (float)C.box.cx, (float)C.box.cy, (float)C.box.half, C.status, C.th};
            if (C.status == 0) { const Score sc = score(Q[i], C.crop); r.regU = sc.regU; r.bandF = sc.bandF; r.total = sc.total; }
            S[i][id] = r;
        }
    });
    V rep = V::obj(); rep.set("set", V::str(set)); rep.set("pt", V::str(pt)); V fr = V::obj();
    for (int i = 0; i < nf; ++i) {
        write_scores(out + "/scores_" + set + "_" + pt + "_" + frames[i] + ".bin", S[i]);
        int cnt[4] = {0, 0, 0, 0}; for (auto& r : S[i]) cnt[std::min(3, std::max(0, (int)r.status))]++;
        V o = query_json(Q[i]); o.set("circle_cx", num(FV[i].ccx)); o.set("circle_cy", num(FV[i].ccy)); o.set("circle_r", num(FV[i].r)); o.set("circle_r098_int", inum(FV[i].ir));
        o.set("n_ok", inum(cnt[0])); o.set("n_not_made", inum(cnt[1])); o.set("n_empty", inum(cnt[2])); o.set("n_tiny", inum(cnt[3]));
        fr.set(frames[i], o);
    }
    rep.set("frames", fr);
    rep.set("seconds", num(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()));
    write_new_text(out + "/score_" + set + "_" + pt + ".json", pj::dump(rep, 1, false));
    std::printf("init score %s %s: %d frames x %d templates in %.1f s\n", set.c_str(), pt.c_str(), nf, NTPL, rep.get("seconds")->num());
    return 0;
}

struct Best { float total = 0; int id = -1; };

static const cv::Scalar LCOL[5] = {cv::Scalar(60, 60, 255), cv::Scalar(255, 120, 40), cv::Scalar(0, 230, 255), cv::Scalar(255, 60, 255), cv::Scalar(255, 255, 60)};

}

static const int FTH = 2;

// minimal rotation Rc (row-major) with Rc a = b, a = ta / |ta|, b = tb / |tb|: axis a x b, angle acos(a . b)
// (Rodrigues: Rc = I + sin(th) K + (1 - cos(th)) K^2, K = [k]x of the unit axis); identity if a and b coincide. Returns the angle in degrees.
static double rot_a_to_b(const double* ta, const double* tb, double* Rc) {
    const double na = std::sqrt(ta[0] * ta[0] + ta[1] * ta[1] + ta[2] * ta[2]), nb = std::sqrt(tb[0] * tb[0] + tb[1] * tb[1] + tb[2] * tb[2]);
    if (!(na > 0) || !(nb > 0)) fail("zero centre vector");
    const double av[3] = {ta[0] / na, ta[1] / na, ta[2] / na}, bv[3] = {tb[0] / nb, tb[1] / nb, tb[2] / nb};
    const double c[3] = {av[1] * bv[2] - av[2] * bv[1], av[2] * bv[0] - av[0] * bv[2], av[0] * bv[1] - av[1] * bv[0]};
    const double s = std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
    const double dt = std::max(-1.0, std::min(1.0, av[0] * bv[0] + av[1] * bv[1] + av[2] * bv[2]));
    for (int k = 0; k < 9; ++k) Rc[k] = (k % 4 == 0) ? 1.0 : 0.0;
    if (!(s > 1e-12)) return 0.0;
    const double th = std::acos(dt), k[3] = {c[0] / s, c[1] / s, c[2] / s}, st = std::sin(th), vt = 1.0 - std::cos(th);
    const double K[9] = {0, -k[2], k[1], k[2], 0, -k[0], -k[1], k[0], 0};
    double K2[9]; for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) K2[3 * i + j] = K[3 * i] * K[j] + K[3 * i + 1] * K[3 + j] + K[3 * i + 2] * K[6 + j];
    for (int q = 0; q < 9; ++q) Rc[q] += st * K[q] + vt * K2[q];
    return th * 180.0 / 3.14159265358979323846;
}
int cmd_select(const Args& a) {
    const Model6 M = read_model(a.get("--model")); const TplFile T = read_tpl(a.get("--tpl"));
    const std::string sdir = a.get("--scores"), set = a.get("--set"), grp = a.get("--group"), ds = a.get("--ds"), out = a.get("--out");
    const auto frames = split(a.get("--frames"), ',');
    std::vector<std::vector<ScoreRec>> S; for (const auto& f : frames) S.push_back(read_scores(sdir + "/scores_" + set + "_" + M.pt + "_" + f + ".bin"));
    for (auto& sf : S) if ((int)sf.size() != NTPL) fail("score file size");
    std::vector<double> mean(NTPL, 0.0);
    for (int id = 0; id < NTPL; ++id) { double s = 0; for (auto& sf : S) s += sf[(size_t)id].status == 0 ? (double)sf[(size_t)id].total : 0.0; mean[id] = s / (double)frames.size(); }
    std::vector<int> order(NTPL); for (int i = 0; i < NTPL; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return mean[x] > mean[y]; });
    const int best = order[0]; const TplHead& h = T.head(best);
    if (h.status != 0) fail("the chosen template was not made");
    auto tpl_json = [&](int id) { const GridItem q = grid_item(id); V o = V::obj(); o.set("template", inum(id)); o.set("combo", inum(id / NPER)); o.set("dx", inum(q.dx)); o.set("dy", inum(q.dy));
        o.set("inp", inum(q.inp)); o.set("fill", num(FILLS[q.fi])); o.set("fi", inum(q.fi)); o.set("pi", inum(q.pi)); o.set("mean_total", num(mean[id])); return o; };
    V rep = V::obj(); rep.set("rule", V::str("one template per group (highest mean score over the frames of the group); per frame: square size and square centre, then the model rotated with the view ray")); rep.set("set", V::str(set)); rep.set("pt", V::str(M.pt)); rep.set("group", V::str(grp));
    V top = V::arr(); for (int i = 0; i < 20; ++i) top.a.push_back(tpl_json(order[i])); rep.set("group_top20", top);
    V chosen = tpl_json(best); chosen.set("second_mean", num(mean[order[1]])); chosen.set("gap_to_2nd", num(mean[best] - mean[order[1]])); rep.set("chosen", chosen);
    const GridItem g = grid_item(best); const int W = T.h.W, H = T.h.H; const uint8_t* mp = T.map(best); const double d = (DIV - 1) / 2.0;
    V perf = V::obj(), poses = V::obj();
    for (size_t i = 0; i < frames.size(); ++i) {
        const std::string fdir = ds + "/" + M.pt + "/" + frames[i];
        const FrameView F = frame_view(fdir); const cv::Mat vs = reduce_valid(F.valid, W, H);
        double sx = 0, sy = 0; long n = 0; int tx0 = W, tx1 = -1, ty0 = H, ty1 = -1;
        for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) if ((mp[(size_t)y * W + x] & 7) <= 4 && vs.at<uint8_t>(y, x)) { sx += x; sy += y; ++n;
            tx0 = std::min(tx0, x); tx1 = std::max(tx1, x); ty0 = std::min(ty0, y); ty1 = std::max(ty1, y); }
        const cv::Mat lab = cv::imread(fdir + "/label_gt.png", cv::IMREAD_UNCHANGED), mk = cv::imread(fdir + "/mask.png", cv::IMREAD_GRAYSCALE);
        if (lab.empty() || mk.empty() || lab.type() != CV_8U || lab.size() != mk.size()) fail("label / mask unreadable " + fdir);
        double lx = 0, ly = 0; long nl = 0; int lx0 = INT32_MAX, lx1 = -1, ly0 = INT32_MAX, ly1 = -1;
        for (int y = 0; y < lab.rows; ++y) { const uint8_t* lr = lab.ptr<uint8_t>(y); const uint8_t* mr = mk.ptr<uint8_t>(y); for (int x = 0; x < lab.cols; ++x) if (lr[x] <= 4 && mr[x] > 127) { lx += x; ly += y; ++nl; lx0 = std::min(lx0, x); lx1 = std::max(lx1, x); ly0 = std::min(ly0, y); ly1 = std::max(ly1, y); } }
        if (n == 0 || nl == 0) fail("no visible template zone pixel or no labelled liver pixel in " + M.pt + "/" + frames[i]);
        const double bx = DIV * (sx / n) + d, by = DIV * (sy / n) + d, qx = lx / nl, qy = ly / nl, Z = h.t[2];
        double tp[3] = {h.t[0] + Z * (qx - bx) / M.fx, h.t[1] + Z * (qy - by) / M.fy, h.t[2]};
        double zmin = zmin_of(M, h.R, tp);

        const double bcx = DIV * ((tx0 + tx1) / 2.0) + d, bcy = DIV * ((ty0 + ty1) / 2.0) + d, ht = DIV * (std::max(tx1 - tx0, ty1 - ty0) / 2.0) + d;
        const double qcx = (lx0 + lx1) / 2.0, qcy = (ly0 + ly1) / 2.0, hq = std::max(lx1 - lx0, ly1 - ly0) / 2.0;
        double Zp = 0, up = 0, vp = 0, push = 0, Zf = 0;
        double Rp[9], Rc[9], b6deg = 0;   // the pose rotation Rp = Rc h.R (Rc: the minimal rotation from the template centre ray to the placed centre ray)
        {
            if (!(hq > 0) || !(ht > 0)) fail("empty square in " + M.pt + "/" + frames[i]);
            Zp = Z * ht / hq; up = qcx - (bcx - h.u) * Z / Zp; vp = qcy - (bcy - h.v) * Z / Zp; Zf = Zp;
            tp[0] = Zp * (up - M.cx) / M.fx; tp[1] = Zp * (vp - M.cy) / M.fy; tp[2] = Zp;
            b6deg = rot_a_to_b(h.t, tp, Rc);   // the ray of t' does not change with the push below, so Rc is fixed here
            for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) Rp[3 * r + c] = Rc[3 * r] * h.R[c] + Rc[3 * r + 1] * h.R[3 + c] + Rc[3 * r + 2] * h.R[6 + c];
            zmin = zmin_of(M, Rp, tp);
            if (zmin < PLACE_ZMIN) { push = PLACE_ZMIN - zmin; Zf = Zp + push; tp[0] = Zf * (up - M.cx) / M.fx; tp[1] = Zf * (vp - M.cy) / M.fy; tp[2] = Zf; zmin = zmin_of(M, Rp, tp); }
        }
        double tm[3]; for (int j = 0; j < 3; ++j) tm[j] = tp[j] - (Rp[3 * j] * M.c0[0] + Rp[3 * j + 1] * M.c0[1] + Rp[3 * j + 2] * M.c0[2]);
        const ScoreRec& r = S[i][(size_t)best];
        V pl = V::obj(); pl.set("template", inum(best)); pl.set("Z", num(Z)); pl.set("t_template", vec_num(h.t, 3));
        V tc = V::arr(); tc.a = {num(bx), num(by), inum(n)}; pl.set("template_centroid", tc);
        V lc = V::arr(); lc.a = {num(qx), num(qy), inum(nl)}; pl.set("liver_centroid", lc);
        V sh = V::arr(); sh.a = {num(qx - bx), num(qy - by)}; pl.set("shift_px", sh);
        pl.set("t_prime", vec_num(tp, 3)); pl.set("u_prime", num(M.fx * tp[0] / tp[2] + M.cx)); pl.set("v_prime", num(M.fy * tp[1] / tp[2] + M.cy)); pl.set("zmin_placed", num(zmin));
        { V tb = V::arr(); tb.a = {num(bcx), num(bcy), num(ht)}; pl.set("tpl_box_full", tb); V qb = V::arr(); qb.a = {num(qcx), num(qcy), num(hq)}; pl.set("query_box", qb);
          pl.set("Z_prime", num(Zp)); pl.set("push_mm", num(push)); pl.set("Z_final", num(Zf)); }
        { V bo = V::obj(); V Rcj = V::arr(), Rtj = V::arr(); for (int j = 0; j < 3; ++j) { Rcj.a.push_back(vec_num(&Rc[3 * j], 3)); Rtj.a.push_back(vec_num(&h.R[3 * j], 3)); }
          bo.set("Rc", Rcj); bo.set("angle_deg", num(b6deg)); bo.set("R_template", Rtj); pl.set("rotate_with_ray", bo); }
        pl.set("crop_status", inum(r.status)); pl.set("regU", num(r.regU)); pl.set("bandF", num(r.bandF)); pl.set("total", num(r.total));
        V pe = V::obj(); V Rj = V::arr(); for (int j = 0; j < 3; ++j) Rj.a.push_back(vec_num(&Rp[3 * j], 3));
        pe.set("R", Rj); pe.set("t", vec_num(tm, 3)); pe.set("t_centre_camera", vec_num(tp, 3));
        pe.set("source", V::str("group " + grp + " template " + std::to_string(best) + " (dx " + std::to_string(g.dx) + " dy " + std::to_string(g.dy) +
                                " inp " + std::to_string(g.inp) + " fill " + std::to_string(FILLS[g.fi]).substr(0, 4) + " point " + std::to_string(g.pi) + "), square size and square centre, rotated with the view ray"));
        V arr1 = V::arr(); arr1.a.push_back(pe); poses.set(frames[i], arr1);
        V fo = V::obj(); fo.set("placement", pl); perf.set(frames[i], fo);
    }
    rep.set("frames", perf);
    V pj_ = V::obj(); pj_.set("format", V::str("classmatch-candidates")); pj_.set("version", inum(1)); pj_.set("patient", V::str(M.pt));
    pj_.set("note", V::str("initial pose: one template of group " + grp + " (set " + set + "), square size and square centre per frame. frames[f6][0]: p_cam = R p_model + t, OpenCV camera mm, p_model = CT mm."));
    pj_.set("frames", poses);
    fs::create_directories(out);
    write_new_text(out + "/select_" + set + "_" + grp + ".json", pj::dump(rep, 1, false));
    write_new_text(out + "/init_" + set + "_" + grp + ".json", pj::dump(pj_, 1, false));
    std::printf("init select %s %s: template %d (dx %d dy %d inp %d fill %.2f point %d) mean %.6f, second %.6f\n", set.c_str(), grp.c_str(), best, g.dx, g.dy, g.inp, FILLS[g.fi], g.pi, mean[best], mean[order[1]]);
    return 0;
}

// GUI view (read only, writes nothing): one template as init-score saw it for one frame. Reads the template's record from the
// template file (header + one record, no other template), then the same preprocess / cut_template / crop128 as cmd_score:
// reg128 = zones of the 128 x 128 crop (-1 = none, 0..4), bits128 = the five line masks of the crop (bit c = LKEYS[c]),
// box3 = the crop square (cx, cy, half) in template-grid pixels, status = the cut status (0 = scored). The template's own map
// (W x H grid of DIV px, zone in bits 0-2, 7 = none, line k in bit 3 + k) and its pose (R 9, t 3, Z, u, v) are copied out as well.
int template_view(const std::string& modelPath, const std::string& tplPath, int id, const std::string& frameDir, int8_t* reg128, uint8_t* bits128,
                  double* box3, int* status, uint8_t* map, int mapCap, int* Wo, int* Ho, double* head15) {
    if (id < 0 || id >= NTPL) fail("template id outside the grid");
    const Model6 M = read_model(modelPath);
    std::FILE* f = std::fopen(tplPath.c_str(), "rb"); if (!f) fail("cannot open " + tplPath);
    TplFileHead fh{}; rd(f, &fh, 1);
    if (std::memcmp(fh.magic, TPL_MAGIC, 8) != 0) { std::fclose(f); fail("not an init template file: " + tplPath); }
    if (fh.scale != DIV || fh.W != M.W / DIV || fh.H != M.H / DIV || fh.n != NTPL) { std::fclose(f); fail("template file does not match the model / grid"); }
    const size_t rec = sizeof(TplHead) + (size_t)fh.W * (size_t)fh.H;
    if (_fseeki64(f, (long long)sizeof(TplFileHead) + (long long)rec * id, SEEK_SET) != 0) { std::fclose(f); fail("seek failed in " + tplPath); }
    TplHead h{}; rd(f, &h, 1); std::vector<uint8_t> mp((size_t)fh.W * fh.H); rd(f, mp.data(), mp.size()); std::fclose(f);
    *Wo = fh.W; *Ho = fh.H;
    if (map && mapCap >= (int)mp.size()) std::memcpy(map, mp.data(), mp.size());
    for (int k = 0; k < 9; ++k) head15[k] = h.R[k];
    for (int k = 0; k < 3; ++k) head15[9 + k] = h.t[k];
    head15[12] = h.Z; head15[13] = h.u; head15[14] = h.v;
    *status = h.status; box3[0] = box3[1] = box3[2] = 0;
    for (int p = 0; p < RES * RES; ++p) { reg128[p] = -1; bits128[p] = 0; }
    if (h.status != 0) return 0;
    const double K4[4] = {Ks4(M, 0), Ks4(M, 1), Ks4(M, 2), Ks4(M, 3)};
    const Pre P = preprocess(M, mp.data(), fh.W, fh.H, K4, h.R, h.t, 1);
    const cv::Mat vs = reduce_valid(frame_view(frameDir).valid, fh.W, fh.H);
    const Cut C = cut_template(P, vs);
    *status = C.status; box3[0] = C.box.cx; box3[1] = C.box.cy; box3[2] = C.box.half;
    if (C.status != 0) return 0;
    for (int p = 0; p < RES * RES; ++p) {
        reg128[p] = (int8_t)C.crop.reg.data[p];
        uint8_t b = 0; for (int c = 0; c < 5; ++c) if (C.crop.l[c].data[p]) b |= (uint8_t)(1u << c);
        bits128[p] = b;
    }
    return 0;
}

int main_init(int argc, char** argv) {
    try {
        const std::string cmd = argv[1]; const Args a = parse_args(argc, argv);
        if (cmd == "init-model") return cmd_model(a);
        if (cmd == "init-score") return cmd_score(a);
        if (cmd == "init-select") return cmd_select(a);
        std::fprintf(stderr, "unknown init command %s\n", cmd.c_str()); return 2;
    } catch (const std::exception& e) { std::fprintf(stderr, "init ERROR: %s\n", e.what()); return 1; }
}

}

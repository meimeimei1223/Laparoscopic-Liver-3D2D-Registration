#include "Line3dVis.h"
#include "Sil3dOutline.h"
#include <algorithm>
#include <cfloat>
#include <cstdarg>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include "GpuOutline.h"
#include "OrderAlign.h"

namespace cmdr {
namespace line3d {

namespace {
inline double d2pt(const double* a, const double* b) { const double x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2]; return x * x + y * y + z * z; }

inline double d2seg(const double* q, const double* a, const double* b, double* o = nullptr) {
    const double ab[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    const double aq[3] = {q[0] - a[0], q[1] - a[1], q[2] - a[2]};
    const double L2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    double t = L2 > 0 ? (ab[0] * aq[0] + ab[1] * aq[1] + ab[2] * aq[2]) / L2 : 0.0;
    t = std::max(0.0, std::min(1.0, t));
    const double p[3] = {a[0] + t * ab[0], a[1] + t * ab[1], a[2] + t * ab[2]};
    if (o) { o[0] = p[0]; o[1] = p[1]; o[2] = p[2]; }
    return d2pt(q, p);
}
std::string fmtS(const char* f, ...) {
    char buf[1024]; va_list ap; va_start(ap, f); std::vsnprintf(buf, sizeof buf, f, ap); va_end(ap); return buf;
}

struct ZbScratch {
    std::vector<double> qx, qy, z, u, v; std::vector<double> zinv;
    std::vector<int> up, tileStart, tilePix;
    std::vector<int> pix[kLayers]; std::vector<double> Zs[kLayers]; std::vector<uint8_t> inView[kLayers];
};
ZbScratch& zbScratch() { thread_local ZbScratch s; return s; }
void zbufferBox(const std::vector<double>& V, const std::vector<uint32_t>& F, const double A[3][3], const double t[3], const VisCam& K,
                int x0b, int y0b, int x1b, int y1b, ZbScratch& S)
{
    const size_t nV = V.size() / 3, nF = F.size() / 3;
    const int BW = x1b - x0b + 1, BH = y1b - y0b + 1;
    const int TW = (BW + 7) >> 3, TH = (BH + 7) >> 3;
    S.zinv.assign(S.up.size(), 0.0);
    S.tileStart.assign((size_t)TW * TH + 1, 0); S.tilePix.resize(S.up.size());
    for (int k : S.up) ++S.tileStart[(size_t)((k / BW) >> 3) * TW + (size_t)((k % BW) >> 3) + 1];
    for (size_t i = 1; i < S.tileStart.size(); ++i) S.tileStart[i] += S.tileStart[i - 1];
    { std::vector<int> fillPos(S.tileStart.begin(), S.tileStart.end() - 1);
      for (int j = 0; j < (int)S.up.size(); ++j) { const int k = S.up[(size_t)j]; S.tilePix[(size_t)fillPos[(size_t)((k / BW) >> 3) * TW + (size_t)((k % BW) >> 3)]++] = j; } }
    S.qx.resize(nV); S.qy.resize(nV); S.z.resize(nV); S.u.resize(nV); S.v.resize(nV);
    for (size_t i = 0; i < nV; ++i) {
        const double* p = &V[i * 3];
        double q[3]; for (int r = 0; r < 3; ++r) q[r] = A[r][0] * p[0] + A[r][1] * p[1] + A[r][2] * p[2] + t[r];
        S.qx[i] = q[0]; S.qy[i] = q[1]; S.z[i] = q[2];
        if (q[2] > 1e-6) { S.u[i] = K.fx * q[0] / q[2] + K.cx; S.v[i] = K.fy * q[1] / q[2] + K.cy; } else { S.u[i] = S.v[i] = 0; }
    }
    const double off = K.off;
    auto pixRange = [&](double lo, double hi, int a0, int b0, int& a, int& b) {
        a = (int)std::ceil(std::max(lo - off, (double)a0 - 1.0)); b = (int)std::floor(std::min(hi - off, (double)b0 + 1.0));
        a = std::max(a, a0); b = std::min(b, b0);
    };
    auto raster = [&](double u0, double u1, double u2, double v0, double v1, double v2, double iz0, double iz1, double iz2) {
        const double area = (u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0);
        if (area == 0.0) return;
        int x0, x1, y0, y1;
        pixRange(std::min(u0, std::min(u1, u2)), std::max(u0, std::max(u1, u2)), x0b, x1b, x0, x1);
        pixRange(std::min(v0, std::min(v1, v2)), std::max(v0, std::max(v1, v2)), y0b, y1b, y0, y1);
        if (x0 > x1 || y0 > y1) return;
        const double sg = area > 0 ? 1.0 : -1.0, ia = 1.0 / area;
        for (int ty = (y0 - y0b) >> 3; ty <= (y1 - y0b) >> 3; ++ty) for (int tx = (x0 - x0b) >> 3; tx <= (x1 - x0b) >> 3; ++tx) {
            const size_t tk = (size_t)ty * TW + (size_t)tx;
            for (int j = S.tileStart[tk]; j < S.tileStart[tk + 1]; ++j) {
                const int pj = S.tilePix[(size_t)j], k = S.up[(size_t)pj];
                const int x = k % BW + x0b, y = k / BW + y0b;
                if (x < x0 || x > x1 || y < y0 || y > y1) continue;
                const double sx = x + off, sy = y + off;
                const double w0 = (u1 - sx) * (v2 - sy) - (u2 - sx) * (v1 - sy);
                const double w1 = (u2 - sx) * (v0 - sy) - (u0 - sx) * (v2 - sy);
                const double w2 = (u0 - sx) * (v1 - sy) - (u1 - sx) * (v0 - sy);
                if (w0 * sg < 0 || w1 * sg < 0 || w2 * sg < 0) continue;
                const double iz = (w0 * iz0 + w1 * iz1 + w2 * iz2) * ia;
                double& Z = S.zinv[(size_t)pj];
                if (iz > Z) Z = iz;
            }
        }
    };
    const double zN = kVisNearMm;
    for (size_t f = 0; f < nF; ++f) {
        const uint32_t iv[3] = {F[f * 3], F[f * 3 + 1], F[f * 3 + 2]};
        const bool in0 = S.z[iv[0]] >= zN, in1 = S.z[iv[1]] >= zN, in2 = S.z[iv[2]] >= zN;
        if (in0 && in1 && in2) { raster(S.u[iv[0]], S.u[iv[1]], S.u[iv[2]], S.v[iv[0]], S.v[iv[1]], S.v[iv[2]], 1.0 / S.z[iv[0]], 1.0 / S.z[iv[1]], 1.0 / S.z[iv[2]]); continue; }
        if (!in0 && !in1 && !in2) continue;
        double poly[4][3]; int np = 0;
        for (int k = 0; k < 3; ++k) {
            const uint32_t a = iv[k], b = iv[(k + 1) % 3];
            const double pa[3] = {S.qx[a], S.qy[a], S.z[a]}, pb[3] = {S.qx[b], S.qy[b], S.z[b]};
            const bool ia = pa[2] >= zN, ib = pb[2] >= zN;
            if (ia) { for (int r = 0; r < 3; ++r) poly[np][r] = pa[r]; ++np; }
            if (ia != ib) { const double s0 = (zN - pa[2]) / (pb[2] - pa[2]); for (int r = 0; r < 3; ++r) poly[np][r] = pa[r] + s0 * (pb[r] - pa[r]); poly[np][2] = zN; ++np; }
        }
        for (int k = 1; k + 1 < np; ++k) {
            const int id[3] = {0, k, k + 1}; double uu[3], vv[3], iz[3];
            for (int j = 0; j < 3; ++j) { const double* q = poly[id[j]]; uu[j] = K.fx * q[0] / q[2] + K.cx; vv[j] = K.fy * q[1] / q[2] + K.cy; iz[j] = 1.0 / q[2]; }
            raster(uu[0], uu[1], uu[2], vv[0], vv[1], vv[2], iz[0], iz[1], iz[2]);
        }
    }
}

inline bool projSample(const double A[3][3], const double t[3], const VisCam& cam_, const double* X, int& ix, int& iy, double& Zs)
{
    const double Y[3] = {A[0][0] * X[0] + A[0][1] * X[1] + A[0][2] * X[2] + t[0], A[1][0] * X[0] + A[1][1] * X[1] + A[1][2] * X[2] + t[1], A[2][0] * X[0] + A[2][1] * X[1] + A[2][2] * X[2] + t[2]};
    if (!(Y[2] >= kVisNearMm)) return false;
    const double u = cam_.fx * Y[0] / Y[2] + cam_.cx, v = cam_.fy * Y[1] / Y[2] + cam_.cy;
    const double px = std::floor(u - cam_.off + 0.5), py = std::floor(v - cam_.off + 0.5);
    if (!(px >= 0 && py >= 0 && px < cam_.W && py < cam_.H)) return false;
    ix = (int)px; iy = (int)py; Zs = Y[2];
    return true;
}

struct VisBvh {
    struct Nd { double mn[3], mx[3]; int lo, hi, l, r; };
    std::vector<double> pts; std::vector<int> idx; std::vector<Nd> nd; std::vector<int> inv;
};
VisBvh& visBvh() { thread_local VisBvh k; return k; }
inline double box2v(const double* q, const double* mn, const double* mx)
{
    double g[3];
    for (int a = 0; a < 3; ++a) g[a] = q[a] < mn[a] ? mn[a] - q[a] : (q[a] > mx[a] ? q[a] - mx[a] : 0.0);
    return g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
}

void buildVisBvh(const std::vector<double>& pts, const std::vector<int>& orig, const std::vector<uint8_t>& vis, VisBvh& K)
{
    const int n = (int)orig.size();
    K.inv.resize((size_t)n);
    for (int t = 0; t < n; ++t) K.inv[(size_t)orig[(size_t)t]] = t;
    K.idx.clear(); K.pts.clear(); K.nd.clear();
    for (int i = 0; i < n; ++i) if (vis[(size_t)i]) { const int t = K.inv[(size_t)i]; K.idx.push_back(t); K.pts.insert(K.pts.end(), {pts[(size_t)t * 3], pts[(size_t)t * 3 + 1], pts[(size_t)t * 3 + 2]}); }
    const int m = (int)K.idx.size();
    if (m == 0) return;
    struct Job { int node, lo, hi; };
    Job st[128]; int top = 0;
    K.nd.push_back(VisBvh::Nd{}); st[top++] = {0, 0, m};
    while (top > 0) {
        const Job j = st[--top];
        VisBvh::Nd d; d.lo = j.lo; d.hi = j.hi; d.l = d.r = -1;
        for (int a = 0; a < 3; ++a) { d.mn[a] = DBL_MAX; d.mx[a] = -DBL_MAX; }
        for (int k = j.lo; k < j.hi; ++k) for (int a = 0; a < 3; ++a) { const double v = K.pts[(size_t)k * 3 + a]; d.mn[a] = std::min(d.mn[a], v); d.mx[a] = std::max(d.mx[a], v); }
        if (j.hi - j.lo > 4 && top + 2 <= 128) {
            const int mid = (j.lo + j.hi) / 2;
            d.l = (int)K.nd.size(); K.nd.push_back(VisBvh::Nd{}); d.r = (int)K.nd.size(); K.nd.push_back(VisBvh::Nd{});
            st[top++] = {d.r, mid, j.hi}; st[top++] = {d.l, j.lo, mid};
        }
        K.nd[(size_t)j.node] = d;
    }
}

int nearestUniqueKd(const VisBvh& K, const double q[3], double& best, int hint)
{
    const int n = (int)K.idx.size();
    best = DBL_MAX; int bi = -1; bool tie = false;
    if (n == 0 || K.nd.empty()) return -1;
    if (hint >= 0 && hint < n) { best = d2pt(q, &K.pts[(size_t)hint * 3]); bi = hint; }
    struct It { int node; double b2; };
    It st[256]; int top = 0;
    st[top++] = {0, box2v(q, K.nd[0].mn, K.nd[0].mx)};
    while (top > 0) {
        const It it = st[--top];
        if (it.b2 > best) continue;
        const VisBvh::Nd& d = K.nd[(size_t)it.node];
        if (d.l < 0) {
            for (int k = d.lo; k < d.hi; ++k) {
                const double d2 = d2pt(q, &K.pts[(size_t)k * 3]);
                if (d2 < best) { best = d2; bi = k; tie = false; } else if (d2 == best && k != bi) tie = true;
            }
            continue;
        }
        const VisBvh::Nd& L = K.nd[(size_t)d.l]; const VisBvh::Nd& R = K.nd[(size_t)d.r];
        const double bl = box2v(q, L.mn, L.mx), br = box2v(q, R.mn, R.mx);
        if (top + 2 > 256) return -1;
        if (bl <= br) { if (br <= best) st[top++] = {d.r, br}; if (bl <= best) st[top++] = {d.l, bl}; }
        else          { if (bl <= best) st[top++] = {d.l, bl}; if (br <= best) st[top++] = {d.r, br}; }
    }
    return tie ? -1 : bi;
}
}

Line3dVisTerm::Line3dVisTerm(std::shared_ptr<const Line3dTerm> base, const std::vector<double>& V, const std::vector<uint32_t>& F, const VisCam& cam)
    : base_(std::move(base)), cam_(cam)
{
    if (!base_ || !base_->ok()) { err_ = "no 3D line term"; return; }
    if (V.empty() || F.empty()) { err_ = "no mesh"; return; }
    if (cam.W <= 0 || cam.H <= 0 || !(cam.fx > 0) || !(cam.fy > 0)) { err_ = "no K / image size"; return; }

    Vd_ = V; F_ = F;
    Vf_.resize(V.size()); for (size_t i = 0; i < V.size(); ++i) Vf_[i] = (float)V[i];
    bvh_.build(Vf_, F);
    {
        glm::vec3 mn(FLT_MAX), mx(-FLT_MAX);
        for (size_t i = 0; i + 2 < Vf_.size(); i += 3) { const glm::vec3 p(Vf_[i], Vf_[i + 1], Vf_[i + 2]); mn = glm::min(mn, p); mx = glm::max(mx, p); }
        diag_ = glm::length(mx - mn);
    }
    for (int l = 0; l < kLayers; ++l) buildLayer(l);
    ok_ = true;
}

void Line3dVisTerm::buildLayer(int l, bool force)
{
    Layer& Ly = L_[(size_t)l];
    Ly = Layer();
    if (!force && !base_->layerPresent(l)) return;
    const std::vector<Curve>& curves = base_->curves(l);
    std::vector<int> pv, nx;
    for (const Curve& c : curves) {
        const int b = (int)(Ly.P.size() / 3);
        Ly.curveStart.push_back(b);
        for (size_t k = 0; k < c.size(); ++k) {
            Ly.P.insert(Ly.P.end(), {c[k][0], c[k][1], c[k][2]});
            pv.push_back(k > 0 ? b + (int)k - 1 : -1);
            nx.push_back(k + 1 < c.size() ? b + (int)k + 1 : -1);
            if (k > 0) Ly.len += std::sqrt(d2pt(c[k - 1].data(), c[k].data()));
        }
    }
    const std::vector<double>& P = Ly.P;
    const int n = (int)(P.size() / 3);
    std::vector<int> idx((size_t)n); std::iota(idx.begin(), idx.end(), 0);
    Ly.axis.assign((size_t)n, 0);
    struct Rng { int lo, hi; };
    std::vector<Rng> stack; if (n > 0) stack.push_back({0, n});
    while (!stack.empty()) {
        const Rng r = stack.back(); stack.pop_back();
        if (r.hi - r.lo <= 0) continue;
        double mn[3] = {DBL_MAX, DBL_MAX, DBL_MAX}, mx[3] = {-DBL_MAX, -DBL_MAX, -DBL_MAX};
        for (int i = r.lo; i < r.hi; ++i) for (int a = 0; a < 3; ++a) { const double v = P[(size_t)idx[(size_t)i] * 3 + a]; mn[a] = std::min(mn[a], v); mx[a] = std::max(mx[a], v); }
        int ax = 0; for (int a = 1; a < 3; ++a) if (mx[a] - mn[a] > mx[ax] - mn[ax]) ax = a;
        const int mid = (r.lo + r.hi) / 2;
        std::nth_element(idx.begin() + r.lo, idx.begin() + mid, idx.begin() + r.hi, [&](int u, int v) { return P[(size_t)u * 3 + ax] < P[(size_t)v * 3 + ax]; });
        Ly.axis[(size_t)mid] = (uint8_t)ax;
        stack.push_back({r.lo, mid}); stack.push_back({mid + 1, r.hi});
    }
    std::vector<int> pos((size_t)n);
    for (int i = 0; i < n; ++i) pos[(size_t)idx[(size_t)i]] = i;
    Ly.pts.resize((size_t)n * 3); Ly.prev.resize((size_t)n); Ly.next.resize((size_t)n); Ly.orig.resize((size_t)n);
    for (int i = 0; i < n; ++i) {
        const int o = idx[(size_t)i];
        for (int a = 0; a < 3; ++a) Ly.pts[(size_t)i * 3 + a] = P[(size_t)o * 3 + a];
        Ly.prev[(size_t)i] = pv[(size_t)o] >= 0 ? pos[(size_t)pv[(size_t)o]] : -1;
        Ly.next[(size_t)i] = nx[(size_t)o] >= 0 ? pos[(size_t)nx[(size_t)o]] : -1;
        Ly.orig[(size_t)i] = o;
    }
}

double Line3dVisTerm::nearestVisible(const Layer& L, const uint8_t* vis, const double q[3], int* bestOut) const
{
    const int n = (int)L.prev.size();
    if (n == 0) return -1.0;
    double best = DBL_MAX; int bi = -1;
    struct Item { int lo, hi; double bound; };
    Item st[128]; int top = 0;
    st[top++] = {0, n, 0.0};
    while (top > 0) {
        const Item it = st[--top];
        if (it.bound >= best || it.hi <= it.lo) continue;
        const int mid = (it.lo + it.hi) / 2;
        const double* p = &L.pts[(size_t)mid * 3];
        if (vis[mid]) { const double d2 = d2pt(q, p); if (d2 < best) { best = d2; bi = mid; } }
        const int ax = L.axis[(size_t)mid];
        const double diff = q[ax] - p[ax], b2 = diff * diff;
        if (diff < 0) { st[top++] = {mid + 1, it.hi, b2}; st[top++] = {it.lo, mid, 0.0}; }
        else          { st[top++] = {it.lo, mid, b2};     st[top++] = {mid + 1, it.hi, 0.0}; }
    }
    if (bi < 0) return -1.0;
    const double* v = &L.pts[(size_t)bi * 3];
    const int pr = L.prev[(size_t)bi], nx = L.next[(size_t)bi];
    if (pr >= 0 && vis[pr]) best = std::min(best, d2seg(q, v, &L.pts[(size_t)pr * 3]));
    if (nx >= 0 && vis[nx]) best = std::min(best, d2seg(q, v, &L.pts[(size_t)nx * 3]));
    if (bestOut) *bestOut = bi;
    return std::sqrt(best);
}

double Line3dVisTerm::eval(const mm::Mat4f& M, int  ) const
{
    const auto t0 = std::chrono::steady_clock::now();
    Line3dVisDetail d;
    const double v = evalDetail(M, d);
    evals_.fetch_add(1, std::memory_order_relaxed);
    for (int l = 0; l < kLayers; ++l) if (d.skipped[(size_t)l]) skips_[(size_t)l].fetch_add(1, std::memory_order_relaxed);
    if (d.allSkipped) allSkips_.fetch_add(1, std::memory_order_relaxed);
    if (cross_ && d.crossKAll) crossHits_.fetch_add(d.crossKAll, std::memory_order_relaxed);
    evalNs_.fetch_add((long long)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count(), std::memory_order_relaxed);
    return v;
}

double Line3dVisTerm::evalDetail(const mm::Mat4f& M, Line3dVisDetail& out, std::vector<double>* perPoint,
                                 std::array<std::vector<uint8_t>, kLayers>* visOut, std::array<std::vector<double>, kLayers>* nearOut, bool forceAll) const
{
    return evalImpl(M, out, perPoint, visOut, nearOut, forceAll, nullptr, nullptr, nullptr, nullptr);
}

double Line3dVisTerm::evalDetailImageOnly(const mm::Mat4f& M, Line3dVisDetail& out) const
{
    return evalImpl(M, out, nullptr, nullptr, nullptr, false, nullptr, nullptr, nullptr, nullptr, true);
}

double Line3dVisTerm::evalImpl(const mm::Mat4f& M, Line3dVisDetail& out, std::vector<double>* perPoint,
                               std::array<std::vector<uint8_t>, kLayers>* visOut, std::array<std::vector<double>, kLayers>* nearOut, bool forceAll,
                               const ZProv* zp, long* zMiss, long* zChk, long* zChkBad, bool imageOnly) const
{
    out = Line3dVisDetail();
    if (perPoint) perPoint->clear();
    if (visOut) for (auto& v : *visOut) v.clear();
    if (nearOut) for (auto& v : *nearOut) v.clear();

    double A[3][3], t[3];
    for (int r = 0; r < 3; ++r) { for (int c = 0; c < 3; ++c) A[r][c] = M.at(r, c); t[r] = M.at(r, 3); }
    const double det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
    if (!(std::fabs(det) > 1e-300)) { out.degenerate = true; return 0.0; }
    double Ai[3][3];
    Ai[0][0] = (A[1][1] * A[2][2] - A[1][2] * A[2][1]) / det; Ai[0][1] = (A[0][2] * A[2][1] - A[0][1] * A[2][2]) / det; Ai[0][2] = (A[0][1] * A[1][2] - A[0][2] * A[1][1]) / det;
    Ai[1][0] = (A[1][2] * A[2][0] - A[1][0] * A[2][2]) / det; Ai[1][1] = (A[0][0] * A[2][2] - A[0][2] * A[2][0]) / det; Ai[1][2] = (A[0][2] * A[1][0] - A[0][0] * A[1][2]) / det;
    Ai[2][0] = (A[1][0] * A[2][1] - A[1][1] * A[2][0]) / det; Ai[2][1] = (A[0][1] * A[2][0] - A[0][0] * A[2][1]) / det; Ai[2][2] = (A[0][0] * A[1][1] - A[0][1] * A[1][0]) / det;
    const double s = std::cbrt(std::fabs(det));
    double c[3]; for (int r = 0; r < 3; ++r) c[r] = -(Ai[r][0] * t[0] + Ai[r][1] * t[1] + Ai[r][2] * t[2]);
    const glm::vec3 camPos((float)c[0], (float)c[1], (float)c[2]);
    std::vector<int> bvhStack; bvhStack.reserve(64);
    const bool gCam = zp && zp->camG && std::memcmp(&camPos[0], zp->camG, 4) == 0 && std::memcmp(&camPos[1], zp->camG + 1, 4) == 0 && std::memcmp(&camPos[2], zp->camG + 2, 4) == 0;

    const auto ph0 = std::chrono::steady_clock::now();
    ZbScratch& ZS = zbScratch();
    const double zbTol = s * 1e-3 * (double)diag_;
    if (!forceAll) {
        int x0b = cam_.W, y0b = cam_.H, x1b = -1, y1b = -1;
        for (int l = 0; l < kLayers; ++l) {
            ZS.pix[l].clear(); ZS.Zs[l].clear();
            if (!layerActive(l)) continue;
            const Layer& Ly = L_[(size_t)l];
            const int n = (int)(Ly.P.size() / 3);
            ZS.pix[l].assign((size_t)n, -1); ZS.Zs[l].assign((size_t)n, 0.0); ZS.inView[l].assign((size_t)n, 1);
            for (int i = 0; i < n; ++i) {
                const double* X = &Ly.P[(size_t)i * 3];
                int ix, iy; double Zs;
                if (!projSample(A, t, cam_, X, ix, iy, Zs)) continue;
                ZS.pix[l][(size_t)i] = iy * cam_.W + ix; ZS.Zs[l][(size_t)i] = Zs;
                if (!viewMask_.empty()) ZS.inView[l][(size_t)i] = viewMask_[(size_t)iy * cam_.W + ix];
                x0b = std::min(x0b, ix); x1b = std::max(x1b, ix); y0b = std::min(y0b, iy); y1b = std::max(y1b, iy);
            }
        }
        if (x0b <= x1b) {
            const int BW = x1b - x0b + 1;
            ZS.up.clear();
            for (int l = 0; l < kLayers; ++l) for (int& pk : ZS.pix[l]) if (pk >= 0) { pk = (pk / cam_.W - y0b) * BW + (pk % cam_.W - x0b); ZS.up.push_back(pk); }
            std::sort(ZS.up.begin(), ZS.up.end()); ZS.up.erase(std::unique(ZS.up.begin(), ZS.up.end()), ZS.up.end());
            for (int l = 0; l < kLayers; ++l) for (int& pk : ZS.pix[l]) if (pk >= 0) pk = (int)(std::lower_bound(ZS.up.begin(), ZS.up.end(), pk) - ZS.up.begin());
            bool fromGpu = false;
            if (zp) {
                ZS.zinv.assign(ZS.up.size(), 0.0);
                fromGpu = true;
                for (size_t j = 0; j < ZS.up.size() && fromGpu; ++j) {
                    const int k = ZS.up[j], key = (k / BW + y0b) * cam_.W + (k % BW + x0b);
                    const auto it = std::lower_bound(zp->pix->begin(), zp->pix->end(), key);
                    if (it == zp->pix->end() || *it != key) { fromGpu = false; break; }
                    ZS.zinv[j] = (*zp->z)[(size_t)(it - zp->pix->begin())];
                }
                if (fromGpu && zChk) {
                    thread_local std::vector<double> zg; zg = ZS.zinv;
                    zbufferBox(Vd_, F_, A, t, cam_, x0b, y0b, x1b, y1b, ZS);
                    *zChk += (long)zg.size();
                    for (size_t j = 0; j < zg.size(); ++j) if (std::memcmp(&zg[j], &ZS.zinv[j], sizeof(double)) != 0) ++*zChkBad;
                    ZS.zinv = zg;
                }
                if (!fromGpu && zMiss) ++*zMiss;
            }
            if (!fromGpu) zbufferBox(Vd_, F_, A, t, cam_, x0b, y0b, x1b, y1b, ZS);
        }
    }
    const auto ph1 = std::chrono::steady_clock::now(); long long nnNs = 0;
    double sumAll = 0; long nAll = 0; int nPresent = 0, nUsed = 0;
    for (int l = 0; l < kLayers; ++l) {
        const bool present = base_->layerPresent(l);
        if (!layerActive(l)) continue;
        if (present) ++nPresent;
        const Layer& Ly = L_[(size_t)l];
        const int n = (int)(Ly.P.size() / 3);

        std::vector<uint8_t> vis((size_t)n, 0);
        const bool needImg = cross_ && !crossVis_ && !forceAll;
        std::vector<uint8_t> visImg; if (needImg) visImg.assign((size_t)n, 0);
        for (int i = 0; i < n; ++i) {
            if (forceAll) { vis[(size_t)i] = 1; continue; }
            const int pk = ZS.pix[l][(size_t)i];
            if (pk < 0) { ++out.outside[(size_t)l]; continue; }
            if (needImg) visImg[(size_t)i] = 1;
            if (imageOnly) { vis[(size_t)i] = 1; continue; }
            const double* X = &Ly.P[(size_t)i * 3];
            bool rayVis;
            const glm::vec3 pX((float)X[0], (float)X[1], (float)X[2]);
            const uint8_t g = (zp && zp->rv && gCam) ? zp->rv[(size_t)sOff_[(size_t)l] + (size_t)i] : (uint8_t)2;
            if (g <= 1u) {
                rayVis = g == 1u; ++*zp->rayGpu;
                if (zp->rayChk) { ++*zp->rayChk; if (aaa::raycastPointVisible(bvh_, camPos, pX, diag_, bvhStack) != rayVis) ++*zp->rayBad; }
            } else rayVis = aaa::raycastPointVisible(bvh_, camPos, pX, diag_, bvhStack);
            const double zi = ZS.zinv[(size_t)pk];
            const bool zbVis = !(zi > 0) || ZS.Zs[l][(size_t)i] <= 1.0 / zi + zbTol;
            if (rayVis && !zbVis) ++out.zbOnly[(size_t)l];
            if (!rayVis && zbVis) ++out.rayOnly[(size_t)l];
            if (!ZS.inView[l][(size_t)i]) { ++out.outView[(size_t)l]; if (rayVis && zbVis) ++out.outViewPrevVis[(size_t)l]; if (rayVis) ++out.outViewRayVis[(size_t)l]; continue; }
            if (!rayVis) { ++out.occluded[(size_t)l]; continue; }
            vis[(size_t)i] = 1;
        }
        long nv = 0; for (uint8_t b : vis) nv += b;
        double vlen = 0;
        for (size_t ci = 0; ci < Ly.curveStart.size(); ++ci) {
            const int b0 = Ly.curveStart[ci], b1 = ci + 1 < Ly.curveStart.size() ? Ly.curveStart[ci + 1] : n;
            for (int i = b0 + 1; i < b1; ++i) if (vis[(size_t)i - 1] && vis[(size_t)i]) vlen += std::sqrt(d2pt(&Ly.P[(size_t)(i - 1) * 3], &Ly.P[(size_t)i * 3]));
        }
        out.samples[(size_t)l] = n; out.visSamples[(size_t)l] = nv; out.lenMm[(size_t)l] = Ly.len; out.visLenMm[(size_t)l] = vlen;
        if (visOut) (*visOut)[(size_t)l] = vis;
        if (cross_ && !forceAll) crossLayer(l, A, t, crossVis_ ? vis : visImg, out);
        if (!present) continue;
        if (order_) {
            const long nh = nHand_[(size_t)l];
            double mean = 0, mx = 0, cost;
            if (nv == 0) { out.skipped[(size_t)l] = true; cost = (double)nh * tauPl_ * tauPl_; mean = mx = tauPl_; if (perPoint) perPoint->insert(perPoint->end(), (size_t)nh, tauPl_); }
            else { ++nUsed; cost = orderLayer(l, A, t, vis, perPoint, nullptr, mean, mx); }
            out.d.nLayer[(size_t)l] = nh;
            out.d.rmseLayer[(size_t)l] = nh ? std::sqrt(cost / (double)nh) : 0.0; out.d.meanLayer[(size_t)l] = mean; out.d.maxLayer[(size_t)l] = mx;
            sumAll += cost; nAll += nh;
            continue;
        }
        if (nv == 0 && !sentinelOn_) { out.skipped[(size_t)l] = true; continue; }
        if (nv == 0) {
            out.skipped[(size_t)l] = true;
            const size_t nt0 = base_->targets(l).size() / 3;
            const double S = sentinelMm_;
            if (perPoint) perPoint->insert(perPoint->end(), nt0, S);
            double sum0 = 0; for (size_t i = 0; i < nt0; ++i) sum0 += S * S;
            out.d.nLayer[(size_t)l] = (long)nt0;
            out.d.rmseLayer[(size_t)l] = nt0 ? S : 0.0; out.d.meanLayer[(size_t)l] = nt0 ? S : 0.0; out.d.maxLayer[(size_t)l] = nt0 ? S : 0.0;
            sumAll += sum0; nAll += (long)nt0;
            continue;
        }
        ++nUsed;
        std::vector<uint8_t> visT((size_t)n);
        for (int i = 0; i < n; ++i) visT[(size_t)i] = vis[(size_t)Ly.orig[(size_t)i]];

        const std::vector<float>& T = base_->targets(l);
        const size_t nt = T.size() / 3;
        double sum = 0, sumD = 0, mx = 0;
        const auto pn0 = std::chrono::steady_clock::now();
        const bool fastNN = zp != nullptr && zp->nnFast != nullptr;
        VisBvh& VK = visBvh();
        if (fastNN) buildVisBvh(Ly.pts, Ly.orig, vis, VK);
        int hintK = -1;
        if (nearOut) (*nearOut)[(size_t)l].reserve(nt * 3);
        for (size_t i = 0; i < nt; ++i) {
            const double q[3] = {T[i * 3] - t[0], T[i * 3 + 1] - t[1], T[i * 3 + 2] - t[2]};
            const double p[3] = {Ai[0][0] * q[0] + Ai[0][1] * q[1] + Ai[0][2] * q[2], Ai[1][0] * q[0] + Ai[1][1] * q[1] + Ai[1][2] * q[2], Ai[2][0] * q[0] + Ai[2][1] * q[1] + Ai[2][2] * q[2]};
            int bi = -1;
            double dn;
            int kf = -1; double b2 = 0;
            if (fastNN && (kf = nearestUniqueKd(VK, p, b2, hintK)) >= 0) {
                hintK = kf;
                bi = VK.idx[(size_t)kf];
                double best = b2;
                const double* v = &Ly.pts[(size_t)bi * 3];
                const int pr = Ly.prev[(size_t)bi], nx = Ly.next[(size_t)bi];
                if (pr >= 0 && visT[(size_t)pr]) best = std::min(best, d2seg(p, v, &Ly.pts[(size_t)pr * 3]));
                if (nx >= 0 && visT[(size_t)nx]) best = std::min(best, d2seg(p, v, &Ly.pts[(size_t)nx * 3]));
                dn = std::sqrt(best);
                ++*zp->nnFast;
                if (zp->nnChk) { ++*zp->nnChk; int b0 = -1; const double ref = nearestVisible(Ly, visT.data(), p, &b0); if (std::memcmp(&ref, &dn, sizeof dn) != 0) ++*zp->nnBad; }
            } else {
                dn = nearestVisible(Ly, visT.data(), p, &bi);
                if (fastNN) ++*zp->nnTie;
            }
            const double d = s * dn;
            if (perPoint) perPoint->push_back(d);
            sum += d * d; sumD += d; mx = std::max(mx, d);
            if (nearOut) {
                const double* v = &Ly.pts[(size_t)bi * 3];
                double bp[3] = {v[0], v[1], v[2]}, best = d2pt(p, v), o[3];
                for (int nb : {Ly.prev[(size_t)bi], Ly.next[(size_t)bi]}) if (nb >= 0 && visT[(size_t)nb]) { const double d2 = d2seg(p, v, &Ly.pts[(size_t)nb * 3], o); if (d2 < best) { best = d2; bp[0] = o[0]; bp[1] = o[1]; bp[2] = o[2]; } }
                (*nearOut)[(size_t)l].insert((*nearOut)[(size_t)l].end(), {bp[0], bp[1], bp[2]});
            }
        }
        nnNs += (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - pn0).count();
        out.d.nLayer[(size_t)l] = (long)nt;
        out.d.rmseLayer[(size_t)l] = nt ? std::sqrt(sum / (double)nt) : 0.0;
        out.d.meanLayer[(size_t)l] = nt ? sumD / (double)nt : 0.0;
        out.d.maxLayer[(size_t)l] = mx;
        sumAll += sum; nAll += (long)nt;
    }
    if (zp) {
        const auto ph2 = std::chrono::steady_clock::now();
        phNs_[0].fetch_add((long long)std::chrono::duration_cast<std::chrono::nanoseconds>(ph1 - ph0).count(), std::memory_order_relaxed);
        phNs_[1].fetch_add((long long)std::chrono::duration_cast<std::chrono::nanoseconds>(ph2 - ph1).count() - nnNs, std::memory_order_relaxed);
        phNs_[2].fetch_add(nnNs, std::memory_order_relaxed);
    }
    if (cross_) {
        long k = 0, n = 0; for (int l = 0; l < kLayers; ++l) { k += out.crossK[(size_t)l]; n += out.crossN[(size_t)l]; }
        out.crossKAll = k; out.crossNAll = n;
    }
    if (gb_) {
        const double sg = gbLayer(A, t, out, perPoint);
        sumAll += sg; nAll += out.gbN;
    }
    out.allSkipped = nPresent > 0 && nUsed == 0;
    out.d.n = nAll;
    out.d.rmse = nAll ? std::sqrt(sumAll / (double)nAll) : 0.0;
    if (cross_ && out.crossNAll > 0) {
        out.crossPenaltyMm = crossWMm_ * (double)out.crossKAll / (double)out.crossNAll;
        out.d.rmse += out.crossPenaltyMm;
    }
    return out.d.rmse;
}

bool Line3dVisTerm::setGb(const std::vector<double>& handPx, const std::vector<double>& segCt, double zRef, std::string* err)
{
    auto fail = [&](const char* e) { if (err) *err = e; return false; };
    if (!(zRef > 0)) return fail("zRef must be positive");
    if (handPx.size() < 2 || handPx.size() % 2) return fail("no hand-drawn samples");
    if (segCt.size() < 6 || segCt.size() % 6) return fail("no gallbladder-bed segments");
    gbZRef_ = zRef;
    gbHand_.assign(handPx.size(), 0.0);
    for (size_t k = 0; k < handPx.size() / 2; ++k) { gbHand_[k * 2] = (handPx[k * 2] - cam_.cx) / cam_.fx * zRef; gbHand_[k * 2 + 1] = (handPx[k * 2 + 1] - cam_.cy) / cam_.fy * zRef; }
    gbSeg_ = segCt;
    gb_ = true;
    return true;
}

double Line3dVisTerm::gbLayer(const double A[3][3], const double t[3], Line3dVisDetail& out, std::vector<double>* perPoint) const
{

    thread_local std::vector<double> Q;
    Q.clear();
    const size_t ns = gbSeg_.size() / 6;
    for (size_t k = 0; k < ns; ++k) {
        double e[2][2]; bool ok = true;
        for (int j = 0; j < 2 && ok; ++j) {
            const double* P = &gbSeg_[k * 6 + (size_t)j * 3];
            double X[3]; for (int r = 0; r < 3; ++r) X[r] = A[r][0] * P[0] + A[r][1] * P[1] + A[r][2] * P[2] + t[r];
            if (!(X[2] >= kVisNearMm)) { ok = false; break; }
            e[j][0] = X[0] / X[2] * gbZRef_; e[j][1] = X[1] / X[2] * gbZRef_;
        }
        if (ok) Q.insert(Q.end(), {e[0][0], e[0][1], e[1][0], e[1][1]});
    }
    const size_t nq = Q.size() / 4, nh = gbHand_.size() / 2;
    out.gbN = (long)nh; out.gbSegsUsed = (long)nq;
    double sum = 0, sumD = 0, mx = 0;
    for (size_t i = 0; i < nh; ++i) {
        double d;
        if (nq == 0) d = sentinelMm_;
        else {
            const double hx = gbHand_[i * 2], hy = gbHand_[i * 2 + 1];
            double best = 1e300;
            for (size_t k = 0; k < nq; ++k) {
                const double ax = Q[k * 4], ay = Q[k * 4 + 1], bx = Q[k * 4 + 2], by = Q[k * 4 + 3];
                const double ux = bx - ax, uy = by - ay, L2 = ux * ux + uy * uy;
                double u = L2 > 0 ? ((hx - ax) * ux + (hy - ay) * uy) / L2 : 0.0;
                u = u < 0 ? 0.0 : (u > 1 ? 1.0 : u);
                const double dx = hx - (ax + u * ux), dy = hy - (ay + u * uy), d2 = dx * dx + dy * dy;
                if (d2 < best) best = d2;
            }
            d = std::sqrt(best);
        }
        if (perPoint) perPoint->push_back(d);
        sum += d * d; sumD += d; mx = std::max(mx, d);
    }
    out.gbNone = nq == 0;
    out.gbRmse = nh ? std::sqrt(sum / (double)nh) : 0.0; out.gbMean = nh ? sumD / (double)nh : 0.0; out.gbMax = mx;
    return sum;
}

using ordalign::resample2; using ordalign::alignCost;

bool Line3dVisTerm::setOrder(const std::array<std::vector<OrderStroke>, kLayers>& strokes, double stepPx, double tauPx, double zRef, std::string* err)
{
    auto fail = [&](const char* e) { if (err) *err = e; return false; };
    if (!(stepPx > 0) || !(tauPx > 0) || !(zRef > 0)) return fail("step / tau / zRef must be positive");
    stepPx_ = stepPx; tauPx_ = tauPx; zRef_ = zRef;
    stepPl_ = stepPx * zRef / cam_.fx; tauPl_ = tauPx * zRef / cam_.fx;
    for (int l = 0; l < kLayers; ++l) {
        hand_[(size_t)l].clear(); nHand_[(size_t)l] = 0;
        if (!base_->layerPresent(l)) continue;
        for (const auto& st : strokes[(size_t)l]) {
            if (st.uv.size() < 2) continue;
            std::vector<double> px; resample2(st.uv.data(), st.uv.size() / 2, stepPx, px);
            std::vector<double> pl(px.size());
            for (size_t k = 0; k < px.size() / 2; ++k) { pl[k * 2] = (px[k * 2] - cam_.cx) / cam_.fx * zRef; pl[k * 2 + 1] = (px[k * 2 + 1] - cam_.cy) / cam_.fy * zRef; }
            nHand_[(size_t)l] += (long)(pl.size() / 2);
            hand_[(size_t)l].push_back(std::move(pl));
        }
        if (nHand_[(size_t)l] == 0) return fail("the layer has target points but no hand-drawn strokes");
    }
    order_ = true;
    return true;
}

double Line3dVisTerm::orderLayer(int l, const double A[3][3], const double t[3], const std::vector<uint8_t>& vis, std::vector<double>* perPoint,
                                 std::vector<double>* matchPl, double& mean, double& mx) const
{

    const Layer& Ly = L_[(size_t)l];
    const int n = (int)(Ly.P.size() / 3);
    thread_local std::vector<double> M, run;
    M.clear();
    for (size_t ci = 0; ci < Ly.curveStart.size(); ++ci) {
        const int b0 = Ly.curveStart[ci], b1 = ci + 1 < Ly.curveStart.size() ? Ly.curveStart[ci + 1] : n;
        for (int i = b0; i < b1;) {
            if (!vis[(size_t)i]) { ++i; continue; }
            run.clear();
            for (; i < b1 && vis[(size_t)i]; ++i) {
                const double* P = &Ly.P[(size_t)i * 3];
                double X[3]; for (int r = 0; r < 3; ++r) X[r] = A[r][0] * P[0] + A[r][1] * P[1] + A[r][2] * P[2] + t[r];
                if (!(X[2] > 0)) continue;
                run.push_back(X[0] / X[2] * zRef_); run.push_back(X[1] / X[2] * zRef_);
            }
            resample2(run.data(), run.size() / 2, stepPl_, M);
        }
    }
    const int m = (int)(M.size() / 2);
    const double tau2 = tauPl_ * tauPl_;
    double cost = 0, sumD = 0; mx = 0;
    const bool detail = perPoint || matchPl;
    std::vector<int> bf, bb;
    for (const auto& H : hand_[(size_t)l]) {
        const int nh = (int)(H.size() / 2);
        if (m == 0) {
            cost += nh * tau2; sumD += nh * tauPl_; mx = std::max(mx, tauPl_);
            if (perPoint) perPoint->insert(perPoint->end(), (size_t)nh, tauPl_);
            if (matchPl) matchPl->insert(matchPl->end(), (size_t)nh * 2, NAN);
            continue;
        }
        const double cf = alignCost(H.data(), nh, M.data(), m, false, tau2, detail ? &bf : nullptr);
        const double cb = alignCost(H.data(), nh, M.data(), m, true, tau2, detail ? &bb : nullptr);
        const bool rev = cb < cf;
        cost += rev ? cb : cf;
        if (detail) {
            const std::vector<int>& bk = rev ? bb : bf;
            for (int i = 0; i < nh; ++i) {
                const int j = bk[(size_t)i];
                double d = tauPl_;
                if (j >= 0) { const double dx = H[(size_t)i * 2] - M[(size_t)j * 2], dy = H[(size_t)i * 2 + 1] - M[(size_t)j * 2 + 1]; d = std::sqrt(dx * dx + dy * dy); }
                if (perPoint) perPoint->push_back(d);
                if (matchPl) { matchPl->push_back(j >= 0 ? M[(size_t)j * 2] : NAN); matchPl->push_back(j >= 0 ? M[(size_t)j * 2 + 1] : NAN); }
                sumD += d; mx = std::max(mx, d);
            }
        }
    }
    const long nh = nHand_[(size_t)l];
    mean = detail && nh ? sumD / (double)nh : 0.0;
    if (!detail) mx = 0;
    return cost;
}

bool Line3dVisTerm::orderPairs(const mm::Mat4f& M, std::array<std::vector<double>, kLayers>& handUv, std::array<std::vector<double>, kLayers>& matchUv) const
{
    for (auto& v : handUv) v.clear();
    for (auto& v : matchUv) v.clear();
    if (!order_) return false;
    Line3dVisDetail d; std::array<std::vector<uint8_t>, kLayers> vis;
    evalDetail(M, d, nullptr, &vis);
    if (d.degenerate) return false;
    double A[3][3], t[3];
    for (int r = 0; r < 3; ++r) { for (int c = 0; c < 3; ++c) A[r][c] = M.at(r, c); t[r] = M.at(r, 3); }
    for (int l = 0; l < kLayers; ++l) {
        if (!base_->layerPresent(l)) continue;
        for (const auto& H : hand_[(size_t)l]) for (size_t k = 0; k < H.size() / 2; ++k) { handUv[(size_t)l].push_back(H[k * 2] / zRef_ * cam_.fx + cam_.cx); handUv[(size_t)l].push_back(H[k * 2 + 1] / zRef_ * cam_.fy + cam_.cy); }
        std::vector<double> mp; double mean, mx;
        if (d.visSamples[(size_t)l] > 0) orderLayer(l, A, t, vis[(size_t)l], nullptr, &mp, mean, mx);
        else mp.assign(handUv[(size_t)l].size(), NAN);
        for (size_t k = 0; k < mp.size() / 2; ++k) { matchUv[(size_t)l].push_back(mp[k * 2] / zRef_ * cam_.fx + cam_.cx); matchUv[(size_t)l].push_back(mp[k * 2 + 1] / zRef_ * cam_.fy + cam_.cy); }
    }
    return true;
}

void Line3dVisTerm::guardBegin(const mm::Mat4f& M) const
{
    Line3dVisDetail d; evalDetail(M, d);
    for (int l = 0; l < kLayers; ++l) gN0_[(size_t)l].store(base_->layerPresent(l) ? d.visSamples[(size_t)l] : 0);
}
bool Line3dVisTerm::guardOk(const mm::Mat4f& M, std::string* why) const
{
    Line3dVisDetail d; evalDetail(M, d);
    gChecks_.fetch_add(1);
    bool ok = true;
    const char* nm[3] = {"R", "L", "F"};
    for (int l = 0; l < kLayers; ++l) {
        if (!base_->layerPresent(l)) continue;
        const long n0 = gN0_[(size_t)l].load(), mn = guardMin(n0);
        if (n0 <= 0 || d.visSamples[(size_t)l] >= mn) continue;
        ok = false; gRejL_[(size_t)l].fetch_add(1);
        if (why) *why += fmtS(" %s vis %ld < min %ld (n0 %ld)", nm[l], d.visSamples[(size_t)l], mn, n0);
    }
    if (!ok) gRejects_.fetch_add(1);
    return ok;
}

bool Line3dVisTerm::samplePixels(const mm::Mat4f& M, std::vector<int>& pix) const
{
    pix.clear();
    double A[3][3], t[3];
    for (int r = 0; r < 3; ++r) { for (int c = 0; c < 3; ++c) A[r][c] = M.at(r, c); t[r] = M.at(r, 3); }
    const double det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
    if (!(std::fabs(det) > 1e-300)) return false;
    for (int l = 0; l < kLayers; ++l) {
        if (!layerActive(l)) continue;
        const Layer& Ly = L_[(size_t)l];
        const int n = (int)(Ly.P.size() / 3);
        for (int i = 0; i < n; ++i) {
            int ix, iy; double Zs;
            if (projSample(A, t, cam_, &Ly.P[(size_t)i * 3], ix, iy, Zs)) pix.push_back(iy * cam_.W + ix);
        }
    }
    std::sort(pix.begin(), pix.end()); pix.erase(std::unique(pix.begin(), pix.end()), pix.end());
    return true;
}

bool Line3dVisTerm::setGpu(std::shared_ptr<gpuv3::Shared> g, std::string* err)
{
    gpu_.reset(); gbroken_.store(false);
    if (!g) return true;
    if (!ok_) { if (err) *err = "Line3dVisTerm is not complete"; return false; }
    if (!g->gpu) { if (err) *err = "no GPU"; return false; }
    const gpuv3::ZCam& z = g->gpu->cam();
    if (z.fx != cam_.fx || z.fy != cam_.fy || z.cx != cam_.cx || z.cy != cam_.cy || z.W != cam_.W || z.H != cam_.H || z.off != cam_.off) { if (err) *err = "K / image size / pixel convention differ from the GPU settings"; return false; }

    static_assert(kVisNearMm == sil3d::kOutlineNearMm, "the line3d-vis near plane must equal the GPU value (kOutlineNearMm)");
    if (!g->gpu->sameMesh(Vd_, F_)) { if (err) *err = "the GPU mesh (setMesh) differs from the z-buffer mesh of this term"; return false; }
    lrays_ = false;
    if (g->rays && g->shareBvh(bvh_, diag_)) {
        std::vector<float> xyz; int o = 0;
        for (int l = 0; l < kLayers; ++l) {
            sOff_[(size_t)l] = o;
            if (!layerActive(l)) continue;
            const Layer& Ly = L_[(size_t)l];
            for (size_t k = 0; k < Ly.P.size(); ++k) xyz.push_back((float)Ly.P[k]);
            o += (int)(Ly.P.size() / 3);
        }
        lrays_ = g->gpu->setSamples(xyz);
    }
    const Line3dVisTerm* self = this;
    g->linePix = [self](const mm::Mat4f& M, std::vector<int>& pix) { return self->samplePixels(M, pix); };
    gpu_ = std::move(g);
    return true;
}

bool Line3dVisTerm::evalBatch(const std::vector<mm::Mat4f>& M, std::vector<double>& out) const
{
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    if (!hasGpu()) return false;
    if (!gpu_->ensure(M)) {
        gbroken_.store(true); gst_.failures++;
        std::printf("[GPU] line3d-vis: batched GPU evaluation failed -> CPU from now on (same values)  %s\n", gpu_->gpu ? gpu_->gpu->info().c_str() : "");
        return false;
    }
    const auto t1 = clk::now();
    static const bool check = std::getenv("CMDR_GPU_CHECK") != nullptr;
    const long nP = (long)M.size();
    out.assign((size_t)nP, 0.0);
    std::vector<Line3dVisDetail> det((size_t)nP);
    long nCpu = 0, zMiss = 0, cPoses = 0, cZ = 0, cZBad = 0, cVisBad = 0, cValBad = 0, nRg = 0, cRay = 0, cRayBad = 0; long long tPoseNs = 0; long nnF = 0, nnT = 0, cNn = 0, cNnBad = 0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(+:nCpu, zMiss, cPoses, cZ, cZBad, cVisBad, cValBad, nRg, cRay, cRayBad, tPoseNs, nnF, nnT, cNn, cNnBad)
    for (long p = 0; p < nP; ++p) {
        const auto tp0 = clk::now();
        const gpuv3::GpuZbuf::Res& R = gpu_->res((size_t)p);
        Line3dVisDetail& d = det[(size_t)p];
        double v;
        if (R.status == gpuv3::PS_OK) {
            const bool gr = lrays_ && !R.lineVis.empty();
            const ZProv zp{&gpu_->linePixOf((size_t)p), &R.lineZ, gr ? R.lineVis.data() : nullptr, gr ? gpu_->camOf((size_t)p) : nullptr, &nRg, check ? &cRay : nullptr, check ? &cRayBad : nullptr,
                             &nnF, &nnT, check ? &cNn : nullptr, check ? &cNnBad : nullptr};
            if (!check) v = evalImpl(M[(size_t)p], d, nullptr, nullptr, nullptr, false, &zp, &zMiss, nullptr, nullptr);
            else {
                ++cPoses;
                std::array<std::vector<uint8_t>, kLayers> vg, vc;
                const double vgv = evalImpl(M[(size_t)p], d, nullptr, &vg, nullptr, false, &zp, &zMiss, &cZ, &cZBad);
                Line3dVisDetail dc; v = evalImpl(M[(size_t)p], dc, nullptr, &vc, nullptr, false, nullptr, nullptr, nullptr, nullptr);
                for (int l = 0; l < kLayers; ++l) {
                    if (vg[(size_t)l].size() != vc[(size_t)l].size()) cVisBad += (long)std::max(vg[(size_t)l].size(), vc[(size_t)l].size());
                    else for (size_t i = 0; i < vg[(size_t)l].size(); ++i) cVisBad += vg[(size_t)l][i] != vc[(size_t)l][i] ? 1 : 0;
                }
                const bool same = std::memcmp(&vgv, &v, sizeof v) == 0 && d.skipped == dc.skipped && d.allSkipped == dc.allSkipped && d.d.nLayer == dc.d.nLayer
                    && std::memcmp(d.d.rmseLayer.data(), dc.d.rmseLayer.data(), sizeof(double) * kLayers) == 0 && d.visSamples == dc.visSamples
                    && d.crossKAll == dc.crossKAll && d.crossK == dc.crossK;
                if (!same) {
                    if (cValBad < 3) std::printf("[GPU check] line3d-vis: value mismatch pose %ld cpu %.17g gpu %.17g\n", p, v, vgv);
                    ++cValBad;
                }
                d = dc;
            }
        } else { v = evalImpl(M[(size_t)p], d, nullptr, nullptr, nullptr, false, nullptr, nullptr, nullptr, nullptr); ++nCpu; }
        out[(size_t)p] = v;
        tPoseNs += (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now() - tp0).count();
    }

    evals_.fetch_add(nP, std::memory_order_relaxed);
    for (long p = 0; p < nP; ++p) {
        const Line3dVisDetail& d = det[(size_t)p];
        for (int l = 0; l < kLayers; ++l) if (d.skipped[(size_t)l]) skips_[(size_t)l].fetch_add(1, std::memory_order_relaxed);
        if (d.allSkipped) allSkips_.fetch_add(1, std::memory_order_relaxed);
        if (cross_ && d.crossKAll) crossHits_.fetch_add(d.crossKAll, std::memory_order_relaxed);
    }
    const auto t2 = clk::now();
    evalNs_.fetch_add((long long)std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t0).count(), std::memory_order_relaxed);
    gst_.calls++; gst_.poses += nP; gst_.cpuPoses += nCpu; gst_.zMiss += zMiss; gst_.raysGpu += nRg; gst_.tPoseCpu += 1e-9 * (double)tPoseNs; gst_.nnFast += nnF; gst_.nnTie += nnT; gst_.chkNn += cNn; gst_.chkNnBad += cNnBad; gst_.chkRays += cRay; gst_.chkRayBad += cRayBad;
    gst_.chkPoses += cPoses; gst_.chkZ += cZ; gst_.chkZBad += cZBad; gst_.chkVisBad += cVisBad; gst_.chkValBad += cValBad;
    gst_.tGpu += std::chrono::duration<double>(t1 - t0).count(); gst_.tFinish += std::chrono::duration<double>(t2 - t1).count();
    return true;
}

std::string Line3dVisTerm::text() const
{
    std::string s = fmtS("visible parts only (--line3d-visible 1): samples = vertices of the split curves (<= %.2f mm); visible = in front of the camera (Z >= %.0f mm), inside the %dx%d image (pixel = floor(u - %.1f + 0.5)), not occluded in the AAA ray cast (BVH %zu nodes, tol = 1e-3 x diag %.2f mm) and frontmost in the z-buffer (Z <= Zb + s x 1e-3 x diag); recomputed at every evaluation. "
                         "distance = target point -> visible part of the same layer (visible vertices and segments with both ends visible). A layer without visible parts gets the sentinel %.3f mm (= the layer RMSE), "
                         "and a run is rejected (run choice and acceptance) if a layer has fewer visible samples than min(n0, max(floor(%.2f n0), %ld)), n0 = the visible samples at the start of the run. CPU only. Samples",
                         base_->maxSegMm(), kVisNearMm, cam_.W, cam_.H, cam_.off, bvh_.nodes.size(), (double)diag_, sentinelMm_, kVisGuardRatio, kVisGuardAbs);
    const char* nm[3] = {"R", "L", "F"};
    for (int l = 0; l < kLayers; ++l) s += fmtS(" %s %zu (%.1f mm)", nm[l], L_[(size_t)l].P.size() / 3, L_[(size_t)l].len);
    if (!sentinelOn_ || !minCountOn_)
        s += fmtS(". Sentinel %s (--line3d-vis-sentinel %d%s), minimum count %s (--line3d-vis-mincount %d)", sentinelOn_ ? "ON" : "OFF", sentinelOn_ ? 1 : 0,
                  sentinelOn_ ? "" : " -> layers without visible parts are skipped", minCountOn_ ? "ON" : "OFF", minCountOn_ ? 1 : 0);
    if (cross_) {
        std::string hl, sl;
        for (int l = 0; l < kLayers; ++l) { if (crossHand_[(size_t)l]) hl += nm[l]; if (crossLayer_[(size_t)l]) sl += nm[l]; }
        s += fmtS(". Layer collision penalty (--line3d-cross %g %g --line3d-cross-vis %d): %s resampled every %g px; a sample within d %g px of another layer's hand-drawn polyline and farther than d from its own layer's polyline is a collision, "
                  "and w %g mm x (collisions k / samples n) is added to RMSE_line3D. Layers with hand-drawn lines %s, sampled layers %s, collisions counted %ld",
                  crossDPx_, crossWMm_, crossVis_ ? 1 : 0, crossVis_ ? "the visible parts" : "all samples in front of the camera and inside the image (no visibility test)", crossStepPx_, crossDPx_, crossWMm_, hl.empty() ? "none" : hl.c_str(), sl.empty() ? "none" : sl.c_str(), crossHits_.load());
    }
    return s;
}

bool Line3dVisTerm::setCross(const std::array<std::vector<OrderStroke>, kLayers>& strokes, double dPx, double wMm, double stepPx, double zRef, std::string* err, bool visOnly)
{
    auto fail = [&](const char* e) { if (err) *err = e; return false; };
    if (!ok_) return fail("Line3dVisTerm is not complete");
    if (gpu_) return fail("call setCross before setGpu (it changes the sample order on the GPU)");
    if (!(dPx > 0) || !(wMm > 0) || !(stepPx > 0) || !(zRef > 0)) return fail("d / w / step / zRef must be positive");
    if (dPx > 4.0 * std::max(cam_.W, cam_.H)) return fail("d_px is too large for the image");
    crossDPx_ = dPx; crossWMm_ = wMm; crossZRef_ = zRef; crossStepPx_ = stepPx; crossVis_ = visOnly;
    crossStepPl_ = stepPx * zRef / cam_.fx;
    const double cell = 64.0;
    int nLay = 0, nHandL = 0;
    for (int l = 0; l < kLayers; ++l) {

        if (!base_->layerPresent(l) && !base_->curves(l).empty()) buildLayer(l, true);
        crossLayer_[(size_t)l] = !L_[(size_t)l].P.empty();
        if (crossLayer_[(size_t)l]) ++nLay;

        std::vector<double>& S = crossSeg_[(size_t)l]; S.clear();
        for (const auto& st : strokes[(size_t)l]) {
            const size_t np = st.uv.size() / 2;
            if (np < 2) continue;
            for (double c : st.uv) if (!std::isfinite(c)) return fail("a hand-drawn coordinate is not a number");
            for (size_t k = 1; k < np; ++k) S.insert(S.end(), {st.uv[(k - 1) * 2], st.uv[(k - 1) * 2 + 1], st.uv[k * 2], st.uv[k * 2 + 1]});
        }
        crossHand_[(size_t)l] = !S.empty();
        if (crossHand_[(size_t)l]) ++nHandL;

        CrossGrid& G = crossGrid_[(size_t)l]; G = CrossGrid();
        if (S.empty()) continue;
        G.cell = cell; G.gw = (int)std::ceil((cam_.W + 2 * cell) / cell); G.gh = (int)std::ceil((cam_.H + 2 * cell) / cell);
        std::vector<std::vector<int>> cells((size_t)G.gw * G.gh);
        const size_t ns = S.size() / 4;
        for (size_t k = 0; k < ns; ++k) {
            const double* sg = &S[k * 4];
            const double x0 = std::min(sg[0], sg[2]) - dPx - 1.0, x1 = std::max(sg[0], sg[2]) + dPx + 1.0, y0 = std::min(sg[1], sg[3]) - dPx - 1.0, y1 = std::max(sg[1], sg[3]) + dPx + 1.0;
            const int gx0 = std::max(0, (int)std::floor((x0 + cell) / cell)), gx1 = std::min(G.gw - 1, (int)std::floor((x1 + cell) / cell));
            const int gy0 = std::max(0, (int)std::floor((y0 + cell) / cell)), gy1 = std::min(G.gh - 1, (int)std::floor((y1 + cell) / cell));
            for (int gy = gy0; gy <= gy1; ++gy) for (int gx = gx0; gx <= gx1; ++gx) cells[(size_t)gy * G.gw + gx].push_back((int)k);
        }
        G.start.assign((size_t)G.gw * G.gh + 1, 0);
        for (size_t c = 0; c < cells.size(); ++c) G.start[c + 1] = G.start[c] + (int)cells[c].size();
        G.list.clear(); for (const auto& c : cells) G.list.insert(G.list.end(), c.begin(), c.end());
    }
    if (nLay == 0) return fail("no layer with curves");

    (void)nHandL;
    cross_ = true;
    return true;
}

double Line3dVisTerm::crossNear2(int m, double u, double v) const
{
    const CrossGrid& G = crossGrid_[(size_t)m];
    if (G.gw == 0) return HUGE_VAL;
    const int gx = (int)std::floor((u + G.cell) / G.cell), gy = (int)std::floor((v + G.cell) / G.cell);
    if (gx < 0 || gy < 0 || gx >= G.gw || gy >= G.gh) return HUGE_VAL;
    const std::vector<double>& S = crossSeg_[(size_t)m];
    const int c = gy * G.gw + gx;
    double best = HUGE_VAL;
    for (int j = G.start[(size_t)c]; j < G.start[(size_t)c + 1]; ++j) {
        const double* s = &S[(size_t)G.list[(size_t)j] * 4];
        const double ax = s[0], ay = s[1], ux = s[2] - ax, uy = s[3] - ay, L2 = ux * ux + uy * uy;
        double w = L2 > 0 ? ((u - ax) * ux + (v - ay) * uy) / L2 : 0.0;
        w = w < 0 ? 0.0 : (w > 1 ? 1.0 : w);
        const double dx = u - (ax + w * ux), dy = v - (ay + w * uy), q = dx * dx + dy * dy;
        if (q < best) best = q;
    }
    return best;
}

void Line3dVisTerm::crossLayer(int l, const double A[3][3], const double t[3], const std::vector<uint8_t>& vis, Line3dVisDetail& out) const
{

    const Layer& Ly = L_[(size_t)l];
    const int n = (int)(Ly.P.size() / 3);
    thread_local std::vector<double> M, run;
    M.clear();
    for (size_t ci = 0; ci < Ly.curveStart.size(); ++ci) {
        const int b0 = Ly.curveStart[ci], b1 = ci + 1 < Ly.curveStart.size() ? Ly.curveStart[ci + 1] : n;
        for (int i = b0; i < b1;) {
            if (!vis[(size_t)i]) { ++i; continue; }
            run.clear();
            for (; i < b1 && vis[(size_t)i]; ++i) {
                const double* P = &Ly.P[(size_t)i * 3];
                double X[3]; for (int r = 0; r < 3; ++r) X[r] = A[r][0] * P[0] + A[r][1] * P[1] + A[r][2] * P[2] + t[r];
                if (!(X[2] > 0)) continue;
                run.push_back(X[0] / X[2] * crossZRef_); run.push_back(X[1] / X[2] * crossZRef_);
            }
            resample2(run.data(), run.size() / 2, crossStepPl_, M);
        }
    }
    const int m = (int)(M.size() / 2);
    const double d2 = crossDPx_ * crossDPx_;
    long k = 0; std::array<long, kLayers> to{};
    for (int i = 0; i < m; ++i) {

        const double u = M[(size_t)i * 2] / crossZRef_ * cam_.fx + cam_.cx, v = M[(size_t)i * 2 + 1] / crossZRef_ * cam_.fy + cam_.cy;
        const double own = crossHand_[(size_t)l] ? crossNear2(l, u, v) : HUGE_VAL;
        if (own <= d2) continue;
        double best = HUGE_VAL; int bm = -1;
        for (int m2 = 0; m2 < kLayers; ++m2) {
            if (m2 == l || !crossHand_[(size_t)m2]) continue;
            const double q = crossNear2(m2, u, v);
            if (q < best) { best = q; bm = m2; }
        }
        if (bm >= 0 && best <= d2) { ++k; ++to[(size_t)bm]; }
    }
    out.crossN[(size_t)l] = m; out.crossK[(size_t)l] = k; out.crossTo[(size_t)l] = to;
}

}
}

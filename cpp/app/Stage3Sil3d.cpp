#include "AppState.h"
#include "Stage3Sil3d.h"
#include "GpuOutline.h"
#include "OrderAlign.h"
#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <cstdlib>
#include <cstring>
#include <omp.h>

namespace cmdr {
namespace sil3d {

namespace {
inline double d2seg(const double* q, const double* a, const double* b)
{
    const double ab[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    const double aq[3] = {q[0] - a[0], q[1] - a[1], q[2] - a[2]};
    const double L2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    double t = L2 > 0 ? (ab[0] * aq[0] + ab[1] * aq[1] + ab[2] * aq[2]) / L2 : 0.0;
    t = std::max(0.0, std::min(1.0, t));
    const double p[3] = {a[0] + t * ab[0] - q[0], a[1] + t * ab[1] - q[1], a[2] + t * ab[2] - q[2]};
    return p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
}
inline double box2(const double* q, const double* mn, const double* mx)
{
    double g[3];
    for (int a = 0; a < 3; ++a) g[a] = q[a] < mn[a] ? mn[a] - q[a] : (q[a] > mx[a] ? q[a] - mx[a] : 0.0);
    return g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
}
struct Node { double mn[3], mx[3]; int lo, hi, left, right; };
}
struct Scratch {
    std::vector<uint8_t> front;
    std::vector<double> seg;
    std::vector<int> idx;
    std::vector<double> cen;
    std::vector<Node> nodes;
    std::vector<int> eid;
    std::vector<uint8_t> segSide;
    std::vector<double> seg3;
};
namespace {
Scratch& scratch() { thread_local Scratch s; return s; }
Scratch& sideScratch(int s) { thread_local Scratch t[2]; return t[s]; }
}

static double segDistance(const std::vector<double>& pts_, Scratch& S, bool segOk, Sil3dDetail& out, std::vector<double>* perPoint, std::vector<double>* segsOut, std::vector<int>* perIdx);

static double sidedDistance(const std::vector<double>* sidePts, const std::vector<int>* sideIdx, size_t nAll, Scratch& S, bool segOk, Sil3dDetail& out,
                            std::vector<double>* perPoint, std::vector<double>* segsOut, std::vector<int>* perIdx);

Sil3dTerm::Sil3dTerm(const Sil3dSpec& s) : pts_(s.pts), V_(s.V)
{
    const size_t nV = V_.size() / 3, nF = s.F.size() / 3;
    if (pts_.empty() || pts_.size() % 3) { err_ = "no input points"; return; }
    if (nV == 0 || nF == 0 || s.vExcl.size() != nV) { err_ = "no mesh, or the vExcl count differs"; return; }
    fn_.resize(nF * 3); fd_.resize(nF);
    for (size_t f = 0; f < nF; ++f) {
        const double* a = &V_[(size_t)s.F[f * 3] * 3]; const double* b = &V_[(size_t)s.F[f * 3 + 1] * 3]; const double* c = &V_[(size_t)s.F[f * 3 + 2] * 3];
        const double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, v[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
        const double n[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
        for (int k = 0; k < 3; ++k) fn_[f * 3 + k] = n[k];
        fd_[f] = n[0] * a[0] + n[1] * a[1] + n[2] * a[2];
    }

    struct HE { uint32_t lo, hi, f; bool fwd; };
    std::vector<HE> he; he.reserve(nF * 3);
    for (size_t f = 0; f < nF; ++f) for (int k = 0; k < 3; ++k) {
        const uint32_t a = s.F[f * 3 + k], b = s.F[f * 3 + (k + 1) % 3];
        he.push_back({std::min(a, b), std::max(a, b), (uint32_t)f, a < b});
    }
    std::sort(he.begin(), he.end(), [](const HE& x, const HE& y) { return x.lo != y.lo ? x.lo < y.lo : (x.hi != y.hi ? x.hi < y.hi : x.f < y.f); });
    for (size_t i = 0; i < he.size();) {
        size_t j = i; while (j < he.size() && he[j].lo == he[i].lo && he[j].hi == he[i].hi) ++j;
        if (j - i == 2) {
            ++nManifold_;
            if (he[i].fwd == he[i + 1].fwd) ++nSameOrient_;
            if (!s.vExcl[he[i].lo] && !s.vExcl[he[i].hi]) cand_.push_back({he[i].lo, he[i].hi, he[i].f, he[i + 1].f});
        } else ++nNonManifold_;
        i = j;
    }
    for (uint8_t e : s.vExcl) nVExcl_ += e ? 1 : 0;
    if (cand_.empty()) { err_ = "no candidate contour edges"; return; }
    if (!s.ptSide.empty()) {
        if (!s.outline || !s.ex.hand) { err_ = "per-side input points only with the outline model and ex.hand"; return; }
        if (s.ptSide.size() != pts_.size() / 3) { err_ = "ptSide count differs from the input points"; return; }
        ptSide_ = s.ptSide;
        for (size_t i = 0; i < ptSide_.size(); ++i) { const int sd = ptSide_[i] ? 1 : 0; sidePts_[sd].insert(sidePts_[sd].end(), &pts_[i * 3], &pts_[i * 3] + 3); sideIdx_[sd].push_back((int)i); }
    }

    fov_ = s.ex.fov; d2_ = s.ex.d2;
    if ((fov_ || d2_) && !s.outline) { err_ = "ex.fov / ex.d2 only with the outline model"; return; }
    if (fov_) { if (s.fovOk.size() != (size_t)s.cam.W * (size_t)s.cam.H) { err_ = "fovOk size differs from the image"; return; } fovOk_ = s.fovOk; }
    ptsD_ = pts_;
    if (d2_) {
        if (!(s.zRef > 0)) { err_ = "no zRef"; return; }
        zRef_ = s.zRef;
        for (size_t i = 0; i < ptsD_.size() / 3; ++i) {
            const double z = pts_[i * 3 + 2];
            if (!(z > 0)) { err_ = "input point with Z <= 0"; return; }
            ptsD_[i * 3] = pts_[i * 3] / z * zRef_; ptsD_[i * 3 + 1] = pts_[i * 3 + 1] / z * zRef_; ptsD_[i * 3 + 2] = 0.0;
        }
    }
    for (size_t i = 0; i < ptSide_.size(); ++i) { const int sd = ptSide_[i] ? 1 : 0; sidePtsD_[sd].insert(sidePtsD_[sd].end(), &ptsD_[i * 3], &ptsD_[i * 3] + 3); }
    if (s.ex.ord) {
        if (!d2_ || !s.ex.hand || !s.outline) { err_ = "ex.ord only with outline + hand-drawn input + d2"; return; }
        if (!(s.ex.ordStepPx > 0) || !(s.ex.ordTauPx > 0)) { err_ = "ordStepPx / ordTauPx must be positive"; return; }
        stepPl_ = s.ex.ordStepPx * zRef_ / s.cam.fx; tauPl_ = s.ex.ordTauPx * zRef_ / s.cam.fx;
        for (int sd = 0; sd < 2; ++sd) for (const auto& st : s.handStrokes[(size_t)sd]) {
            if (st.size() < 2) continue;
            std::vector<double> px; ordalign::resample2(st.data(), st.size() / 2, s.ex.ordStepPx, px);
            std::vector<double> pl(px.size());
            for (size_t k = 0; k < px.size() / 2; ++k) { pl[k * 2] = (px[k * 2] - s.cam.cx) / s.cam.fx * zRef_; pl[k * 2 + 1] = (px[k * 2 + 1] - s.cam.cy) / s.cam.fy * zRef_; }
            nHandOrd_ += (long)(pl.size() / 2);
            handOrd_[sd].push_back(std::move(pl));
        }
        if (nHandOrd_ == 0) { err_ = "ex.ord: no hand-drawn sil strokes"; return; }
        ord_ = true;
    }
    if (s.outline) {
        auto om = std::make_shared<OutlineModel>();
        om->init(V_, s.F, s.cam, s.rimSeg, s.rimSide, s.vExcl, s.region, s.ex);
        if (!om->ok) { err_ = "outline: " + om->err; return; }
        om_ = om;
    }
    ok_ = true;
}

namespace {
OutlineResult& outlineScratch() { thread_local OutlineResult r; return r; }
}
bool Sil3dTerm::outlineAt(const mm::Mat4f& M, OutlineResult& out, bool detail) const
{
    out = OutlineResult();
    if (!om_) return false;
    double A[3][3], t[3], c[3];
    if (!poseFrame(M, A, t, c)) return false;
    return extractOutline(*om_, A, t, c, out, detail);
}

double Sil3dTerm::eval(const mm::Mat4f& M, int  ) const
{
    const auto t0 = std::chrono::steady_clock::now();
    Sil3dDetail d;
    const double v = evalImpl(M, d, nullptr, nullptr);
    evals_.fetch_add(1, std::memory_order_relaxed);
    if (d.degenerate) degen_.fetch_add(1, std::memory_order_relaxed);
    evalNs_.fetch_add((long long)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count(), std::memory_order_relaxed);
    return v;
}

double Sil3dTerm::evalDetail(const mm::Mat4f& M, Sil3dDetail& out, std::vector<double>* perPoint, std::vector<double>* segsOut, std::vector<int>* perIdx) const
{
    return evalImpl(M, out, perPoint, segsOut, perIdx);
}

bool Sil3dTerm::poseFrame(const mm::Mat4f& M, double A[3][3], double t[3], double c[3]) const
{
    for (int r = 0; r < 3; ++r) { for (int cc = 0; cc < 3; ++cc) A[r][cc] = M.at(r, cc); t[r] = M.at(r, 3); }
    const double det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
    if (!(std::fabs(det) > 1e-300)) return false;

    double Ai[3][3];
    Ai[0][0] = (A[1][1] * A[2][2] - A[1][2] * A[2][1]) / det; Ai[0][1] = (A[0][2] * A[2][1] - A[0][1] * A[2][2]) / det; Ai[0][2] = (A[0][1] * A[1][2] - A[0][2] * A[1][1]) / det;
    Ai[1][0] = (A[1][2] * A[2][0] - A[1][0] * A[2][2]) / det; Ai[1][1] = (A[0][0] * A[2][2] - A[0][2] * A[2][0]) / det; Ai[1][2] = (A[0][2] * A[1][0] - A[0][0] * A[1][2]) / det;
    Ai[2][0] = (A[1][0] * A[2][1] - A[1][1] * A[2][0]) / det; Ai[2][1] = (A[0][1] * A[2][0] - A[0][0] * A[2][1]) / det; Ai[2][2] = (A[0][0] * A[1][1] - A[0][1] * A[1][0]) / det;
    for (int r = 0; r < 3; ++r) c[r] = -(Ai[r][0] * t[0] + Ai[r][1] * t[1] + Ai[r][2] * t[2]);
    return true;
}

bool Sil3dTerm::poseSegments(const mm::Mat4f& M, std::vector<uint8_t>& front, std::vector<double>& seg, std::vector<int>* eid) const
{
    double A[3][3], t[3], c[3];
    if (!poseFrame(M, A, t, c)) return false;
    const size_t nF = fd_.size();
    front.assign(nF, 0);
    for (size_t f = 0; f < nF; ++f) front[f] = (fn_[f * 3] * c[0] + fn_[f * 3 + 1] * c[1] + fn_[f * 3 + 2] * c[2] - fd_[f]) > 0.0 ? 1 : 0;
    seg.clear();
    if (eid) eid->clear();
    auto pose = [&](uint32_t v, double* q) { const double* p = &V_[(size_t)v * 3]; for (int r = 0; r < 3; ++r) q[r] = A[r][0] * p[0] + A[r][1] * p[1] + A[r][2] * p[2] + t[r]; };
    for (size_t k = 0; k < cand_.size(); ++k) {
        const Edge& e = cand_[k];
        if (front[e.f0] == front[e.f1]) continue;
        double q[6]; pose(e.a, q); pose(e.b, q + 3);
        seg.insert(seg.end(), q, q + 6);
        if (eid) eid->push_back((int)k);
    }
    return true;
}

double Sil3dTerm::evalImpl(const mm::Mat4f& M, Sil3dDetail& out, std::vector<double>* perPoint, std::vector<double>* segsOut, std::vector<int>* perIdx) const
{
    out = Sil3dDetail();
    if (perPoint) perPoint->clear();
    if (segsOut) segsOut->clear();
    if (perIdx) perIdx->clear();
    Scratch& S = scratch();
    bool segOk;
    if (om_) {
        double A[3][3], t[3], c[3];
        segOk = poseFrame(M, A, t, c);
        S.seg.clear(); S.eid.clear();
        const bool fix = fov_ || d2_;
        if (segOk) {
            OutlineResult& R = outlineScratch();
            extractOutline(*om_, A, t, c, R, false);
            S.seg = R.seg; S.segSide = R.segSide;
            if (fix) prepSegs(S.seg, S.segSide, segsOut ? &S.seg3 : nullptr);
            if (perIdx) { S.eid.resize(S.seg.size() / 6); for (size_t k = 0; k < S.eid.size(); ++k) S.eid[k] = (int)k; }
        }
        const double v = ord_ ? orderDistance(S, segOk, out, perPoint, nullptr)
                       : sided() ? sidedDistance(sidePtsD_, sideIdx_, ptSide_.size(), S, segOk, out, perPoint, segsOut, perIdx)
                                 : segDistance(ptsD_, S, segOk, out, perPoint, segsOut, perIdx);
        if (fix && segsOut && segOk) *segsOut = S.seg3;
        return v;
    } else segOk = poseSegments(M, S.front, S.seg, perIdx ? &S.eid : nullptr);
    return segDistance(pts_, S, segOk, out, perPoint, segsOut, perIdx);
}

bool Sil3dTerm::prepSegs(std::vector<double>& seg, std::vector<uint8_t>& segSide, std::vector<double>* seg3) const
{
    const OutlineCam& k = om_->cam;
    const size_t m = seg.size() / 6;
    const bool side = segSide.size() == m;
    thread_local std::vector<double> o; thread_local std::vector<uint8_t> os;
    o.clear(); os.clear();
    if (seg3) seg3->clear();
    for (size_t j = 0; j < m; ++j) {
        const double* p = &seg[j * 6];
        bool ok = p[2] > 0 && p[5] > 0;
        for (int e = 0; e < 2 && ok && fov_; ++e) {
            const double* q = p + e * 3;
            const double u = k.fx * q[0] / q[2] + k.cx, v = k.fy * q[1] / q[2] + k.cy;
            const double fx = std::floor(u - k.off + 0.5), fy = std::floor(v - k.off + 0.5);
            if (!(fx >= 0 && fy >= 0 && fx < k.W && fy < k.H) || !fovOk_[(size_t)fy * (size_t)k.W + (size_t)fx]) ok = false;
        }
        if (!ok) continue;
        if (seg3) seg3->insert(seg3->end(), p, p + 6);
        if (d2_) { const double w[6] = {p[0] / p[2] * zRef_, p[1] / p[2] * zRef_, 0.0, p[3] / p[5] * zRef_, p[4] / p[5] * zRef_, 0.0}; o.insert(o.end(), w, w + 6); }
        else o.insert(o.end(), p, p + 6);
        if (side) os.push_back(segSide[j]);
    }
    seg.assign(o.begin(), o.end());
    if (side) segSide.assign(os.begin(), os.end());
    return true;
}

double Sil3dTerm::orderDistance(Scratch& S, bool segOk, Sil3dDetail& out, std::vector<double>* perPoint, std::array<std::vector<double>, 2>* matchPl) const
{
    out = Sil3dDetail(); out.n = nHandOrd_;
    if (perPoint) perPoint->clear();
    if (matchPl) for (auto& v : *matchPl) v.clear();
    if (!segOk) { out.degenerate = true; out.rmse = out.mean = out.max = kDegeneratePenaltyMm; return kDegeneratePenaltyMm; }
    const size_t m = S.seg.size() / 6;
    out.segs = (int)m;
    const bool side = S.segSide.size() == m;
    thread_local std::vector<std::vector<double>> ch[2];
    thread_local std::vector<double> cur;
    ch[0].clear(); ch[1].clear(); cur.clear();
    int curSide = -1;
    auto flush = [&]() { if (curSide >= 0 && !cur.empty()) { ch[curSide].emplace_back(); ordalign::resample2(cur.data(), cur.size() / 2, stepPl_, ch[curSide].back()); } cur.clear(); };
    for (size_t k = 0; k < m; ++k) {
        const double* p = &S.seg[k * 6];
        const int sd = side ? (S.segSide[k] ? 1 : 0) : 0;
        const bool cont = k > 0 && sd == curSide && p[0] == S.seg[(k - 1) * 6 + 3] && p[1] == S.seg[(k - 1) * 6 + 4];
        if (!cont) { flush(); curSide = sd; cur.push_back(p[0]); cur.push_back(p[1]); }
        cur.push_back(p[3]); cur.push_back(p[4]);
    }
    flush();
    const double tau2 = tauPl_ * tauPl_;
    const bool detail = perPoint || matchPl;
    double cost = 0, sumD = 0, mx = 0;
    std::vector<int> bk; std::vector<double> M; std::vector<std::pair<double, int>> key; std::vector<uint8_t> rv;
    for (int sd = 0; sd < 2; ++sd) {
        const auto& C = ch[sd];
        for (const auto& H : handOrd_[sd]) {
            const int n = (int)(H.size() / 2);
            if (C.empty()) {
                cost += n * tau2; sumD += n * tauPl_; mx = std::max(mx, tauPl_);
                if (perPoint) perPoint->insert(perPoint->end(), (size_t)n, tauPl_);
                if (matchPl) (*matchPl)[(size_t)sd].insert((*matchPl)[(size_t)sd].end(), (size_t)n * 2, NAN);
                continue;
            }
            key.clear(); rv.assign(C.size(), 0);
            for (size_t c = 0; c < C.size(); ++c) {
                const auto& Q = C[c]; const size_t q = Q.size() / 2;
                double sumIdx = 0; int first = 0, last = 0;
                for (size_t a = 0; a < q; ++a) {
                    int bi = 0; double bd = DBL_MAX;
                    for (int i = 0; i < n; ++i) { const double dx = Q[a * 2] - H[(size_t)i * 2], dy = Q[a * 2 + 1] - H[(size_t)i * 2 + 1]; const double d2 = dx * dx + dy * dy; if (d2 < bd) { bd = d2; bi = i; } }
                    sumIdx += bi; if (a == 0) first = bi; last = bi;
                }
                rv[c] = first > last ? 1 : 0;
                key.push_back({sumIdx / (double)q, (int)c});
            }
            std::sort(key.begin(), key.end());
            M.clear();
            for (const auto& kc : key) { const auto& Q = C[(size_t)kc.second]; const size_t q = Q.size() / 2;
                for (size_t a = 0; a < q; ++a) { const size_t b = rv[(size_t)kc.second] ? q - 1 - a : a; M.push_back(Q[b * 2]); M.push_back(Q[b * 2 + 1]); } }
            const int mm = (int)(M.size() / 2);
            cost += ordalign::alignCost(H.data(), n, M.data(), mm, false, tau2, detail ? &bk : nullptr);
            if (detail) for (int i = 0; i < n; ++i) {
                const int j = bk[(size_t)i];
                double d = tauPl_;
                if (j >= 0) { const double dx = H[(size_t)i * 2] - M[(size_t)j * 2], dy = H[(size_t)i * 2 + 1] - M[(size_t)j * 2 + 1]; d = std::sqrt(dx * dx + dy * dy); }
                if (perPoint) perPoint->push_back(d);
                if (matchPl) { (*matchPl)[(size_t)sd].push_back(j >= 0 ? M[(size_t)j * 2] : NAN); (*matchPl)[(size_t)sd].push_back(j >= 0 ? M[(size_t)j * 2 + 1] : NAN); }
                sumD += d; mx = std::max(mx, d);
            }
        }
    }
    out.rmse = nHandOrd_ ? std::sqrt(cost / (double)nHandOrd_) : 0.0;
    out.mean = detail && nHandOrd_ ? sumD / (double)nHandOrd_ : 0.0; out.max = detail ? mx : 0.0;
    return out.rmse;
}

bool Sil3dTerm::orderPairs(const mm::Mat4f& M, std::array<std::vector<double>, 2>& handUv, std::array<std::vector<double>, 2>& matchUv) const
{
    for (auto& v : handUv) v.clear();
    for (auto& v : matchUv) v.clear();
    if (!ord_ || !om_) return false;
    double A[3][3], t[3], c[3];
    if (!poseFrame(M, A, t, c)) return false;
    Scratch& S = scratch();
    OutlineResult& R = outlineScratch();
    extractOutline(*om_, A, t, c, R, false);
    S.seg = R.seg; S.segSide = R.segSide;
    prepSegs(S.seg, S.segSide, nullptr);
    Sil3dDetail d; std::array<std::vector<double>, 2> mp;
    orderDistance(S, true, d, nullptr, &mp);
    const OutlineCam& k = om_->cam;
    for (int sd = 0; sd < 2; ++sd) {
        for (const auto& H : handOrd_[sd]) for (size_t q = 0; q < H.size() / 2; ++q) { handUv[(size_t)sd].push_back(H[q * 2] / zRef_ * k.fx + k.cx); handUv[(size_t)sd].push_back(H[q * 2 + 1] / zRef_ * k.fy + k.cy); }
        for (size_t q = 0; q < mp[(size_t)sd].size() / 2; ++q) { matchUv[(size_t)sd].push_back(mp[(size_t)sd][q * 2] / zRef_ * k.fx + k.cx); matchUv[(size_t)sd].push_back(mp[(size_t)sd][q * 2 + 1] / zRef_ * k.fy + k.cy); }
    }
    return true;
}

static double sidedDistance(const std::vector<double>* sidePts, const std::vector<int>* sideIdx, size_t nAll, Scratch& S, bool segOk, Sil3dDetail& out,
                            std::vector<double>* perPoint, std::vector<double>* segsOut, std::vector<int>* perIdx)
{
    out = Sil3dDetail(); out.n = (long)nAll;
    if (!segOk || S.segSide.size() != S.seg.size() / 6) { out.degenerate = true; out.rmse = out.mean = out.max = kDegeneratePenaltyMm; return kDegeneratePenaltyMm; }
    const int m = (int)(S.seg.size() / 6);
    out.segs = m;
    if (segsOut) *segsOut = S.seg;
    if (perPoint) perPoint->assign(nAll, kDegeneratePenaltyMm);
    if (perIdx) perIdx->assign(nAll, -1);
    double sum = 0, sumD = 0, mx = 0;
    std::vector<double> pp; std::vector<int> pi;
    for (int sd = 0; sd < 2; ++sd) {
        const size_t n = sideIdx[sd].size();
        if (n == 0) continue;
        Scratch& T = sideScratch(sd);
        T.seg.clear(); T.eid.clear();
        for (int k = 0; k < m; ++k) if ((S.segSide[(size_t)k] ? 1 : 0) == sd) { T.seg.insert(T.seg.end(), &S.seg[(size_t)k * 6], &S.seg[(size_t)k * 6] + 6); T.eid.push_back(k); }
        Sil3dDetail d;
        pp.clear(); pi.clear();
        segDistance(sidePts[sd], T, true, d, &pp, nullptr, &pi);
        if (d.degenerate) {
            out.degenerate = true;
            sum += (double)n * kDegeneratePenaltyMm * kDegeneratePenaltyMm; sumD += (double)n * kDegeneratePenaltyMm; mx = std::max(mx, kDegeneratePenaltyMm);
            continue;
        }
        for (size_t j = 0; j < n; ++j) {
            const double dd = pp[j]; sum += dd * dd; sumD += dd; mx = std::max(mx, dd);
            const size_t gi = (size_t)sideIdx[sd][j];
            if (perPoint) (*perPoint)[gi] = dd;
            if (perIdx) (*perIdx)[gi] = pi[j];
        }
    }
    out.rmse = std::sqrt(sum / (double)nAll); out.mean = sumD / (double)nAll; out.max = mx;
    return out.rmse;
}

static double segDistance(const std::vector<double>& pts_, Scratch& S, bool segOk, Sil3dDetail& out, std::vector<double>* perPoint, std::vector<double>* segsOut, std::vector<int>* perIdx)
{
    if (!segOk) { out.n = (long)(pts_.size() / 3); out.degenerate = true; out.rmse = out.mean = out.max = kDegeneratePenaltyMm; return kDegeneratePenaltyMm; }
    const int m = (int)(S.seg.size() / 6);
    out.segs = m;
    if (segsOut) *segsOut = S.seg;
    const size_t n = pts_.size() / 3;
    out.n = (long)n;
    if (m == 0) { out.degenerate = true; out.rmse = out.mean = out.max = kDegeneratePenaltyMm; return kDegeneratePenaltyMm; }

    S.idx.resize((size_t)m); S.cen.resize((size_t)m * 3);
    for (int i = 0; i < m; ++i) { S.idx[(size_t)i] = i; for (int a = 0; a < 3; ++a) S.cen[(size_t)i * 3 + a] = 0.5 * (S.seg[(size_t)i * 6 + a] + S.seg[(size_t)i * 6 + 3 + a]); }
    S.nodes.clear();
    {
        struct Job { int node, lo, hi; };
        Job st[256]; int top = 0;
        S.nodes.push_back(Node{}); st[top++] = {0, 0, m};
        while (top > 0) {
            const Job j = st[--top];
            Node nd; nd.lo = j.lo; nd.hi = j.hi; nd.left = nd.right = -1;
            double cmn[3] = {DBL_MAX, DBL_MAX, DBL_MAX}, cmx[3] = {-DBL_MAX, -DBL_MAX, -DBL_MAX};
            for (int a = 0; a < 3; ++a) { nd.mn[a] = DBL_MAX; nd.mx[a] = -DBL_MAX; }
            for (int i = j.lo; i < j.hi; ++i) {
                const int s = S.idx[(size_t)i];
                for (int a = 0; a < 3; ++a) {
                    const double p = S.seg[(size_t)s * 6 + a], q = S.seg[(size_t)s * 6 + 3 + a];
                    nd.mn[a] = std::min(nd.mn[a], std::min(p, q)); nd.mx[a] = std::max(nd.mx[a], std::max(p, q));
                    cmn[a] = std::min(cmn[a], S.cen[(size_t)s * 3 + a]); cmx[a] = std::max(cmx[a], S.cen[(size_t)s * 3 + a]);
                }
            }
            if (j.hi - j.lo > 4 && top < 250) {
                int ax = 0; for (int a = 1; a < 3; ++a) if (cmx[a] - cmn[a] > cmx[ax] - cmn[ax]) ax = a;
                const int mid = (j.lo + j.hi) / 2;
                std::nth_element(S.idx.begin() + j.lo, S.idx.begin() + mid, S.idx.begin() + j.hi, [&](int u, int v) {
                    const double x = S.cen[(size_t)u * 3 + ax], y = S.cen[(size_t)v * 3 + ax]; return x < y || (x == y && u < v); });
                nd.left = (int)S.nodes.size(); S.nodes.push_back(Node{}); nd.right = (int)S.nodes.size(); S.nodes.push_back(Node{});
                st[top++] = {nd.right, mid, j.hi}; st[top++] = {nd.left, j.lo, mid};
            }
            S.nodes[(size_t)j.node] = nd;
        }
    }
    double sum = 0, sumD = 0, mx = 0; int hint = -1;
    if (perPoint) perPoint->reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const double* q = &pts_[i * 3];
        double best = hint >= 0 ? d2seg(q, &S.seg[(size_t)hint * 6], &S.seg[(size_t)hint * 6 + 3]) : DBL_MAX;
        int bi = hint;
        struct It { int node; double b2; };
        It st[256]; int top = 0;
        st[top++] = {0, 0.0};
        while (top > 0) {
            const It it = st[--top];
            if (it.b2 > best) continue;
            const Node& nd = S.nodes[(size_t)it.node];
            if (nd.left < 0) {
                for (int k = nd.lo; k < nd.hi; ++k) {
                    const int s = S.idx[(size_t)k];
                    const double d2 = d2seg(q, &S.seg[(size_t)s * 6], &S.seg[(size_t)s * 6 + 3]);
                    if (d2 < best) { best = d2; bi = s; }
                }
                continue;
            }
            const Node& L = S.nodes[(size_t)nd.left]; const Node& R = S.nodes[(size_t)nd.right];
            const double bl = box2(q, L.mn, L.mx), br = box2(q, R.mn, R.mx);
            if (bl <= br) { if (br <= best) st[top++] = {nd.right, br}; if (bl <= best) st[top++] = {nd.left, bl}; }
            else          { if (bl <= best) st[top++] = {nd.left, bl};  if (br <= best) st[top++] = {nd.right, br}; }
        }
        hint = bi;
        const double d = std::sqrt(best);
        if (perPoint) perPoint->push_back(d);
        if (perIdx) perIdx->push_back(bi >= 0 ? S.eid[(size_t)bi] : -1);
        sum += d * d; sumD += d; mx = std::max(mx, d);
    }
    out.rmse = std::sqrt(sum / (double)n); out.mean = sumD / (double)n; out.max = mx;
    return out.rmse;
}

bool Sil3dTerm::setBackend(std::shared_ptr<Sil3dBackend> b, std::string* err)
{
    backend_.reset(); broken_.store(false);
    if (!b) return true;
    if (!ok_) { if (err) *err = "Sil3dTerm is not complete"; return false; }
    if (om_) { if (err) *err = "the outline model (--sil3d-model outline) is not on the GPU (evaluated on the CPU)"; return false; }
    if (cand_.size() > (size_t)kSilMaxEdge) { if (err) *err = "too many candidate edges (" + std::to_string(cand_.size()) + " > " + std::to_string(kSilMaxEdge) + ")"; return false; }
    const size_t n = pts_.size() / 3;
    c0_.assign(3, 0.0);
    for (size_t i = 0; i < n; ++i) for (int k = 0; k < 3; ++k) c0_[(size_t)k] += pts_[i * 3 + k];
    for (int k = 0; k < 3; ++k) c0_[(size_t)k] /= (double)n;
    std::vector<float> pf(n * 3); ptsMax_ = 0;
    for (size_t i = 0; i < n; ++i) for (int k = 0; k < 3; ++k) { const double w = pts_[i * 3 + k] - c0_[(size_t)k]; pf[i * 3 + k] = (float)w; ptsMax_ = std::max(ptsMax_, std::fabs(w)); }
    std::vector<uint32_t> ed(cand_.size() * 4);
    for (size_t k = 0; k < cand_.size(); ++k) { ed[k * 4] = cand_[k].a; ed[k * 4 + 1] = cand_[k].b; ed[k * 4 + 2] = cand_[k].f0; ed[k * 4 + 3] = cand_[k].f1; }
    if (!b->setPoints(pf)) { if (err) *err = "setPoints: " + b->info(); return false; }
    if (!b->setMesh(V_, fn_, fd_, ed)) { if (err) *err = "setMesh: " + b->info(); return false; }
    backend_ = std::move(b);
    return true;
}

bool Sil3dTerm::batchImpl(const std::vector<mm::Mat4f>& M, std::vector<Sil3dDetail>& out, std::vector<std::vector<double>>* perPoint,
                          std::vector<std::vector<int>>* perIdx, std::vector<std::vector<uint8_t>>* cpuSearched) const
{
    using clk = std::chrono::steady_clock;
    const long nP = (long)M.size(); const size_t n = pts_.size() / 3;
    out.assign((size_t)nP, Sil3dDetail());
    if (perPoint) perPoint->assign((size_t)nP, std::vector<double>());
    if (perIdx) perIdx->assign((size_t)nP, std::vector<int>());
    if (cpuSearched) cpuSearched->assign((size_t)nP, std::vector<uint8_t>());
    if (nP == 0) return true;
    if (!hasBackend()) return false;
    const auto t0 = clk::now();

    std::vector<double> pose((size_t)nP * 18, 0.0); std::vector<float> win((size_t)nP, 0.0f); std::vector<int> active((size_t)nP, 0);
    for (long p = 0; p < nP; ++p) {
        double A[3][3], t[3], c[3];
        if (!poseFrame(M[(size_t)p], A, t, c)) continue;
        active[(size_t)p] = 1;
        double* o = &pose[(size_t)p * 18];
        for (int r = 0; r < 3; ++r) { for (int k = 0; k < 3; ++k) o[r * 3 + k] = A[r][k]; o[9 + r] = t[r]; o[12 + r] = c[r]; o[15 + r] = c0_[(size_t)r]; }

        win[(size_t)p] = (float)(ptsMax_ * (1.0 + 1e-6));
    }
    const auto t1 = clk::now();

    std::vector<int> cnt, unsure; std::vector<uint32_t> res;
    {
        static const long failAfter = std::getenv("CMDR_GPU_SIL3D_FAIL_AFTER") ? std::atol(std::getenv("CMDR_GPU_SIL3D_FAIL_AFTER")) : -1;
        const bool ok = !(failAfter >= 0 && bst_.calls >= failAfter) && backend_->run(pose, win, active, cnt, unsure, res)
                        && res.size() == (size_t)nP * n * 2 && cnt.size() == (size_t)nP && unsure.size() == (size_t)nP;
        if (!ok) { broken_.store(true); bst_.failures++; return false; }
    }
    const auto t2 = clk::now();

    long nCpu = 0, nCand = 0, nUnsure = 0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(+:nCpu, nCand, nUnsure)
    for (long p = 0; p < nP; ++p) {
        Sil3dDetail& o = out[(size_t)p];
        std::vector<double>* pp = perPoint ? &(*perPoint)[(size_t)p] : nullptr;
        std::vector<int>* pi = perIdx ? &(*perIdx)[(size_t)p] : nullptr;
        std::vector<uint8_t>* pc = cpuSearched ? &(*cpuSearched)[(size_t)p] : nullptr;
        if (!active[(size_t)p]) { o.n = (long)n; o.degenerate = true; o.rmse = o.mean = o.max = kDegeneratePenaltyMm; continue; }
        if (unsure[(size_t)p] > 0) {
            evalImpl(M[(size_t)p], o, pp, nullptr, pi);
            if (pc) pc->assign(n, 1);
            ++nUnsure; nCpu += (long)n;
            continue;
        }
        o.n = (long)n;
        const int m = cnt[(size_t)p];
        if (m == 0) { o.degenerate = true; o.rmse = o.mean = o.max = kDegeneratePenaltyMm; continue; }
        o.segs = m;
        double A[3][3], t[3], c[3];
        poseFrame(M[(size_t)p], A, t, c);
        auto poseV = [&](uint32_t v, double* q) { const double* pv = &V_[(size_t)v * 3]; for (int r = 0; r < 3; ++r) q[r] = A[r][0] * pv[0] + A[r][1] * pv[1] + A[r][2] * pv[2] + t[r]; };
        if (pp) pp->reserve(n);
        if (pi) pi->reserve(n);
        if (pc) pc->assign(n, 0);
        thread_local std::vector<uint8_t> front; thread_local std::vector<double> segAll; thread_local std::vector<int> eidAll;
        bool haveAll = false;
        const uint32_t* R = res.data() + (size_t)p * n * 2;
        double sum = 0, sumD = 0, mx = 0;
        for (size_t i = 0; i < n; ++i) {
            const double* q = &pts_[i * 3];
            const uint32_t w0 = R[i * 2], w1 = R[i * 2 + 1];
            int nc = (int)(w0 & 7u) - 1;
            const int ci[kSilCand] = {(int)((w0 >> 3) & 0x7FFFu), (int)(((w0 >> 18) & 0x3FFFu) | ((w1 & 1u) << 14)), (int)((w1 >> 1) & 0x7FFFu), (int)((w1 >> 16) & 0x7FFFu)};
            double best = DBL_MAX; int bi = -1;
            if (nc >= 1 && nc <= kSilCand) {
                for (int k = 0; k < nc; ++k) {
                    const int e = ci[k];
                    if (e < 0 || (size_t)e >= cand_.size()) { nc = -1; break; }
                    double s6[6]; poseV(cand_[(size_t)e].a, s6); poseV(cand_[(size_t)e].b, s6 + 3);
                    const double d2 = d2seg(q, s6, s6 + 3);
                    if (d2 < best) { best = d2; bi = e; }
                }
                if (nc > 0) nCand += nc;
            } else nc = -1;
            if (nc < 0) {
                if (!haveAll) { poseSegments(M[(size_t)p], front, segAll, &eidAll); haveAll = true; }
                best = DBL_MAX; bi = -1;
                const int ma = (int)(segAll.size() / 6);
                for (int k = 0; k < ma; ++k) { const double d2 = d2seg(q, &segAll[(size_t)k * 6], &segAll[(size_t)k * 6 + 3]); if (d2 < best) { best = d2; bi = eidAll[(size_t)k]; } }
                ++nCpu; if (pc) (*pc)[i] = 1;
            }
            const double d = std::sqrt(best);
            if (pp) pp->push_back(d);
            if (pi) pi->push_back(bi);
            sum += d * d; sumD += d; mx = std::max(mx, d);
        }
        o.rmse = std::sqrt(sum / (double)n); o.mean = sumD / (double)n; o.max = mx;
    }
    const auto t3 = clk::now();
    bst_.calls++; bst_.poses += nP; bst_.points += nP * (long)n; bst_.cpuSearched += nCpu; bst_.candidates += nCand; bst_.unsurePoses += nUnsure;
    bst_.tPrep += std::chrono::duration<double>(t1 - t0).count(); bst_.tGpu += std::chrono::duration<double>(t2 - t1).count(); bst_.tFinish += std::chrono::duration<double>(t3 - t2).count();
    return true;
}

bool Sil3dTerm::setOutlineGpu(std::shared_ptr<gpuv3::Shared> g, std::string* err)
{
    ogpu_.reset(); obroken_.store(false);
    if (!g) return true;
    if (!ok_ || !om_) { if (err) *err = "not the outline model (--sil3d-model outline)"; return false; }
    if (!g->gpu) { if (err) *err = "no GPU"; return false; }
    const gpuv3::ZCam& z = g->gpu->cam(); const OutlineCam& k = om_->cam;
    if (z.fx != k.fx || z.fy != k.fy || z.cx != k.cx || z.cy != k.cy || z.W != k.W || z.H != k.H || z.off != k.off) { if (err) *err = "K / image size / pixel convention differ from the GPU settings"; return false; }
    if (!g->gpu->sameMesh(om_->V, om_->F)) { if (err) *err = "the GPU mesh (setMesh) differs from the outline mesh"; return false; }
    g->wantOutline = true;
    orays_ = g->rays && g->shareBvh(om_->bvh, om_->diag);
    ogpu_ = std::move(g);
    return true;
}

bool Sil3dTerm::outlineGpuBatch(const std::vector<mm::Mat4f>& M, std::vector<double>& outV) const
{
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    if (!hasOutlineGpu()) return false;
    if (!ogpu_->ensure(M)) {
        obroken_.store(true); ost_.failures++;
        std::printf("[GPU] sil3d-outline: batched GPU evaluation failed -> CPU from now on (same values)  %s\n", ogpu_->gpu ? ogpu_->gpu->info().c_str() : "");
        return false;
    }
    const auto t1 = clk::now();
    static const bool check = std::getenv("CMDR_GPU_CHECK") != nullptr;
    const long nP = (long)M.size();
    outV.assign((size_t)nP, 0.0);
    std::vector<uint8_t> dg((size_t)nP, 0);
    long nCpu = 0, nFail = 0, nRay = 0, nRayG = 0, cRay = 0, cRayBad = 0; long long tPoseNs = 0;
    long long cCovPx = 0; long cPoses = 0, cCovBad = 0, cCandBad = 0, cTriBad = 0, cPts = 0, cPtsBad = 0, cStBad = 0, cSegBad = 0, cValBad = 0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(+:tPoseNs, nCpu, nFail, nRay, nRayG, cRay, cRayBad, cPoses, cCovPx, cCovBad, cCandBad, cTriBad, cPts, cPtsBad, cStBad, cSegBad, cValBad)
    for (long p = 0; p < nP; ++p) {
        const auto tp0 = clk::now();
        const gpuv3::GpuZbuf::Res& R = ogpu_->res((size_t)p);
        Sil3dDetail d; double v = 0; bool done = false;
        double A[3][3], t[3], c[3];
        if (R.status == gpuv3::PS_OK && poseFrame(M[(size_t)p], A, t, c)) {
            thread_local std::vector<double> seg; thread_local std::vector<OutlinePoint> allG; thread_local std::vector<uint8_t> segSide;
            long ry = 0, ryg = 0;
            const bool gr = orays_ && !R.candVis.empty();
            if (gpuv3::finishOutline(*om_, A, t, c, R.cov, R.candPix, R.candTri, gr ? R.candPf.data() : nullptr, gr ? R.candVis.data() : nullptr, gr ? ogpu_->camOf((size_t)p) : nullptr,
                                     seg, check ? &allG : nullptr, &ry, &ryg, check ? &cRay : nullptr, check ? &cRayBad : nullptr, om_->ex.hand ? &segSide : nullptr)) {
                Scratch& S = scratch(); S.seg = seg; S.eid.clear();
                if (fov_ || d2_) { S.segSide = segSide; prepSegs(S.seg, S.segSide, nullptr); }
                if (ord_) v = orderDistance(S, true, d, nullptr, nullptr);
                else if (sided()) { if (!(fov_ || d2_)) S.segSide = segSide; v = sidedDistance(sidePtsD_, sideIdx_, ptSide_.size(), S, true, d, nullptr, nullptr, nullptr); }
                else v = segDistance(ptsD_, S, true, d, nullptr, nullptr, nullptr);
                done = true; nRay += ry; nRayG += ryg;
                if (check) {
                    ++cPoses;
                    thread_local std::vector<int> triC; thread_local std::vector<uint32_t> candC; thread_local std::vector<int> candTC;
                    thread_local std::vector<uint32_t> covC; thread_local std::vector<OutlinePoint> allC; thread_local std::vector<double> segC2;
                    const int W = om_->cam.W, H = om_->cam.H, WW = (W + 31) / 32;
                    gpuv3::cpuZbufferTri(*om_, A, t, triC);
                    covC.assign((size_t)H * WW, 0u);
                    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) if (triC[(size_t)y * W + x] >= 0) covC[(size_t)y * WW + (x >> 5)] |= 1u << (x & 31);
                    const uint32_t* cg = R.cov;
                    for (size_t w = 0; w < covC.size(); ++w) { uint32_t xx = covC[w] ^ cg[w]; while (xx) { xx &= xx - 1u; ++cCovBad; } }
                    cCovPx += (long)W * H;

                    candC.clear(); candTC.clear();
                    for (int y = 1; y + 1 < H; ++y) for (int x = 1; x + 1 < W; ++x) {
                        const int f = triC[(size_t)y * W + x]; if (f < 0) continue;
                        if (triC[(size_t)y * W + x - 1] < 0 || triC[(size_t)y * W + x + 1] < 0 || triC[(size_t)(y - 1) * W + x] < 0 || triC[(size_t)(y + 1) * W + x] < 0) { candC.push_back((uint32_t)(y * W + x)); candTC.push_back(f); }
                    }
                    if (candC != R.candPix) cCandBad += (long)std::max(candC.size(), R.candPix.size());
                    else for (size_t k = 0; k < candC.size(); ++k) if (candTC[k] != R.candTri[k]) ++cTriBad;

                    long ryc = 0;
                    gpuv3::finishOutline(*om_, A, t, c, covC.data(), candC, candTC, nullptr, nullptr, nullptr, segC2, &allC, &ryc, nullptr, nullptr, nullptr);
                    cPts += (long)allC.size();
                    if (allC.size() != allG.size()) cPtsBad += (long)std::max(allC.size(), allG.size());
                    else for (size_t k = 0; k < allC.size(); ++k) {
                        const OutlinePoint& a = allC[k]; const OutlinePoint& b = allG[k];
                        if (a.px != b.px || a.py != b.py || a.tri != b.tri || std::memcmp(a.X, b.X, sizeof a.X) != 0) ++cPtsBad;
                        else if (a.status != b.status) ++cStBad;
                    }
                    OutlineResult& RC = outlineScratch();
                    extractOutline(*om_, A, t, c, RC, false);
                    if (RC.seg.size() != seg.size() || (!seg.empty() && std::memcmp(RC.seg.data(), seg.data(), seg.size() * sizeof(double)) != 0)) ++cSegBad;
                    Sil3dDetail dc; const double vc = evalImpl(M[(size_t)p], dc, nullptr, nullptr);
                    if (std::memcmp(&vc, &v, sizeof v) != 0 || dc.degenerate != d.degenerate || dc.segs != d.segs) {
                        if (cValBad < 3) std::printf("[GPU check] sil3d-outline: value mismatch pose %ld cpu %.17g gpu %.17g (segs %d / %d)\n", p, vc, v, dc.segs, d.segs);
                        ++cValBad;
                    }
                    v = vc; d = dc;
                }
            } else ++nFail;
        }
        if (!done) { v = evalImpl(M[(size_t)p], d, nullptr, nullptr); ++nCpu; }
        outV[(size_t)p] = v; dg[(size_t)p] = d.degenerate ? 1 : 0;
        tPoseNs += (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now() - tp0).count();
    }
    long ndg = 0; for (uint8_t b : dg) ndg += b;
    evals_.fetch_add(nP, std::memory_order_relaxed);
    degen_.fetch_add(ndg, std::memory_order_relaxed);
    const auto t2 = clk::now();
    evalNs_.fetch_add((long long)std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t0).count(), std::memory_order_relaxed);
    ost_.calls++; ost_.poses += nP; ost_.cpuPoses += nCpu; ost_.finishFail += nFail; ost_.tPoseCpu += 1e-9 * (double)tPoseNs; ost_.rays += nRay; ost_.raysGpu += nRayG; ost_.chkRays += cRay; ost_.chkRayBad += cRayBad;
    ost_.chkPoses += cPoses; ost_.chkCovPx += cCovPx; ost_.chkCovBad += cCovBad; ost_.chkCandBad += cCandBad; ost_.chkTriBad += cTriBad;
    ost_.chkPts += cPts; ost_.chkPtsBad += cPtsBad; ost_.chkStatusBad += cStBad; ost_.chkSegBad += cSegBad; ost_.chkValBad += cValBad;
    ost_.tGpu += std::chrono::duration<double>(t1 - t0).count(); ost_.tFinish += std::chrono::duration<double>(t2 - t1).count();
    return true;
}

bool Sil3dTerm::evalBatch(const std::vector<mm::Mat4f>& M, std::vector<double>& out) const
{
    if (om_) return outlineGpuBatch(M, out);
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<Sil3dDetail> d;
    if (!batchImpl(M, d, nullptr, nullptr, nullptr)) {
        std::printf("[GPU] sil3d: batched GPU evaluation failed -> CPU from now on (same values)  %s\n", backend_ ? backend_->info().c_str() : "");
        return false;
    }
    out.resize(M.size());
    long dg = 0;
    for (size_t i = 0; i < M.size(); ++i) { out[i] = d[i].degenerate ? kDegeneratePenaltyMm : d[i].rmse; dg += d[i].degenerate ? 1 : 0; }
    evals_.fetch_add((long)M.size(), std::memory_order_relaxed);
    degen_.fetch_add(dg, std::memory_order_relaxed);
    evalNs_.fetch_add((long long)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count(), std::memory_order_relaxed);
    return true;
}

bool Sil3dTerm::evalBatchDetail(const std::vector<mm::Mat4f>& M, std::vector<Sil3dDetail>& out, std::vector<std::vector<double>>* perPoint,
                                std::vector<std::vector<int>>* perIdx, std::vector<std::vector<uint8_t>>* cpuSearched) const
{
    return batchImpl(M, out, perPoint, perIdx, cpuSearched);
}

}
}

namespace cm {

namespace {

void edt1(const double* f, int n, double* d, int* v, double* z)
{
    int k = 0; v[0] = 0; z[0] = -1e300; z[1] = 1e300;
    for (int q = 1; q < n; ++q) {
        double s = ((f[q] + (double)q * q) - (f[v[k]] + (double)v[k] * v[k])) / (2.0 * q - 2.0 * v[k]);
        while (s <= z[k]) { --k; s = ((f[q] + (double)q * q) - (f[v[k]] + (double)v[k] * v[k])) / (2.0 * q - 2.0 * v[k]); }
        ++k; v[k] = q; z[k] = s; z[k + 1] = 1e300;
    }
    k = 0;
    for (int q = 0; q < n; ++q) { while (z[k + 1] < q) ++k; d[q] = ((double)q - v[k]) * ((double)q - v[k]) + f[v[k]]; }
}
std::vector<double> edt2(const std::vector<uint8_t>& feat, int W, int H)
{
    const double INF = 1e20;
    std::vector<double> g((size_t)W * H);
    const int N = std::max(W, H);
    std::vector<double> f((size_t)N), d((size_t)N), z((size_t)N + 1); std::vector<int> v((size_t)N);
    for (int x = 0; x < W; ++x) {
        for (int y = 0; y < H; ++y) f[(size_t)y] = feat[(size_t)y * W + x] ? 0.0 : INF;
        edt1(f.data(), H, d.data(), v.data(), z.data());
        for (int y = 0; y < H; ++y) g[(size_t)y * W + x] = d[(size_t)y];
    }
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) f[(size_t)x] = g[(size_t)y * W + x];
        edt1(f.data(), W, d.data(), v.data(), z.data());
        for (int x = 0; x < W; ++x) g[(size_t)y * W + x] = d[(size_t)x];
    }
    return g;
}

std::vector<uint8_t> borderConnected(const std::vector<uint8_t>& in, int W, int H)
{
    std::vector<uint8_t> r((size_t)W * H, 0); std::vector<int> st;
    auto push = [&](int x, int y) { const size_t i = (size_t)y * W + x; if (in[i] && !r[i]) { r[i] = 1; st.push_back((int)i); } };
    for (int x = 0; x < W; ++x) { push(x, 0); push(x, H - 1); }
    for (int y = 0; y < H; ++y) { push(0, y); push(W - 1, y); }
    while (!st.empty()) {
        const int i = st.back(); st.pop_back(); const int x = i % W, y = i / W;
        if (x > 0) push(x - 1, y); if (x + 1 < W) push(x + 1, y); if (y > 0) push(x, y - 1); if (y + 1 < H) push(x, y + 1);
    }
    return r;
}

std::vector<uint8_t> morphCross(const std::vector<uint8_t>& in, int W, int H, bool erode)
{
    std::vector<uint8_t> o((size_t)W * H, 0);
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        auto at = [&](int xx, int yy) -> int { return (xx < 0 || yy < 0 || xx >= W || yy >= H) ? 0 : in[(size_t)yy * W + xx]; };
        const int c = at(x, y), l = at(x - 1, y), r = at(x + 1, y), u = at(x, y - 1), d = at(x, y + 1);
        o[(size_t)y * W + x] = erode ? (uint8_t)(c && l && r && u && d) : (uint8_t)(c || l || r || u || d);
    }
    return o;
}

int components8(const std::vector<uint8_t>& m, int W, int H, std::vector<int>& lab, std::vector<long>& area)
{
    lab.assign((size_t)W * H, 0); area.clear(); std::vector<int> st; int n = 0;
    for (int i0 = 0; i0 < W * H; ++i0) {
        if (!m[(size_t)i0] || lab[(size_t)i0]) continue;
        ++n; area.push_back(1); lab[(size_t)i0] = n; st.push_back(i0);
        while (!st.empty()) {
            const int i = st.back(); st.pop_back(); const int x = i % W, y = i / W;
            for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
                const int xx = x + dx, yy = y + dy; if (xx < 0 || yy < 0 || xx >= W || yy >= H) continue;
                const size_t j = (size_t)yy * W + xx; if (m[j] && !lab[j]) { lab[j] = n; ++area.back(); st.push_back((int)j); }
            }
        }
    }
    return n;
}
double segDist2(const double* q, const double* a, const double* b)
{
    const double ab[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, aq[3] = {q[0] - a[0], q[1] - a[1], q[2] - a[2]};
    const double L2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    double t = L2 > 0 ? (ab[0] * aq[0] + ab[1] * aq[1] + ab[2] * aq[2]) / L2 : 0.0; t = std::max(0.0, std::min(1.0, t));
    double s = 0; for (int k = 0; k < 3; ++k) { const double e = a[k] + t * ab[k] - q[k]; s += e * e; } return s;
}
}

std::shared_ptr<cmdr::sil3d::Sil3dTerm> buildSil3dTerm(const FrameInputs& fi, const std::string& instPng, const DepthMap& dm, const BandsResult& bands,
                                                        const std::vector<float>& cloudXyz, const std::vector<int>& cloudPix, bool pixCentre, double a0,
                                                        const LiverModel& model, const Labels3DResult& l3, const std::string& depthMode,
                                                        Sil3dBuild& info, std::string* err, const std::string& modelMode, const cmdr::sil3d::OutlineExcl& ex)
{
    auto fail = [&](const std::string& e) { if (err) *err = e; return std::shared_ptr<cmdr::sil3d::Sil3dTerm>(); };
    info = Sil3dBuild(); info.depthMode = depthMode; info.instPath = instPng; info.modelMode = modelMode; info.ex = ex;
    if (modelMode != "edges" && modelMode != "outline") return fail("--sil3d-model must be edges|outline: " + modelMode);
    if (depthMode == "pixel") info.innerR = 0;
    else if (depthMode == "inner5") info.innerR = 5;
    else if (depthMode == "inner10") info.innerR = 10;
    else if (depthMode == "inner15") info.innerR = 15;
    else return fail("--sil3d-depth must be pixel|inner5|inner10|inner15: " + depthMode);
    const int W = fi.W, H = fi.H;
    if (fi.mask.size() != (size_t)W * H || fi.rgb.size() != (size_t)W * H * 4) return fail("no rgb / mask");
    if (!dm.valid() || dm.W != W || dm.H != H) return fail("depth size differs from rgb");
    if (!model.hasLiver || model.liver.nV() == 0 || !l3.ok) return fail("no liver.obj / labels.json");
    std::vector<uint8_t> inst; int iw = 0, ih = 0;
    inst.assign((size_t)W * H, 0); (void)iw; (void)ih;
    for (auto& v : inst) v = v ? 1 : 0;
    std::vector<uint8_t> mask((size_t)W * H);
    for (size_t i = 0; i < mask.size(); ++i) mask[i] = fi.mask[i] > 0 ? 1 : 0;
    {
        std::vector<int> lab; std::vector<long> area;
        info.maskComponents = components8(mask, W, H, lab, area);
        info.componentAreas = area; std::sort(info.componentAreas.begin(), info.componentAreas.end(), std::greater<long>());
        for (size_t i = 0; i < mask.size(); ++i) if (lab[i] && area[(size_t)lab[i] - 1] < kMinComponentPx) { mask[i] = 0; ++info.islandPxRemoved; }
        for (long a : area) if (a < kMinComponentPx) ++info.islandsRemoved;
    }

    std::vector<uint8_t> bg((size_t)W * H); for (size_t i = 0; i < bg.size(); ++i) bg[i] = mask[i] ? 0 : 1;
    const std::vector<uint8_t> outerBg = borderConnected(bg, W, H);
    std::vector<uint8_t> filled((size_t)W * H); for (size_t i = 0; i < filled.size(); ++i) filled[i] = outerBg[i] ? 0 : 1;

    std::vector<uint8_t> dark((size_t)W * H);
    for (size_t i = 0; i < dark.size(); ++i) { const int s = (int)fi.rgb[i * 4] + fi.rgb[i * 4 + 1] + fi.rgb[i * 4 + 2]; dark[i] = s <= 36 ? 1 : 0; }
    std::vector<uint8_t> outside = borderConnected(dark, W, H);
    outside = morphCross(morphCross(outside, W, H, true), W, H, true);
    outside = morphCross(morphCross(outside, W, H, false), W, H, false);
    const std::vector<double> dOut = edt2(outside, W, H), dInst = edt2(inst, W, H);

    std::vector<uint8_t> rim((size_t)W * H, 0);
    for (int b : {B_RIM_R, B_RIM_L}) {
        const Band& bd = bands.band[b];
        if (!bd.present || bd.absent) continue;
        auto put = [&](double x, double y) { const int px = (int)std::floor(x), py = (int)std::floor(y); if (px >= 0 && py >= 0 && px < W && py < H) rim[(size_t)py * W + px] = 1; };
        for (const auto& l : bd.lines) {
            if (l.size() == 1) put(l[0][0], l[0][1]);
            for (size_t j = 1; j < l.size(); ++j) {
                const double x0 = l[j - 1][0], y0 = l[j - 1][1], x1 = l[j][0], y1 = l[j][1];
                const int ns = std::max(1, (int)std::ceil(std::max(std::fabs(x1 - x0), std::fabs(y1 - y0)) / 0.25));
                for (int s = 0; s <= ns; ++s) { const double tt = (double)s / ns; put(x0 + tt * (x1 - x0), y0 + tt * (y1 - y0)); }
            }
        }
    }
    const std::vector<double> dRim = edt2(rim, W, H);
    std::vector<uint8_t> notMask((size_t)W * H); for (size_t i = 0; i < notMask.size(); ++i) notMask[i] = mask[i] ? 0 : 1;
    const std::vector<double> dIn = edt2(notMask, W, H);
    std::vector<int> pix2cloud;
    if (info.innerR == 0) { pix2cloud.assign((size_t)W * H, -1); for (size_t i = 0; i < cloudPix.size(); ++i) if (cloudPix[i] >= 0) pix2cloud[(size_t)cloudPix[i]] = (int)i; }
    const Intrinsics& K = fi.K;
    const double off = pixCentre ? 0.5 : 0.0;
    auto depthOk = [&](size_t i) { const float d = dm.d[i]; return std::isfinite(d) && d > 0.0f; };
    cmdr::sil3d::Sil3dSpec spec;
    long cntSum = 0; long cntMin = -1, cntMax = 0; double pxChk = 0; long nChk = 0;
    std::vector<double> buf;
    const bool hand = ex.hand && modelMode == "outline";
    if (hand) {
        info.hand = true;

        int liftSide = 0;
        auto lift = [&](int x, int y, double X[3]) -> bool {
            const size_t i = (size_t)y * W + x;
            if (info.innerR == 0) { const int ci = pix2cloud[i]; if (ci < 0) return false; for (int k = 0; k < 3; ++k) X[k] = cloudXyz[(size_t)ci * 3 + k]; return true; }
            auto gather = [&](int R) {
                buf.clear();
                for (int dy = -R; dy <= R; ++dy) for (int dx = -R; dx <= R; ++dx) {
                    if (dx * dx + dy * dy > R * R) continue;
                    const int xx = x + dx, yy = y + dy; if (xx < 0 || yy < 0 || xx >= W || yy >= H) continue;
                    const size_t j = (size_t)yy * W + xx;
                    if (!mask[j] || inst[j] || dIn[j] < 4.0 || !depthOk(j)) continue;
                    buf.push_back((double)dm.d[j]);
                }
            };
            gather(info.innerR);

            if (buf.empty() && info.innerR < kHandSilFallbackR) { gather(kHandSilFallbackR); if (!buf.empty()) ++info.handFallback[liftSide]; }
            if (buf.empty()) return false;
            const size_t h = buf.size() / 2;
            std::nth_element(buf.begin(), buf.begin() + h, buf.end());
            double med = buf[h];
            if (buf.size() % 2 == 0) { const double lo = *std::max_element(buf.begin(), buf.begin() + h); med = 0.5 * (lo + med); }
            cntSum += (long)buf.size(); cntMin = cntMin < 0 ? (long)buf.size() : std::min(cntMin, (long)buf.size()); cntMax = std::max(cntMax, (long)buf.size());
            const double z = a0 * med;
            X[0] = ((double)x + off - K.cx) / K.fx * z; X[1] = ((double)y + off - K.cy) / K.fy * z; X[2] = z;
            return true;
        };
        for (int sd = 0; sd < 2; ++sd) {
            liftSide = sd;
            const Band& bd = bands.band[sd ? B_SIL_L : B_SIL_R];
            if (!bd.present || bd.absent) continue;
            if (ex.sideOnly >= 0 && sd != ex.sideOnly) continue;
            std::vector<uint8_t> on((size_t)W * H, 0);
            auto put = [&](double x, double y) { const int px = (int)std::floor(x), py = (int)std::floor(y); if (px >= 0 && py >= 0 && px < W && py < H) on[(size_t)py * W + px] = 1; };
            for (const auto& l : bd.lines) {
                if (l.size() == 1) put(l[0][0], l[0][1]);
                for (size_t j = 1; j < l.size(); ++j) {
                    const double x0 = l[j - 1][0], y0 = l[j - 1][1], x1 = l[j][0], y1 = l[j][1];
                    const int ns = std::max(1, (int)std::ceil(std::max(std::fabs(x1 - x0), std::fabs(y1 - y0)) / 0.25));
                    for (int s = 0; s <= ns; ++s) { const double tt = (double)s / ns; put(x0 + tt * (x1 - x0), y0 + tt * (y1 - y0)); }
                }
            }
            for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
                const size_t i = (size_t)y * W + x;
                if (!on[i]) continue;
                ++info.handPx[sd];
                double X[3];
                if (!lift(x, y, X)) { ++info.handNoDepth[sd]; ++info.noDepth; info.exclPx.push_back((int)i); info.exclCls.push_back(4); continue; }
                spec.pts.insert(spec.pts.end(), X, X + 3);
                info.px.push_back((int)i); info.side.push_back((uint8_t)sd); ++info.handPts[sd];
            }
        }
        spec.ptSide = info.side;
    }
    if (!hand)
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        const size_t i = (size_t)y * W + x;
        if (!filled[i]) continue;
        bool cont = (x == 0 || y == 0 || x == W - 1 || y == H - 1);
        for (int dy = -1; dy <= 1 && !cont; ++dy) for (int dx = -1; dx <= 1 && !cont; ++dx) { const int xx = x + dx, yy = y + dy; if (!filled[(size_t)yy * W + xx]) cont = true; }
        if (!cont) continue;
        ++info.contourPx;
        const bool border = x <= 3 || y <= 3 || x >= W - 4 || y >= H - 4 || dOut[i] <= 9.0;
        if (border) { ++info.nBorder; info.exclPx.push_back((int)i); info.exclCls.push_back(1); continue; }
        if (dInst[i] <= 100.0) { ++info.nInst; info.exclPx.push_back((int)i); info.exclCls.push_back(2); continue; }
        if (dRim[i] <= 28.0 * 28.0) { ++info.nRim; info.exclPx.push_back((int)i); info.exclCls.push_back(3); continue; }
        ++info.nTrue;
        double X[3];
        if (info.innerR == 0) {
            const int ci = pix2cloud[i];
            if (ci < 0) { ++info.noDepth; info.exclPx.push_back((int)i); info.exclCls.push_back(4); continue; }
            for (int k = 0; k < 3; ++k) X[k] = cloudXyz[(size_t)ci * 3 + k];
            if (depthOk(i)) {
                const double z = a0 * (double)dm.d[i];
                const double F[3] = {((double)x + off - K.cx) / K.fx * z, ((double)y + off - K.cy) / K.fy * z, z};
                for (int k = 0; k < 3; ++k) pxChk = std::max(pxChk, std::fabs(F[k] - X[k]));
                ++nChk;
            }
        } else {
            const int R = info.innerR; buf.clear();
            for (int dy = -R; dy <= R; ++dy) for (int dx = -R; dx <= R; ++dx) {
                if (dx * dx + dy * dy > R * R) continue;
                const int xx = x + dx, yy = y + dy; if (xx < 0 || yy < 0 || xx >= W || yy >= H) continue;
                const size_t j = (size_t)yy * W + xx;
                if (!mask[j] || inst[j] || dIn[j] < 4.0 || !depthOk(j)) continue;
                buf.push_back((double)dm.d[j]);
            }
            if (buf.empty()) { ++info.noDepth; info.exclPx.push_back((int)i); info.exclCls.push_back(4); continue; }
            const size_t h = buf.size() / 2;
            std::nth_element(buf.begin(), buf.begin() + h, buf.end());
            double med = buf[h];
            if (buf.size() % 2 == 0) { const double lo = *std::max_element(buf.begin(), buf.begin() + h); med = 0.5 * (lo + med); }
            cntSum += (long)buf.size(); cntMin = cntMin < 0 ? (long)buf.size() : std::min(cntMin, (long)buf.size()); cntMax = std::max(cntMax, (long)buf.size());
            const double z = a0 * med;
            X[0] = ((double)x + off - K.cx) / K.fx * z; X[1] = ((double)y + off - K.cy) / K.fy * z; X[2] = z;
        }
        spec.pts.insert(spec.pts.end(), X, X + 3);
        info.px.push_back((int)i);
    }
    info.nPoints = (long)info.px.size();
    info.pixelCheckMaxMm = nChk ? pxChk : -1;
    if (info.innerR > 0 && info.nPoints) { info.innerMedianCountMin = cntMin; info.innerMedianCountMax = cntMax; info.innerMedianCountMean = (double)cntSum / info.nPoints; }
    if (info.nPoints == 0) return fail(hand ? "no hand-drawn sil_R / sil_L points (no line, or no depth)" : "no points on the true liver edge");

    const size_t nV = model.liver.nV();
    spec.V = model.liver.Vd; spec.F = model.liver.F; spec.vExcl.assign(nV, 0);
    std::vector<std::array<double, 6>> rs; std::vector<uint8_t> rside;
    for (int side = 0; side < 2; ++side) for (const auto& p : (side ? l3.rimL : l3.rimR)) {
        for (size_t k = 0; k < p.size(); ++k) {
            if (k + 1 == p.size() && p.size() > 1) break;
            const int a = p[k], b = k + 1 < p.size() ? p[k + 1] : p[k];
            if (a < 0 || b < 0 || (size_t)a >= nV || (size_t)b >= nV) continue;
            const double* A = &spec.V[(size_t)a * 3]; const double* B = &spec.V[(size_t)b * 3];
            rs.push_back({A[0], A[1], A[2], B[0], B[1], B[2]}); rside.push_back((uint8_t)side);
        }
    }
    for (size_t v = 0; v < nV; ++v) {
        const double* q = &spec.V[v * 3];
        for (size_t si = 0; si < rs.size(); ++si) { const double r = rside[si] ? ex.lMm : ex.rMm;
            if (segDist2(q, rs[si].data(), rs[si].data() + 3) <= r * r) { spec.vExcl[v] = 1; break; } }
    }
    spec.ex = ex;
    if (modelMode == "outline") {
        spec.outline = true;
        spec.cam.fx = K.fx; spec.cam.fy = K.fy; spec.cam.cx = K.cx; spec.cam.cy = K.cy; spec.cam.W = W; spec.cam.H = H; spec.cam.off = off;
        spec.rimSeg = rs; spec.rimSide = rside;
        spec.region = l3.region;
        if (ex.fov) {

            const std::vector<double>* dO = &dOut; std::vector<double> dOut2;
            info.fovRule = "dark<=12";
            if (ex.ord) {
                std::vector<double> cm; for (int cy0 : {0, H - 20}) for (int cx0 : {0, W - 20}) { double s0 = 0; for (int y = cy0; y < cy0 + 20; ++y) for (int x = cx0; x < cx0 + 20; ++x) { const size_t i = (size_t)y * W + x; s0 += ((int)fi.rgb[i * 4] + fi.rgb[i * 4 + 1] + fi.rgb[i * 4 + 2]) / 3.0; } cm.push_back(s0 / 400.0); }
                std::sort(cm.begin(), cm.end()); const double c0 = 0.5 * (cm[1] + cm[2]);
                std::vector<uint8_t> nearC((size_t)W * H);
                for (size_t i = 0; i < nearC.size(); ++i) { const double v = ((int)fi.rgb[i * 4] + fi.rgb[i * 4 + 1] + fi.rgb[i * 4 + 2]) / 3.0; nearC[i] = std::fabs(v - c0) <= 6.0 ? 1 : 0; }
                std::vector<uint8_t> out2 = borderConnected(nearC, W, H);
                out2 = morphCross(morphCross(out2, W, H, true), W, H, true);
                out2 = morphCross(morphCross(out2, W, H, false), W, H, false);
                dOut2 = edt2(out2, W, H); dO = &dOut2;
                info.fovRule = fmt("corner %.1f +-6", c0);
            }
            spec.fovOk.assign((size_t)W * H, 0);
            for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) { const size_t i = (size_t)y * W + x;
                spec.fovOk[i] = (x <= 3 || y <= 3 || x >= W - 4 || y >= H - 4 || (*dO)[i] <= 9.0) ? 0 : 1; }
            long nOk = 0; for (uint8_t b : spec.fovOk) nOk += b; info.fovOkPx = nOk;
        }
        if (ex.d2) {
            std::vector<double> zs; for (size_t i = 2; i < spec.pts.size(); i += 3) zs.push_back(spec.pts[i]);
            const size_t h = zs.size() / 2; std::nth_element(zs.begin(), zs.begin() + h, zs.end());
            spec.zRef = ex.zRef > 0 ? ex.zRef : zs[h]; info.zRef = spec.zRef;
        }
        if (ex.ord && hand) for (int sd = 0; sd < 2; ++sd) {
            const Band& bd = bands.band[sd ? B_SIL_L : B_SIL_R];
            if (!bd.present || bd.absent) continue;
            if (ex.sideOnly >= 0 && sd != ex.sideOnly) continue;
            for (const auto& l : bd.lines) { std::vector<double> st; for (const auto& q : l) { st.push_back(q[0]); st.push_back(q[1]); } spec.handStrokes[(size_t)sd].push_back(std::move(st)); }
        }
    }
    auto t = std::make_shared<cmdr::sil3d::Sil3dTerm>(spec);
    if (!t->ok()) return fail("Sil3dTerm: " + t->error());
    return t;
}

std::string sil3dBuildText(const cmdr::sil3d::Sil3dTerm& t, const Sil3dBuild& b)
{
    std::string comp;
    for (size_t k = 0; k < b.componentAreas.size() && k < 6; ++k) comp += fmt("%s%ld", k ? "," : "", b.componentAreas[k]);
    if (b.componentAreas.size() > 6) comp += ",...";
    std::string s = fmt("3D silhouette term: depth %s  mask components %d (areas px: %s; islands below %ld px removed: %d, %ld px)%s  outer contour %ld px = true edge %ld / image or view border (3 px) %ld / instrument (10 px) %ld / near a hand-drawn RIM (28 px) %ld;  dropped without depth %ld -> input points %ld",
                        b.depthMode.c_str(), b.maskComponents, comp.c_str(), cm::kMinComponentPx, b.islandsRemoved, b.islandPxRemoved,
                        b.instMissing ? "  [warning] no instrument_gt.png -> continued without instruments" : "", b.contourPx, b.nTrue, b.nBorder, b.nInst, b.nRim, b.noDepth, b.nPoints);
    if (b.hand)
        s = fmt("3D silhouette term: depth %s  input = hand-drawn sil_R / sil_L (per side: R points match only the R outline, L points only the L outline)  sil_R %ld px -> %ld points (no depth %ld, found by widening to radius %d px %ld)  sil_L %ld px -> %ld points (no depth %ld, found by widening %ld)  -> input points %ld%s",
                b.depthMode.c_str(), b.handPx[0], b.handPts[0], b.handNoDepth[0], kHandSilFallbackR, b.handFallback[0], b.handPx[1], b.handPts[1], b.handNoDepth[1], b.handFallback[1], b.nPoints,
                b.instMissing ? "  [warning] no instrument_gt.png -> continued without instruments" : "");
    if (b.innerR > 0) s += fmt("  (pixels used for the median: mean %.1f, min %ld, max %ld)", b.innerMedianCountMean, b.innerMedianCountMin, b.innerMedianCountMax);
    if (b.ex.fov) s += fmt("  outline segments with an end outside the view or at its border (3 px from the image border and from the dark surround [%s]) are not used (usable pixels %ld)", b.fovRule.c_str(), b.fovOkPx);
    if (b.ex.ord) s += fmt("  line-to-line matching: hand-drawn sil strokes resampled every %g px (R %ld / L %ld), matched one to one with the outline chains keeping the order (unmatched points %g px)",
                           b.ex.ordStepPx, t.orderHandCount(0), t.orderHandCount(1), b.ex.ordTauPx);
    if (b.ex.d2) s += fmt("  distances in the image: points and segments mapped to (X/Z, Y/Z) x zRef (zRef = median Z of the input points, %.3f mm) (the DA3 depth is not used)", b.zRef);
    else s += fmt("  (cloud points used; max difference from a0*d*ray %.3g mm)", b.pixelCheckMaxMm);
    if (t.outlineMode()) {
        const cmdr::sil3d::OutlineModel* om = t.outlineModel();
        s += fmt("  |  model: visible outline (--sil3d-model outline): the outer boundary (4-neighbourhood, image border excluded) of a CPU z-buffer %dx%d (one sample per pixel, u = x + %.1f), "
                 "checked visible with the AAA ray cast (BVH %zu nodes, tol = 1e-3 x diag %.2f mm); points within %g mm of rim_paths R / %g mm of L (%zu segments) are removed, then the points of the %szones (labels_region); polylines are split at 3D gaps above %.0f mm. "
                 "vertices near the RIM %ld (for display). Not on the GPU",
                 om->cam.W, om->cam.H, om->cam.off, om->bvh.nodes.size(), (double)om->diag, om->ex.rMm, om->ex.lMm, om->rimSeg.size(),
                 om->ex.back ? "posterior right, posterior middle, posterior left and caudate (2..5) " : "[posterior and caudate zones kept] ", cmdr::sil3d::kOutlineGapMm, t.verticesExcluded());
    } else
    s += fmt("  |  model: manifold edges %d (orientation mismatches %d, non-manifold %d)  vertices near the RIM (within %g mm of rim_paths R / %g mm of L) %ld -> candidate contour edges %d  (no visibility test)",
             t.edgesManifold(), t.edgesSameOrient(), t.edgesNonManifold(), b.ex.rMm, b.ex.lMm, t.verticesExcluded(), t.edgesCandidate());
    return s;
}

}

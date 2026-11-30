#include "Sil3dOutline.h"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <omp.h>

namespace cmdr {
namespace sil3d {

namespace {
inline double segD2(const double* q, const double* a, const double* b)
{
    const double ab[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, aq[3] = {q[0] - a[0], q[1] - a[1], q[2] - a[2]};
    const double L2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    double t = L2 > 0 ? (ab[0] * aq[0] + ab[1] * aq[1] + ab[2] * aq[2]) / L2 : 0.0; t = std::max(0.0, std::min(1.0, t));
    double s = 0; for (int k = 0; k < 3; ++k) { const double e = a[k] + t * ab[k] - q[k]; s += e * e; } return s;
}
struct OlScratch {
    std::vector<double> u, v, z, qx, qy;
    struct ClipTri { double u[3], v[3], iz[3]; };
    std::vector<ClipTri> clip; std::vector<int> clipStart;
    std::vector<uint8_t> clipped;
    std::vector<uint8_t> okv;
    std::vector<double> zinv;
    std::vector<int> tri;
    std::vector<uint8_t> outer;
    std::vector<int> stack, bvhStack, pixIdx, deg;
    std::vector<int> visited;
};
OlScratch& olScratch() { thread_local OlScratch s; return s; }

const int kDX[8] = {1, 0, -1, 0, 1, -1, -1, 1};
const int kDY[8] = {0, 1, 0, -1, 1, 1, -1, -1};
}

std::string OutlineExcl::tag() const
{
    char b[96];
    if (legacy()) std::snprintf(b, sizeof b, "rx%g", rMm); else std::snprintf(b, sizeof b, "rxR%g_L%g", rMm, lMm);
    return std::string(b) + (back ? "_back" : "") + (hand ? "_hand" : "") + (fov ? "_fov" : "") + (d2 ? "_2d" : "") + (ord ? "_ord" : "");
}
std::string OutlineExcl::text() const
{
    char b[160];
    std::snprintf(b, sizeof b, "RIM exclusion R %g mm / L %g mm, back faces and caudate lobe %s", rMm, lMm, back ? "excluded" : "kept");
    return std::string(b) + (hand ? ", input = hand-drawn sil_R / sil_L (per side)" : ", input = mask outline")
           + (fov ? ", outline outside the view and at the border excluded" : "") + (d2 ? ", distance in the image (no depth)" : "") + (ord ? ", line-to-line matching" : "");
}

void OutlineModel::init(const std::vector<double>& V_, const std::vector<uint32_t>& F_, const OutlineCam& cam_,
                        const std::vector<std::array<double, 6>>& rimSeg_, const std::vector<uint8_t>& rimSide_, const std::vector<uint8_t>& vExcl_,
                        const std::vector<uint8_t>& region_, const OutlineExcl& ex_)
{
    V = V_; F = F_; cam = cam_; rimSeg = rimSeg_; rimSide = rimSide_; vExcl = vExcl_; region = region_; ex = ex_;
    ok = false; err.clear();
    const size_t nV = V.size() / 3, nF = F.size() / 3;
    if (nV == 0 || nF == 0) { err = "no mesh"; return; }
    if (rimSide.size() != rimSeg.size()) { err = "rim_paths: the R and L segment counts differ"; return; }
    if (ex.back && region.size() != nV) { err = "labels_region size differs from the vertex count"; return; }
    if (cam.W <= 0 || cam.H <= 0 || !(cam.fx > 0) || !(cam.fy > 0)) { err = "no K / image size"; return; }
    Vf.resize(V.size()); for (size_t i = 0; i < V.size(); ++i) Vf[i] = (float)V[i];
    bvh.build(Vf, F);
    {
        glm::vec3 mn(FLT_MAX), mx(-FLT_MAX);
        for (size_t i = 0; i < nV; ++i) { const glm::vec3 p(Vf[i * 3], Vf[i * 3 + 1], Vf[i * 3 + 2]); mn = glm::min(mn, p); mx = glm::max(mx, p); }
        diag = glm::length(mx - mn);
    }
    triRimStart.assign(nF + 1, 0); triRimList.clear();
    for (size_t f = 0; f < nF; ++f) {
        triRimStart[f] = (int)triRimList.size();
        const double* a = &V[(size_t)F[f * 3] * 3]; const double* b = &V[(size_t)F[f * 3 + 1] * 3]; const double* c = &V[(size_t)F[f * 3 + 2] * 3];
        const double cc[3] = {(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0};
        double r2 = 0; for (const double* p : {a, b, c}) { double d = 0; for (int k = 0; k < 3; ++k) d += (p[k] - cc[k]) * (p[k] - cc[k]); r2 = std::max(r2, d); }
        for (size_t s = 0; s < rimSeg.size(); ++s) {
            const double lim = segMm(s) + std::sqrt(r2) + 1e-6;
            if (segD2(cc, rimSeg[s].data(), rimSeg[s].data() + 3) <= lim * lim) triRimList.push_back((int)s);
        }
    }
    triRimStart[nF] = (int)triRimList.size();
    ok = true;
}

bool OutlineModel::nearRim(int tri, const double X[3]) const
{
    if (tri < 0 || (size_t)tri + 1 >= triRimStart.size()) return false;
    for (int k = triRimStart[(size_t)tri]; k < triRimStart[(size_t)tri + 1]; ++k) {
        const size_t si = (size_t)triRimList[(size_t)k];
        const auto& s = rimSeg[si]; const double r = segMm(si);
        if (segD2(X, s.data(), s.data() + 3) <= r * r) return true;
    }
    return false;
}

uint8_t OutlineModel::regionOf(int tri, const double X[3]) const
{
    int best = -1; double bd = 0;
    for (int k = 0; k < 3; ++k) {
        const int v = (int)F[(size_t)tri * 3 + k];
        const double* p = &V[(size_t)v * 3];
        const double d = (p[0] - X[0]) * (p[0] - X[0]) + (p[1] - X[1]) * (p[1] - X[1]) + (p[2] - X[2]) * (p[2] - X[2]);
        if (best < 0 || d < bd || (d == bd && v < best)) { best = v; bd = d; }
    }
    return region[(size_t)best];
}

bool extractOutline(const OutlineModel& m, const double A[3][3], const double t[3], const double c[3], OutlineResult& out, bool detail)
{
    out.ok = false; out.st = OutlineStats(); out.pts.clear(); out.polylines.clear(); out.rimPolylines.clear(); out.backPolylines.clear(); out.seg.clear(); out.segPoly.clear(); out.segSide.clear();
    out.zbTri.clear(); out.zbW = out.zbH = 0; out.vUsed.clear(); out.vRimExcl.clear(); out.vBackExcl.clear(); out.sampleN = out.sampleAgree = 0;
    if (!m.ok) return false;
    OlScratch& S = olScratch();
    const OutlineCam& K = m.cam;
    const int W = K.W, H = K.H; const double off = K.off;
    const size_t nV = m.V.size() / 3, nF = m.F.size() / 3;

    S.u.resize(nV); S.v.resize(nV); S.z.resize(nV); S.okv.resize(nV); S.qx.resize(nV); S.qy.resize(nV);
    for (size_t i = 0; i < nV; ++i) {
        const double* p = &m.V[i * 3];
        double q[3]; for (int r = 0; r < 3; ++r) q[r] = A[r][0] * p[0] + A[r][1] * p[1] + A[r][2] * p[2] + t[r];
        S.z[i] = q[2]; S.qx[i] = q[0]; S.qy[i] = q[1];
        if (q[2] > 1e-6) { S.u[i] = K.fx * q[0] / q[2] + K.cx; S.v[i] = K.fy * q[1] / q[2] + K.cy; S.okv[i] = 1; }
        else { S.u[i] = S.v[i] = 0; S.okv[i] = 0; }
    }

    auto pixRange = [&](double lo, double hi, int n, int& a, int& b) {
        const double fa = std::max(lo - off, -1.0), fb = std::min(hi - off, (double)n);
        a = (int)std::ceil(fa); b = (int)std::floor(fb); a = std::max(a, 0); b = std::min(b, n - 1);
    };

    S.clipped.assign(nF, 0); S.clip.clear(); S.clipStart.assign(nF + 1, 0);
    const double zN = kOutlineNearMm;
    for (size_t f = 0; f < nF; ++f) {
        S.clipStart[f] = (int)S.clip.size();
        const uint32_t iv[3] = {m.F[f * 3], m.F[f * 3 + 1], m.F[f * 3 + 2]};
        const bool in0 = S.z[iv[0]] >= zN, in1 = S.z[iv[1]] >= zN, in2 = S.z[iv[2]] >= zN;
        if (in0 && in1 && in2) continue;
        S.clipped[f] = 1;
        if (!in0 && !in1 && !in2) { ++out.st.trisSkippedBehind; continue; }
        ++out.st.trisClipped;
        double poly[4][3]; int np = 0;
        for (int k = 0; k < 3; ++k) {
            const uint32_t a = iv[k], b = iv[(k + 1) % 3];
            const double pa[3] = {S.qx[a], S.qy[a], S.z[a]}, pb[3] = {S.qx[b], S.qy[b], S.z[b]};
            const bool ia = pa[2] >= zN, ib = pb[2] >= zN;
            if (ia) { for (int r = 0; r < 3; ++r) poly[np][r] = pa[r]; ++np; }
            if (ia != ib) { const double s0 = (zN - pa[2]) / (pb[2] - pa[2]); for (int r = 0; r < 3; ++r) poly[np][r] = pa[r] + s0 * (pb[r] - pa[r]); poly[np][2] = zN; ++np; }
        }
        for (int k = 1; k + 1 < np; ++k) {
            OlScratch::ClipTri ct;
            const int id[3] = {0, k, k + 1};
            for (int j = 0; j < 3; ++j) { const double* q = poly[id[j]]; ct.u[j] = K.fx * q[0] / q[2] + K.cx; ct.v[j] = K.fy * q[1] / q[2] + K.cy; ct.iz[j] = 1.0 / q[2]; }
            S.clip.push_back(ct);
        }
    }
    S.clipStart[nF] = (int)S.clip.size();
    int bx0 = W, by0 = H, bx1 = -1, by1 = -1;
    auto growBox = [&](const double* uu, const double* vv) {
        int x0, x1, y0, y1;
        pixRange(std::min(uu[0], std::min(uu[1], uu[2])), std::max(uu[0], std::max(uu[1], uu[2])), W, x0, x1);
        pixRange(std::min(vv[0], std::min(vv[1], vv[2])), std::max(vv[0], std::max(vv[1], vv[2])), H, y0, y1);
        if (x0 > x1 || y0 > y1) return;
        bx0 = std::min(bx0, x0); bx1 = std::max(bx1, x1); by0 = std::min(by0, y0); by1 = std::max(by1, y1);
    };
    for (size_t f = 0; f < nF; ++f) {
        if (S.clipped[f]) { for (int k = S.clipStart[f]; k < S.clipStart[f + 1]; ++k) growBox(S.clip[(size_t)k].u, S.clip[(size_t)k].v); continue; }
        const uint32_t i0 = m.F[f * 3], i1 = m.F[f * 3 + 1], i2 = m.F[f * 3 + 2];
        const double uu[3] = {S.u[i0], S.u[i1], S.u[i2]}, vv[3] = {S.v[i0], S.v[i1], S.v[i2]};
        growBox(uu, vv);
    }
    out.st.bx0 = bx0; out.st.by0 = by0; out.st.bx1 = bx1; out.st.by1 = by1;
    if (bx0 > bx1 || by0 > by1) return false;

    const int BW = bx1 - bx0 + 3, BH = by1 - by0 + 3; const size_t BN = (size_t)BW * BH;
    S.zinv.assign(BN, 0.0); S.tri.assign(BN, -1);
    auto bi = [&](int x, int y) { return (size_t)(y - by0 + 1) * BW + (size_t)(x - bx0 + 1); };

    auto raster = [&](size_t f, double u0, double u1, double u2, double v0, double v1, double v2, double iz0, double iz1, double iz2) {
        const double area = (u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0);
        if (area == 0.0) return;
        int x0, x1, y0, y1;
        pixRange(std::min(u0, std::min(u1, u2)), std::max(u0, std::max(u1, u2)), W, x0, x1);
        pixRange(std::min(v0, std::min(v1, v2)), std::max(v0, std::max(v1, v2)), H, y0, y1);
        if (x0 > x1 || y0 > y1) return;
        const double sg = area > 0 ? 1.0 : -1.0, ia = 1.0 / area;
        for (int y = y0; y <= y1; ++y) {
            const double sy = y + off;
            for (int x = x0; x <= x1; ++x) {
                const double sx = x + off;
                const double w0 = (u1 - sx) * (v2 - sy) - (u2 - sx) * (v1 - sy);
                const double w1 = (u2 - sx) * (v0 - sy) - (u0 - sx) * (v2 - sy);
                const double w2 = (u0 - sx) * (v1 - sy) - (u1 - sx) * (v0 - sy);
                if (w0 * sg < 0 || w1 * sg < 0 || w2 * sg < 0) continue;
                const double iz = (w0 * iz0 + w1 * iz1 + w2 * iz2) * ia;
                const size_t k = bi(x, y);
                if (iz > S.zinv[k]) { S.zinv[k] = iz; S.tri[k] = (int)f; }
            }
        }
    };
    for (size_t f = 0; f < nF; ++f) {
        if (S.clipped[f]) {
            for (int k = S.clipStart[f]; k < S.clipStart[f + 1]; ++k) { const auto& c3 = S.clip[(size_t)k]; raster(f, c3.u[0], c3.u[1], c3.u[2], c3.v[0], c3.v[1], c3.v[2], c3.iz[0], c3.iz[1], c3.iz[2]); }
            continue;
        }
        const uint32_t i0 = m.F[f * 3], i1 = m.F[f * 3 + 1], i2 = m.F[f * 3 + 2];
        raster(f, S.u[i0], S.u[i1], S.u[i2], S.v[i0], S.v[i1], S.v[i2], 1.0 / S.z[i0], 1.0 / S.z[i1], 1.0 / S.z[i2]);
    }

    S.outer.assign(BN, 0); S.stack.clear();
    auto pushO = [&](size_t k) { if (S.tri[k] < 0 && !S.outer[k]) { S.outer[k] = 1; S.stack.push_back((int)k); } };
    for (int x = 0; x < BW; ++x) { pushO((size_t)x); pushO((size_t)(BH - 1) * BW + x); }
    for (int y = 0; y < BH; ++y) { pushO((size_t)y * BW); pushO((size_t)y * BW + BW - 1); }
    while (!S.stack.empty()) {
        const size_t k = (size_t)S.stack.back(); S.stack.pop_back();
        const int x = (int)(k % BW), y = (int)(k / BW);
        if (x > 0) pushO(k - 1); if (x + 1 < BW) pushO(k + 1); if (y > 0) pushO(k - BW); if (y + 1 < BH) pushO(k + BW);
    }

    const glm::vec3 cam((float)c[0], (float)c[1], (float)c[2]);
    auto pointOf = [&](int x, int y, int f, OutlinePoint& P) {
        const uint32_t i0 = m.F[(size_t)f * 3], i1 = m.F[(size_t)f * 3 + 1], i2 = m.F[(size_t)f * 3 + 2];
        const double sx = x + off, sy = y + off;
        const uint32_t iv[3] = {i0, i1, i2};
        P.px = x; P.py = y; P.tri = f;
        if (S.clipped[(size_t)f]) {
            const double d[3] = {(sx - K.cx) / K.fx, (sy - K.cy) / K.fy, 1.0};
            const double q0[3] = {S.qx[i0], S.qy[i0], S.z[i0]}, q1[3] = {S.qx[i1], S.qy[i1], S.z[i1]}, q2[3] = {S.qx[i2], S.qy[i2], S.z[i2]};
            const double e1[3] = {q1[0] - q0[0], q1[1] - q0[1], q1[2] - q0[2]}, e2[3] = {q2[0] - q0[0], q2[1] - q0[1], q2[2] - q0[2]};
            const double pv[3] = {d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]};
            const double det = e1[0] * pv[0] + e1[1] * pv[1] + e1[2] * pv[2];
            const double tv[3] = {-q0[0], -q0[1], -q0[2]};
            const double qv[3] = {tv[1] * e1[2] - tv[2] * e1[1], tv[2] * e1[0] - tv[0] * e1[2], tv[0] * e1[1] - tv[1] * e1[0]};
            const double b1 = det != 0 ? (tv[0] * pv[0] + tv[1] * pv[1] + tv[2] * pv[2]) / det : 1.0 / 3;
            const double b2 = det != 0 ? (d[0] * qv[0] + d[1] * qv[1] + d[2] * qv[2]) / det : 1.0 / 3;
            P.b[0] = 1.0 - b1 - b2; P.b[1] = b1; P.b[2] = b2;
        } else {
            const double u0 = S.u[i0], u1 = S.u[i1], u2 = S.u[i2], v0 = S.v[i0], v1 = S.v[i1], v2 = S.v[i2];
            const double w[3] = {(u1 - sx) * (v2 - sy) - (u2 - sx) * (v1 - sy), (u2 - sx) * (v0 - sy) - (u0 - sx) * (v2 - sy), (u0 - sx) * (v1 - sy) - (u1 - sx) * (v0 - sy)};
            const double cz[3] = {w[0] / S.z[i0], w[1] / S.z[i1], w[2] / S.z[i2]};
            const double sum = cz[0] + cz[1] + cz[2];
            for (int k = 0; k < 3; ++k) P.b[k] = cz[k] / sum;
        }
        for (int r = 0; r < 3; ++r) P.X[r] = P.b[0] * m.V[(size_t)iv[0] * 3 + r] + P.b[1] * m.V[(size_t)iv[1] * 3 + r] + P.b[2] * m.V[(size_t)iv[2] * 3 + r];
    };
    S.pixIdx.assign(BN, -1);
    for (int y = by0; y <= by1; ++y) for (int x = bx0; x <= bx1; ++x) {
        const size_t k = bi(x, y);
        const int f = S.tri[k]; if (f < 0) continue;
        ++out.st.liverPx;
        bool outerN = false, holeN = false;
        for (int d = 0; d < 4; ++d) { const size_t j = (size_t)((long long)k + kDX[d] + (long long)kDY[d] * BW); if (S.tri[j] < 0) { if (S.outer[j]) outerN = true; else holeN = true; } }
        if (holeN && !outerN) ++out.st.holeBoundaryPx;
        if (!outerN) continue;
        ++out.st.outerPx;
        if (x == 0 || y == 0 || x == W - 1 || y == H - 1) { ++out.st.borderDropped; continue; }
        OutlinePoint P; pointOf(x, y, f, P);
        const glm::vec3 pf((float)P.X[0], (float)P.X[1], (float)P.X[2]);
        const bool vis = aaa::raycastPointVisible(m.bvh, cam, pf, m.diag, S.bvhStack, &P.tHit, &P.dist, &P.hitTri);
        if (!vis) { P.status = OL_HIDDEN; ++out.st.rayHidden; }
        else {
            if (P.hitTri != f) ++out.st.rayOtherTri;
            if (m.nearRim(f, P.X)) { P.status = OL_RIM; ++out.st.rimExcluded; }
            else if (m.ex.back && isBackRegion(m.regionOf(f, P.X))) { P.status = OL_BACK; ++out.st.backExcluded; }
            else { P.status = OL_KEPT; ++out.st.kept; if (m.ex.hand) P.side = sideOfRegion(m.regionOf(f, P.X)); }
        }
        if (!detail && P.status != OL_KEPT) continue;
        S.pixIdx[k] = (int)out.pts.size();
        out.pts.push_back(P);
    }

    auto chain = [&](uint8_t want, std::vector<std::vector<int>>& polys) {
        const size_t n = out.pts.size();
        S.deg.assign(n, 0); S.visited.assign(n, 0);
        auto nb = [&](int i, int d) -> int {
            const OutlinePoint& p = out.pts[(size_t)i];
            const int xx = p.px + kDX[d], yy = p.py + kDY[d];
            if (xx < bx0 || yy < by0 || xx > bx1 || yy > by1) return -1;
            const int j = S.pixIdx[bi(xx, yy)];
            return (j >= 0 && out.pts[(size_t)j].status == want) ? j : -1;
        };
        for (size_t i = 0; i < n; ++i) { if (out.pts[i].status != want) continue; for (int d = 0; d < 8; ++d) if (nb((int)i, d) >= 0) ++S.deg[i]; }
        std::vector<int> poly; int walkNo = 0;
        auto walk = [&](int s) {
            const int wid = ++walkNo;
            poly.clear(); poly.push_back(s); S.visited[(size_t)s] = wid;
            int cur = s;
            for (;;) {
                int nx = -1;
                for (int d = 0; d < 8 && nx < 0; ++d) { const int j = nb(cur, d); if (j >= 0 && !S.visited[(size_t)j]) nx = j; }
                if (nx < 0) break;
                S.visited[(size_t)nx] = wid; poly.push_back(nx); cur = nx;
            }

            auto nearG = [&](int i, int j) { const double* p = out.pts[(size_t)i].X; const double* q = out.pts[(size_t)j].X;
                return (p[0] - q[0]) * (p[0] - q[0]) + (p[1] - q[1]) * (p[1] - q[1]) + (p[2] - q[2]) * (p[2] - q[2]) <= kOutlineGapMm * kOutlineGapMm; };

            {
                int j0 = -1;
                for (int d = 0; d < 8 && j0 < 0; ++d) { const int j = nb(s, d); if (j >= 0 && S.visited[(size_t)j] && S.visited[(size_t)j] != wid && nearG(s, j)) j0 = j; }
                if (j0 >= 0) { poly.insert(poly.begin(), j0); ++out.st.joins; }
            }

            {
                const size_t L = poly.size(); const int last = poly[L - 1];
                const int prev = L >= 2 ? poly[L - 2] : -1;
                int j1 = -1; bool closing = false;
                if (L >= 3) for (int d = 0; d < 8 && j1 < 0; ++d) { if (nb(last, d) == poly[0] && nearG(last, poly[0])) { j1 = poly[0]; closing = true; } }
                for (int d = 0; d < 8 && j1 < 0; ++d) {
                    const int j = nb(last, d);
                    if (j >= 0 && j != prev && S.visited[(size_t)j] && S.visited[(size_t)j] != wid && !(L < 3 && j == poly[0]) && nearG(last, j)) j1 = j;
                }
                if (j1 >= 0) { poly.push_back(j1); ++out.st.joins; if (closing) ++out.st.closures; }
            }
            if (poly.size() == 1) ++out.st.singles;

            size_t a = 0;
            for (size_t k = 1; k <= poly.size(); ++k) {
                bool cut = k == poly.size();
                if (!cut) {
                    const double* p = out.pts[(size_t)poly[k - 1]].X; const double* q = out.pts[(size_t)poly[k]].X;
                    const double d2 = (p[0] - q[0]) * (p[0] - q[0]) + (p[1] - q[1]) * (p[1] - q[1]) + (p[2] - q[2]) * (p[2] - q[2]);
                    if (d2 > kOutlineGapMm * kOutlineGapMm) { cut = true; ++out.st.gapBreaks; }
                }
                if (cut) { polys.emplace_back(poly.begin() + (long)a, poly.begin() + (long)k); a = k; }
            }
        };
        for (int pass = 0; pass < 2; ++pass)
            for (size_t i = 0; i < n; ++i) {
                if (out.pts[i].status != want || S.visited[i]) continue;
                if (pass == 0 && S.deg[i] > 1) continue;
                walk((int)i);
            }
    };
    chain(OL_KEPT, out.polylines);
    if (detail) chain(OL_RIM, out.rimPolylines);
    if (detail && m.ex.back) chain(OL_BACK, out.backPolylines);
    out.st.polylines = (int)out.polylines.size(); out.st.rimPolylines = (int)out.rimPolylines.size(); out.st.backPolylines = (int)out.backPolylines.size();

    auto poseP = [&](const double* X, double* q) { for (int r = 0; r < 3; ++r) q[r] = A[r][0] * X[0] + A[r][1] * X[1] + A[r][2] * X[2] + t[r]; };
    for (size_t pi = 0; pi < out.polylines.size(); ++pi) {
        const auto& pl = out.polylines[pi];
        if (pl.size() == 1) { double q[3]; poseP(out.pts[(size_t)pl[0]].X, q); out.seg.insert(out.seg.end(), {q[0], q[1], q[2], q[0], q[1], q[2]}); out.segPoly.push_back((int)pi);
                              if (m.ex.hand) out.segSide.push_back(out.pts[(size_t)pl[0]].side); continue; }
        for (size_t k = 1; k < pl.size(); ++k) {
            double q0[3], q1[3]; poseP(out.pts[(size_t)pl[k - 1]].X, q0); poseP(out.pts[(size_t)pl[k]].X, q1);
            out.seg.insert(out.seg.end(), {q0[0], q0[1], q0[2], q1[0], q1[1], q1[2]}); out.segPoly.push_back((int)pi);
            if (m.ex.hand) out.segSide.push_back(out.pts[(size_t)pl[k - 1]].side);
        }
    }
    out.st.segments = (int)(out.seg.size() / 6);
    out.ok = out.st.kept > 0;
    if (!detail) return out.ok;

    out.zbX0 = bx0; out.zbY0 = by0; out.zbW = bx1 - bx0 + 1; out.zbH = by1 - by0 + 1;
    out.zbTri.assign((size_t)out.zbW * out.zbH, -1);
    for (int y = by0; y <= by1; ++y) for (int x = bx0; x <= bx1; ++x) out.zbTri[(size_t)(y - by0) * out.zbW + (x - bx0)] = S.tri[bi(x, y)];
    out.vUsed.assign(nV, 0); out.vRimExcl.assign(nV, 0); out.vUsedHidden.assign(nV, 0); out.vBackExcl.assign(nV, 0);
    for (const auto& P : out.pts) {
        if (P.status == OL_HIDDEN) continue;
        for (int k = 0; k < 3; ++k) {
            const uint32_t v = m.F[(size_t)P.tri * 3 + k];

            const bool ex = P.status == OL_RIM || (v < m.vExcl.size() && m.vExcl[v]);
            if (ex) { out.vRimExcl[v] = 1; continue; }
            if (P.status == OL_BACK || (m.ex.back && isBackRegion(m.region[v]))) { out.vBackExcl[v] = 1; continue; }
            out.vUsed[v] = 1;
        }
    }

    for (size_t v = 0; v < nV; ++v) {
        if (out.vUsed[v] && out.vRimExcl[v]) { out.vRimExcl[v] = 0; ++out.st.vOverlap; }
        if (out.vUsed[v]) {
            ++out.st.vUsed;
            const glm::vec3 pv(m.Vf[v * 3], m.Vf[v * 3 + 1], m.Vf[v * 3 + 2]);
            if (!aaa::raycastPointVisible(m.bvh, cam, pv, m.diag, S.bvhStack)) { out.vUsedHidden[v] = 1; ++out.st.vUsedHidden; }
        }
        if (out.vRimExcl[v]) ++out.st.vRimExcl;
        if (out.vBackExcl[v] && (out.vUsed[v] || out.vRimExcl[v])) out.vBackExcl[v] = 0;
        if (out.vBackExcl[v]) ++out.st.vBackExcl;
    }
    {
        std::vector<std::array<int, 3>> smp;
        for (int y = by0; y <= by1; ++y) for (int x = bx0; x <= bx1; ++x) if ((x % 4) == 0 && (y % 4) == 0 && S.tri[bi(x, y)] >= 0) smp.push_back({x, y, S.tri[bi(x, y)]});
        long agree = 0;
        #pragma omp parallel
        {
            std::vector<int> st; st.reserve(64);
            #pragma omp for reduction(+:agree) schedule(static)
            for (long i = 0; i < (long)smp.size(); ++i) {
                OutlinePoint P; pointOf(smp[(size_t)i][0], smp[(size_t)i][1], smp[(size_t)i][2], P);
                if (aaa::raycastPointVisible(m.bvh, cam, glm::vec3((float)P.X[0], (float)P.X[1], (float)P.X[2]), m.diag, st)) ++agree;
            }
        }
        out.sampleN = (long)smp.size(); out.sampleAgree = agree;
    }
    return out.ok;
}

}
}

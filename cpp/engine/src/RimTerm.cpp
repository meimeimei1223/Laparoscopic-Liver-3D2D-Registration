#include "engine/RimTerm.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace cmdr {
namespace rim {

void edtSquared(const std::vector<uint8_t>& src, int W, int H, std::vector<double>& out)
{
    const double INF = 1e18;
    std::vector<double> g(src.size()), t(src.size());
    for (size_t i = 0; i < src.size(); ++i) g[i] = src[i] ? 0.0 : INF;
    const int N = std::max(W, H);
    std::vector<int> v((size_t)N); std::vector<double> z((size_t)N + 1), ff((size_t)N);
    auto pass1d = [&](const double* f, int n, int stride, double* o) {
        for (int q = 0; q < n; ++q) ff[(size_t)q] = f[(size_t)q * stride];
        int k = 0; v[0] = 0; z[0] = -INF; z[1] = INF;
        for (int q = 1; q < n; ++q) {
            if (ff[(size_t)q] >= INF) continue;
            if (ff[(size_t)v[(size_t)k]] >= INF) { v[(size_t)k] = q; z[(size_t)k] = -INF; z[(size_t)k + 1] = INF; continue; }
            double sx;
            while (true) {
                const int p = v[(size_t)k];
                sx = ((ff[(size_t)q] + double(q) * q) - (ff[(size_t)p] + double(p) * p)) / (2.0 * q - 2.0 * p);
                if (sx <= z[(size_t)k] && k > 0) --k; else break;
            }
            if (sx <= z[(size_t)k]) { v[(size_t)k] = q; z[(size_t)k + 1] = INF; continue; }
            ++k; v[(size_t)k] = q; z[(size_t)k] = sx; z[(size_t)k + 1] = INF;
        }
        k = 0;
        for (int q = 0; q < n; ++q) {
            while (z[(size_t)k + 1] < q) ++k;
            const double dq = double(q) - v[(size_t)k];
            o[(size_t)q * stride] = ff[(size_t)v[(size_t)k]] >= INF ? INF : dq * dq + ff[(size_t)v[(size_t)k]];
        }
    };
    for (int x = 0; x < W; ++x) pass1d(&g[(size_t)x], H, W, &t[(size_t)x]);
    out.resize(src.size());
    for (int y = 0; y < H; ++y) pass1d(&t[(size_t)y * W], W, 1, &out[(size_t)y * W]);
}

struct RimTerm::Scratch {
    std::vector<float> u, v, z;
    std::vector<uint8_t> okv;
    std::vector<float> zbuf;
    std::vector<uint8_t> code;
    std::vector<uint8_t> line;
    int bx0 = 0, by0 = 0, bx1 = -1, by1 = -1;
    long count = 0; double seconds = 0;
    std::array<double, 5> phase{};
    std::array<std::vector<int>, kLayers> linePix;
};

namespace {
double segDist2(const double* p, const double* a, const double* b)
{
    const double d[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    const double l2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    double t = 0.0;
    if (l2 >= 1e-12) t = std::max(0.0, std::min(1.0, ((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1] + (p[2] - a[2]) * d[2]) / l2));
    const double q[3] = {a[0] + t * d[0] - p[0], a[1] + t * d[1] - p[1], a[2] + t * d[2] - p[2]};
    return q[0] * q[0] + q[1] * q[1] + q[2] * q[2];
}

bool clipSeg(float& x0, float& y0, float& x1, float& y1, float W, float H)
{
    const float xmax = W - 1e-3f, ymax = H - 1e-3f;
    float t0 = 0.0f, t1 = 1.0f;
    const float dx = x1 - x0, dy = y1 - y0;
    const float p[4] = {-dx, dx, -dy, dy}, q[4] = {x0, xmax - x0, y0, ymax - y0};
    for (int i = 0; i < 4; ++i) {
        if (p[i] == 0.0f) { if (q[i] < 0.0f) return false; continue; }
        const float r = q[i] / p[i];
        if (p[i] < 0.0f) { if (r > t1) return false; if (r > t0) t0 = r; }
        else             { if (r < t0) return false; if (r < t1) t1 = r; }
    }
    const float nx0 = x0 + t0 * dx, ny0 = y0 + t0 * dy, nx1 = x0 + t1 * dx, ny1 = y0 + t1 * dy;
    x0 = nx0; y0 = ny0; x1 = nx1; y1 = ny1;
    return true;
}
double medianWeighted(std::vector<std::pair<double, double>>& v)
{
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    double tot = 0; for (auto& p : v) tot += p.second;

    const long n = (long)std::llround(tot);
    auto kth = [&](long k) { double c = 0; for (auto& p : v) { c += p.second; if (c > (double)k + 0.5) return p.first; } return v.back().first; };
    return (n % 2) ? kth(n / 2) : 0.5 * (kth(n / 2 - 1) + kth(n / 2));
}
}

RimTerm::RimTerm(const RimSpec& s)
{
    try {
        if (s.vertsCt.size() < 9 || s.vertsCt.size() % 3) throw std::runtime_error("vertsCt empty / not n*3");
        if (s.faces.size() < 3 || s.faces.size() % 3) throw std::runtime_error("faces empty / not n*3");
        if (s.div <= 0 || s.W < s.div || s.H < s.div) throw std::runtime_error("bad image size");
        if (!(s.K.fx > 0 && s.K.fy > 0)) throw std::runtime_error("bad K");
        if (!(s.tauPx > 0) || !(s.sampleStepPx > 0)) throw std::runtime_error("bad tau / sample step");
        nV_ = (int)(s.vertsCt.size() / 3); nF_ = (int)(s.faces.size() / 3);
        for (uint32_t i : s.faces) if ((int)i >= nV_) throw std::runtime_error("face index out of range");
        merge_ = s.merge; tau_ = s.tauPx; div_ = s.div; border_ = std::max(1, s.borderPx);
        if (s.kernel != KERNEL_TRUNC && s.kernel != KERNEL_GM) throw std::runtime_error("bad kernel (0 = trunc, 1 = gm)");
        kernel_ = s.kernel;
        if (kernel_ == KERNEL_GM) { if (!(s.gmSPx > 0)) throw std::runtime_error("bad GM s (> 0)"); gmS_ = s.gmSPx; gmS2_ = s.gmSPx * s.gmSPx; }
        w_ = s.W / s.div; h_ = s.H / s.div;
        if (w_ <= 2 * border_ || h_ <= 2 * border_) throw std::runtime_error("image too small");
        fx_ = s.K.fx / s.div; fy_ = s.K.fy / s.div; cx_ = s.K.cx / s.div; cy_ = s.K.cy / s.div;
        V_.assign(s.vertsCt.begin(), s.vertsCt.end());
        F_ = s.faces;

        auto segsOf = [&](const std::vector<std::vector<int>>& paths, std::vector<double>& S, std::vector<int>& idx) {
            for (const auto& p : paths) {
                for (size_t k = 1; k < p.size(); ++k) {
                    const int a = p[k - 1], b = p[k];
                    if (a < 0 || b < 0 || a >= nV_ || b >= nV_) continue;
                    for (int j = 0; j < 3; ++j) S.push_back(s.vertsCt[(size_t)a * 3 + j]);
                    for (int j = 0; j < 3; ++j) S.push_back(s.vertsCt[(size_t)b * 3 + j]);
                    idx.push_back(a); idx.push_back(b);
                }
            }
        };

        const bool uR = s.useR, uL = s.useL, uF = s.useF;
        on_[0] = merge_ ? (uR || uL) : uR; on_[1] = !merge_ && uL; on_[2] = uF;
        std::vector<double> SR, SL, SF; std::vector<int> iR, iL, iF;
        if (uR) segsOf(s.rimPathR, SR, iR);
        if (uL) segsOf(s.rimPathL, SL, iL);
        if (uF) segsOf(s.falcPath, SF, iF);
        if (merge_) { segs_[0] = iR; segs_[0].insert(segs_[0].end(), iL.begin(), iL.end()); }
        else { segs_[0] = iR; segs_[1] = iL; }
        segs_[2] = iF;
        const double r2 = s.rMm * s.rMm;
        faceSide_.assign((size_t)nF_, 0);
        for (int f = 0; f < nF_; ++f) {
            double c[3] = {0, 0, 0};
            for (int k = 0; k < 3; ++k) for (int j = 0; j < 3; ++j) c[j] += s.vertsCt[(size_t)F_[(size_t)f * 3 + k] * 3 + j];
            for (double& x : c) x /= 3.0;
            uint8_t side = 0;
            for (size_t q = 0; q + 5 < SR.size(); q += 6) if (segDist2(c, &SR[q], &SR[q + 3]) <= r2) { side |= 1; break; }
            for (size_t q = 0; q + 5 < SL.size(); q += 6) if (segDist2(c, &SL[q], &SL[q + 3]) <= r2) { side |= 2; break; }
            for (size_t q = 0; q + 5 < SF.size(); q += 6) if (segDist2(c, &SF[q], &SF[q + 3]) <= r2) { side |= 4; break; }
            if (merge_ && (side & 3)) side = (uint8_t)((side & 4) | 1);
            faceSide_[(size_t)f] = side;
            if (side & 1) ++nFacesR_;
            if (side & 2) ++nFacesL_;
            if (side & 4) ++nFacesF_;
        }

        {
            std::unordered_map<uint64_t, int> E; E.reserve((size_t)nF_ * 4);
            bool okc = true;
            for (int f = 0; f < nF_ && okc; ++f) for (int k = 0; k < 3; ++k) {
                const uint64_t a = F_[(size_t)f * 3 + k], b = F_[(size_t)f * 3 + (k + 1) % 3];
                if (++E[(a << 32) | b] > 1) { okc = false; break; }
            }
            if (okc) for (const auto& kv : E) { const uint64_t a = kv.first >> 32, b = kv.first & 0xffffffffull; if (E.find((b << 32) | a) == E.end()) { okc = false; break; } }
            double vol = 0;
            for (int f = 0; f < nF_; ++f) {
                const double* p0 = &s.vertsCt[(size_t)F_[(size_t)f * 3] * 3]; const double* p1 = &s.vertsCt[(size_t)F_[(size_t)f * 3 + 1] * 3]; const double* p2 = &s.vertsCt[(size_t)F_[(size_t)f * 3 + 2] * 3];
                vol += p0[0] * (p1[1] * p2[2] - p1[2] * p2[1]) - p0[1] * (p1[0] * p2[2] - p1[2] * p2[0]) + p0[2] * (p1[0] * p2[1] - p1[1] * p2[0]);
            }
            closed_ = okc; orient_ = vol > 0 ? 1 : -1; cullSign_ = closed_ ? orient_ : 0;
        }

        const double inv = 1.0 / s.div;
        for (int sd = 0; sd < kLayers; ++sd) {
            if (!on_[(size_t)sd]) continue;
            std::vector<const std::vector<std::vector<std::array<double, 2>>>*> src;
            if (sd == 2) src.push_back(&s.handF);
            else if (merge_) { if (uR) src.push_back(&s.handR); if (uL) src.push_back(&s.handL); }
            else src.push_back(sd == 0 ? &s.handR : &s.handL);
            std::vector<uint8_t> lineImg((size_t)w_ * h_, 0);
            auto putPix = [&](double x, double y) {
                const int px = (int)std::floor(x), py = (int)std::floor(y);
                if (px >= 0 && py >= 0 && px < w_ && py < h_) lineImg[(size_t)py * w_ + px] = 1;
            };
            auto& XY = sampleXY_[(size_t)sd];
            for (const auto* lines : src) for (const auto& pl : *lines) {
                if (pl.size() < 2) continue;
                for (size_t k = 1; k < pl.size(); ++k) {
                    const double ax = pl[k - 1][0] * inv, ay = pl[k - 1][1] * inv, bx = pl[k][0] * inv, by = pl[k][1] * inv;
                    const double L = std::hypot(bx - ax, by - ay);

                    const int n = std::max(1, (int)(L / s.sampleStepPx));
                    for (int q = 0; q < n; ++q) XY.push_back({(float)(ax + (bx - ax) * q / n), (float)(ay + (by - ay) * q / n)});
                    const int m = std::max(1, (int)std::ceil(L * 4.0));
                    for (int q = 0; q <= m; ++q) putPix(ax + (bx - ax) * q / m, ay + (by - ay) * q / m);
                }
                XY.push_back({(float)(pl.back()[0] * inv), (float)(pl.back()[1] * inv)});
            }
            nSamples_[(size_t)sd] = (int)XY.size();

            std::vector<int> pix; pix.reserve(XY.size());
            for (const auto& p : XY) {
                const int px = std::min(w_ - 1, std::max(0, (int)std::floor(p[0]))), py = std::min(h_ - 1, std::max(0, (int)std::floor(p[1])));
                pix.push_back(py * w_ + px);
            }
            std::sort(pix.begin(), pix.end());
            for (size_t i = 0; i < pix.size();) {
                size_t j = i; while (j < pix.size() && pix[j] == pix[i]) ++j;
                samplePix_[(size_t)sd].push_back(pix[i]); sampleWt_[(size_t)sd].push_back((float)(j - i));
                i = j;
            }
            present_[(size_t)sd] = !XY.empty();
            std::vector<double> d2; edtSquared(lineImg, w_, h_, d2);
            dtHand_[(size_t)sd].resize(d2.size());
            if (kernel_ == KERNEL_GM) { for (size_t i = 0; i < d2.size(); ++i) dtHand_[(size_t)sd][i] = (float)std::sqrt(d2[i]); }
            else for (size_t i = 0; i < d2.size(); ++i) dtHand_[(size_t)sd][i] = (float)std::min(tau_, std::sqrt(d2[i]));
        }
        if (!present_[0] && !present_[1] && !present_[2]) throw std::runtime_error("no hand lines on any enabled layer (rim_R / rim_L / lig absent or off)");

        const int T = (int)std::ceil(tau_);
        for (int dy = -T; dy <= T; ++dy) for (int dx = -T; dx <= T; ++dx) {
            const double d = std::sqrt((double)dx * dx + (double)dy * dy);
            if (d < tau_) offs_.push_back({dx, dy, (float)d});
        }
        std::stable_sort(offs_.begin(), offs_.end(), [](const Off& a, const Off& b) { return a.d < b.d; });

        for (int k = 0; k < std::max(1, s.slots); ++k) {
            auto S = std::make_unique<Scratch>();
            S->u.resize((size_t)nV_); S->v.resize((size_t)nV_); S->z.resize((size_t)nV_); S->okv.resize((size_t)nV_);
            S->zbuf.assign((size_t)w_ * h_, std::numeric_limits<float>::infinity());
            S->code.assign((size_t)w_ * h_, 0);
            S->line.assign((size_t)w_ * h_, 0);
            S->bx0 = 0; S->by0 = 0; S->bx1 = -1; S->by1 = -1;
            if (kernel_ == KERNEL_GM) for (auto& v : S->linePix) v.reserve((size_t)4 * (w_ + h_));
            scratch_.push_back(std::move(S));
        }
        ok_ = true;
    } catch (const std::exception& e) {
        err_ = e.what(); ok_ = false;
    }
}
RimTerm::~RimTerm() = default;

long RimTerm::evalCount() const { long n = 0; for (auto& s : scratch_) n += s->count; return n; }
double RimTerm::evalSeconds() const { double t = 0; for (auto& s : scratch_) t += s->seconds; return t; }
std::array<double, 5> RimTerm::phaseSeconds() const { std::array<double, 5> p{}; for (auto& s : scratch_) for (int k = 0; k < 5; ++k) p[(size_t)k] += s->phase[(size_t)k]; return p; }

double RimTerm::eval(const mm::Mat4f& M, int slot) const
{
    if (!ok_) return penaltyMax();
    if (slot < 0 || slot >= (int)scratch_.size()) slot = (int)scratch_.size() - 1;
    return evalImpl(M, *scratch_[(size_t)slot], nullptr, false, false);
}
double RimTerm::evalDetail(const mm::Mat4f& M, int slot, EvalDetail& out, bool wantImage, bool wantUntrunc) const
{
    out = EvalDetail();
    if (!ok_) return penaltyMax();
    if (slot < 0 || slot >= (int)scratch_.size()) slot = (int)scratch_.size() - 1;
    return evalImpl(M, *scratch_[(size_t)slot], &out, wantImage, wantUntrunc);
}

double RimTerm::evalImpl(const mm::Mat4f& M, Scratch& S, EvalDetail* det, bool wantImage, bool wantUntrunc) const
{
    const auto t0 = std::chrono::steady_clock::now();
    const int w = w_, h = h_;
    const float INF = std::numeric_limits<float>::infinity();

    for (int y = S.by0; y <= S.by1; ++y) {
        const size_t o = (size_t)y * w + S.bx0, n = (size_t)(S.bx1 - S.bx0 + 1);
        std::fill_n(S.zbuf.begin() + o, n, INF);
        std::fill_n(S.code.begin() + o, n, (uint8_t)0);
        std::fill_n(S.line.begin() + o, n, (uint8_t)0);
    }

    const float m00 = M.at(0, 0), m01 = M.at(0, 1), m02 = M.at(0, 2), m03 = M.at(0, 3);
    const float m10 = M.at(1, 0), m11 = M.at(1, 1), m12 = M.at(1, 2), m13 = M.at(1, 3);
    const float m20 = M.at(2, 0), m21 = M.at(2, 1), m22 = M.at(2, 2), m23 = M.at(2, 3);
    const float fx = (float)fx_, fy = (float)fy_, cx = (float)cx_, cy = (float)cy_;
    const float* V = V_.data();
    float* Uu = S.u.data(); float* Vv = S.v.data(); float* Zz = S.z.data(); uint8_t* ok = S.okv.data();
    for (int i = 0; i < nV_; ++i) {
        const float x = V[i * 3], y = V[i * 3 + 1], z = V[i * 3 + 2];
        const float X = m00 * x + m01 * y + m02 * z + m03, Y = m10 * x + m11 * y + m12 * z + m13, Z = m20 * x + m21 * y + m22 * z + m23;
        Zz[i] = Z;
        if (Z > 1e-6f) { const float iz = 1.0f / Z; Uu[i] = fx * X * iz + cx; Vv[i] = fy * Y * iz + cy; ok[i] = 1; }
        else { ok[i] = 0; Uu[i] = Vv[i] = 0.0f; }
    }
    const auto tA = std::chrono::steady_clock::now();

    int bx0 = w, by0 = h, bx1 = -1, by1 = -1;
    float* zb = S.zbuf.data(); uint8_t* cd = S.code.data(); uint8_t* ln = S.line.data();
    const uint32_t* F = F_.data(); const uint8_t* fs = faceSide_.data();
    for (int f = 0; f < nF_; ++f) {
        const uint32_t i0 = F[f * 3], i1 = F[f * 3 + 1], i2 = F[f * 3 + 2];
        if (!(ok[i0] & ok[i1] & ok[i2])) continue;
        const float u0 = Uu[i0], u1 = Uu[i1], u2 = Uu[i2], v0 = Vv[i0], v1 = Vv[i1], v2 = Vv[i2];
        const float area = (u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0);

        if (cullSign_ && area * (float)cullSign_ > 0.0f) continue;
        if (std::fabs(area) < 1e-12f) continue;
        const float fminx = std::min(u0, std::min(u1, u2)), fmaxx = std::max(u0, std::max(u1, u2));
        const float fminy = std::min(v0, std::min(v1, v2)), fmaxy = std::max(v0, std::max(v1, v2));
        if (fmaxx < 0.0f || fmaxy < 0.0f || fminx > (float)w || fminy > (float)h) continue;

        const float ax = std::max(fminx - 0.5f, -1.0f), bx = std::min(fmaxx - 0.5f, (float)w);
        const float ay = std::max(fminy - 0.5f, -1.0f), by = std::min(fmaxy - 0.5f, (float)h);
        int x0 = (int)std::ceil(ax), x1 = (int)std::floor(bx);
        int y0 = (int)std::ceil(ay), y1 = (int)std::floor(by);
        if (x0 < 0) x0 = 0; if (y0 < 0) y0 = 0; if (x1 > w - 1) x1 = w - 1; if (y1 > h - 1) y1 = h - 1;
        if (x0 > x1 || y0 > y1) continue;
        const float ia = 1.0f / area;
        const float z0 = Zz[i0], z1 = Zz[i1], z2 = Zz[i2];
        const uint8_t c = (uint8_t)(0x80 | fs[f]);

        const float w0dx = (v1 - v2) * ia, w1dx = (v2 - v0) * ia;
        const float px0 = x0 + 0.5f;
        bool any = false;
        const float w2dx = -(w0dx + w1dx);
        const int nx = x1 - x0;
        for (int y = y0; y <= y1; ++y) {
            const float py = y + 0.5f;
            const float c0 = ((u1 - px0) * (v2 - py) - (u2 - px0) * (v1 - py)) * ia;
            const float c1 = ((u2 - px0) * (v0 - py) - (u0 - px0) * (v2 - py)) * ia;
            const float c2 = 1.0f - c0 - c1;

            float tlo = 0.0f, thi = (float)nx; bool empty = false;
            auto edge = [&](float cc, float dd) {
                if (dd > 0.0f) tlo = std::max(tlo, (-1e-6f - cc) / dd - 1.0f);
                else if (dd < 0.0f) thi = std::min(thi, (-1e-6f - cc) / dd + 1.0f);
                else if (cc < -1e-6f) empty = true;
            };
            edge(c0, w0dx); edge(c1, w1dx); edge(c2, w2dx);
            if (empty || tlo > thi) continue;
            const int t0i = std::max(0, (int)std::floor(tlo)), t1i = std::min(nx, (int)std::ceil(thi));
            float w0 = c0 + w0dx * (float)t0i, w1 = c1 + w1dx * (float)t0i;
            float* zr = zb + (size_t)y * w; uint8_t* cr = cd + (size_t)y * w;
            for (int x = x0 + t0i; x <= x0 + t1i; ++x, w0 += w0dx, w1 += w1dx) {
                const float w2 = 1.0f - w0 - w1;
                if (w0 < -1e-6f || w1 < -1e-6f || w2 < -1e-6f) continue;
                const float zz = w0 * z0 + w1 * z1 + w2 * z2;
                if (zz < zr[x]) { zr[x] = zz; cr[x] = c; any = true; }
            }
        }
        if (any) { if (x0 < bx0) bx0 = x0; if (x1 > bx1) bx1 = x1; if (y0 < by0) by0 = y0; if (y1 > by1) by1 = y1; }
    }
    if (bx1 < bx0) { bx0 = 0; by0 = 0; bx1 = -1; by1 = -1; }
    S.bx0 = bx0; S.by0 = by0; S.bx1 = bx1; S.by1 = by1;
    long crease[kLayers] = {0, 0, 0}, edge[kLayers] = {0, 0, 0}, region[kLayers] = {0, 0, 0}, linePx[kLayers] = {0, 0, 0}, liverPx = 0;
    double r2h[kLayers] = {0, 0, 0};
    const auto tB = std::chrono::steady_clock::now();

    if (bx1 >= bx0) {
        for (int sd = 0; sd < kLayers; ++sd) {
            const uint8_t bit = (uint8_t)(1u << sd);
            const std::vector<int>& sg = segs_[(size_t)sd];
            for (size_t k = 0; k + 1 < sg.size(); k += 2) {
                const int a = sg[k], b = sg[k + 1];
                if (!(ok[a] & ok[b])) continue;
                float xa = Uu[a], ya = Vv[a], xb = Uu[b], yb = Vv[b];
                if (!clipSeg(xa, ya, xb, yb, (float)w, (float)h)) continue;
                int x = (int)std::floor(xa), y = (int)std::floor(ya);
                const int xe = (int)std::floor(xb), ye = (int)std::floor(yb);
                const int dx = std::abs(xe - x), dy = -std::abs(ye - y), sx = x < xe ? 1 : -1, sy = y < ye ? 1 : -1;
                int err = dx + dy;
                while (true) {
                    if (x >= 0 && y >= 0 && x < w && y < h) {
                        const size_t i = (size_t)y * w + x;
                        if ((cd[i] & bit) && !(ln[i] & bit)) { ln[i] |= bit; ++crease[sd]; }
                    }
                    if (x == xe && y == ye) break;
                    const int e2 = 2 * err;
                    if (e2 >= dy) { err += dy; x += sx; }
                    if (e2 <= dx) { err += dx; y += sy; }
                }
            }
        }
    }
    const auto tC = std::chrono::steady_clock::now();

    const float* dR = dtHand_[0].empty() ? nullptr : dtHand_[0].data();
    const float* dL = dtHand_[1].empty() ? nullptr : dtHand_[1].data();
    const float* dF = dtHand_[2].empty() ? nullptr : dtHand_[2].data();
    const int ix0 = border_, ix1 = w - 1 - border_, iy0 = border_, iy1 = h - 1 - border_;
    const bool gm = kernel_ == KERNEL_GM;
    const double s2 = gmS2_;
    double r2hRaw[kLayers] = {0, 0, 0};
    if (gm) for (auto& v : S.linePix) v.clear();
    auto rho = [s2](double d) { const double q = d * d; return q / (q + s2); };
    for (int y = by0; y <= by1; ++y) {
        const size_t row = (size_t)y * w;
        const bool yIn = (y >= iy0 && y <= iy1);
        for (int x = bx0; x <= bx1; ++x) {
            const size_t i = row + x;
            const uint8_t c = cd[i];
            if (!c) continue;
            ++liverPx;
            const uint8_t sb = (uint8_t)(c & 7);
            if (!sb) continue;
            if (sb & 1) ++region[0];
            if (sb & 2) ++region[1];
            if (sb & 4) ++region[2];
            if (yIn && x >= ix0 && x <= ix1 && (!cd[i - 1] || !cd[i + 1] || !cd[i - (size_t)w] || !cd[i + (size_t)w])) {
                if (sb & 1) ++edge[0];
                if (sb & 2) ++edge[1];
                if (sb & 4) ++edge[2];
                ln[i] |= sb;
            }
            const uint8_t L = ln[i];
            if (gm) {
                if (!L) continue;
                const float* dd[kLayers] = {dR, dL, dF};
                for (int sd = 0; sd < kLayers; ++sd) if (L & (1u << sd)) {
                    ++linePx[sd]; S.linePix[(size_t)sd].push_back((int)i);
                    if (dd[sd]) { r2h[sd] += rho(dd[sd][i]); r2hRaw[sd] += dd[sd][i]; }
                }
                continue;
            }
            if (L & 1) { ++linePx[0]; if (dR) r2h[0] += dR[i]; }
            if (L & 2) { ++linePx[1]; if (dL) r2h[1] += dL[i]; }
            if (L & 4) { ++linePx[2]; if (dF) r2h[2] += dF[i]; }
        }
    }
    const auto tD = std::chrono::steady_clock::now();

    double D = 0; int used = 0;
    std::vector<std::pair<double, double>> medT, medU;
    for (int sd = 0; sd < kLayers; ++sd) {
        if (!present_[(size_t)sd]) continue;
        const uint8_t bit = (uint8_t)(1u << sd);
        const auto& sp = samplePix_[(size_t)sd]; const auto& sw = sampleWt_[(size_t)sd];
        const double nS = (double)nSamples_[(size_t)sd];
        double d = tau_, h2rMean = tau_, r2hMean = 0;
        if (det) medT.clear();
        if (gm) {
            d = 1.0; h2rMean = 1.0;
            double rawSum = 0, rmin = 1, rmax = 0;
            if (linePx[sd] > 0) {
                const auto& lp = S.linePix[(size_t)sd];
                double sum = 0;
                for (size_t k = 0; k < sp.size(); ++k) {
                    const int pi = sp[k], x = pi % w, y = pi / w;
                    float dd = -1.0f;
                    for (const Off& o : offs_) {
                        const int xx = x + o.dx, yy = y + o.dy;
                        if ((unsigned)xx < (unsigned)w && (unsigned)yy < (unsigned)h && (ln[(size_t)yy * w + xx] & bit)) { dd = o.d; break; }
                    }
                    if (dd < 0.0f) {
                        long best = std::numeric_limits<long>::max();
                        for (int q : lp) { const long ex = q % w - x, ey = q / w - y, e2 = ex * ex + ey * ey; if (e2 < best) best = e2; }
                        dd = (float)std::sqrt((double)best);
                    }
                    const double rh = rho(dd);
                    sum += rh * sw[k]; rawSum += (double)dd * sw[k];
                    if (rh < rmin) rmin = rh; if (rh > rmax) rmax = rh;
                    if (det) medT.push_back({rh, (double)sw[k]});
                }
                h2rMean = sum / nS;
                r2hMean = r2h[sd] / (double)linePx[sd];
                d = 0.75 * h2rMean + 0.25 * r2hMean;
            }
            D += d; ++used;
            if (det) {
                SideDetail& o = det->side[(size_t)sd];
                o.present = true; o.regionPx = region[sd]; o.creasePx = crease[sd]; o.edgePx = edge[sd]; o.linePx = linePx[sd];
                o.nSamples = nSamples_[(size_t)sd]; o.h2rMean = h2rMean; o.r2hMean = r2hMean; o.d = d;
                o.h2rMedian = linePx[sd] > 0 ? medianWeighted(medT) : 1.0;
                if (linePx[sd] > 0) { o.h2rRawMean = rawSum / nS; o.r2hRawMean = r2hRaw[sd] / (double)linePx[sd]; o.h2rRhoMin = rmin; o.h2rRhoMax = rmax; }
                if (wantUntrunc && linePx[sd] > 0) {
                    std::vector<uint8_t> m((size_t)w * h, 0);
                    for (size_t i = 0; i < m.size(); ++i) m[i] = (ln[i] & bit) ? 1 : 0;
                    std::vector<double> d2; edtSquared(m, w, h, d2);
                    medU.clear();
                    for (size_t k = 0; k < sp.size(); ++k) medU.push_back({std::sqrt(d2[(size_t)sp[k]]), (double)sw[k]});
                    o.h2rMedianUntrunc = medianWeighted(medU);
                }
            }
            continue;
        }
        if (linePx[sd] > 0) {
            double sum = 0;
            for (size_t k = 0; k < sp.size(); ++k) {
                const int pi = sp[k], x = pi % w, y = pi / w;
                float dd = (float)tau_;
                for (const Off& o : offs_) {
                    const int xx = x + o.dx, yy = y + o.dy;
                    if ((unsigned)xx < (unsigned)w && (unsigned)yy < (unsigned)h && (ln[(size_t)yy * w + xx] & bit)) { dd = o.d; break; }
                }
                sum += (double)dd * sw[k];
                if (det) medT.push_back({(double)dd, (double)sw[k]});
            }
            h2rMean = sum / nS;
            r2hMean = r2h[sd] / (double)linePx[sd];
            d = 0.75 * h2rMean + 0.25 * r2hMean;
        }
        D += d; ++used;
        if (det) {
            SideDetail& o = det->side[(size_t)sd];
            o.present = true; o.regionPx = region[sd]; o.creasePx = crease[sd]; o.edgePx = edge[sd]; o.linePx = linePx[sd];
            o.nSamples = nSamples_[(size_t)sd]; o.h2rMean = h2rMean; o.r2hMean = r2hMean; o.d = d;
            o.h2rMedian = linePx[sd] > 0 ? medianWeighted(medT) : tau_;
            if (wantUntrunc && linePx[sd] > 0) {
                std::vector<uint8_t> m((size_t)w * h, 0);
                for (size_t i = 0; i < m.size(); ++i) m[i] = (ln[i] & bit) ? 1 : 0;
                std::vector<double> d2; edtSquared(m, w, h, d2);
                medU.clear();
                for (size_t k = 0; k < sp.size(); ++k) medU.push_back({std::sqrt(d2[(size_t)sp[k]]), (double)sw[k]});
                o.h2rMedianUntrunc = medianWeighted(medU);
            }
        }
    }
    D = used ? D / used : penaltyMax();
    if (det) {
        det->D = D; det->nSides = used; det->liverPx = liverPx; det->w = w; det->h = h;
        if (wantImage) {
            det->region.assign((size_t)w * h, 0);
            det->line.assign(S.line.begin(), S.line.end());
            for (size_t i = 0; i < det->region.size(); ++i) {
                const uint8_t c = cd[i];
                if (!c) continue;
                det->region[i] = (uint8_t)(1 + (c & 7));
            }
        }
    }
    const auto tE = std::chrono::steady_clock::now();
    auto dt = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
    S.phase[0] += dt(t0, tA); S.phase[1] += dt(tA, tB); S.phase[2] += dt(tB, tC); S.phase[3] += dt(tC, tD); S.phase[4] += dt(tD, tE);
    S.count++;
    S.seconds += dt(t0, tE);
    return D;
}

}
}

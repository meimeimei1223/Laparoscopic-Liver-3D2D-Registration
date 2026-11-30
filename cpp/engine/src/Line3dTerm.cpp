#include "engine/Line3dTerm.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <omp.h>
#include <numeric>

namespace cmdr {
namespace line3d {

namespace {

inline double d2pt(const double* a, const double* b)
{
    const double x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2];
    return x * x + y * y + z * z;
}

inline double d2seg(const double* q, const double* a, const double* b)
{
    const double ab[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    const double aq[3] = {q[0] - a[0], q[1] - a[1], q[2] - a[2]};
    const double L2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    double t = L2 > 0 ? (ab[0] * aq[0] + ab[1] * aq[1] + ab[2] * aq[2]) / L2 : 0.0;
    t = std::max(0.0, std::min(1.0, t));
    const double p[3] = {a[0] + t * ab[0], a[1] + t * ab[1], a[2] + t * ab[2]};
    return d2pt(q, p);
}

std::vector<Curve> subdivide(const std::vector<Curve>& in, double maxSeg, double& totalLen)
{
    std::vector<Curve> out; totalLen = 0;
    for (const Curve& c : in) {
        if (c.empty()) continue;
        Curve o; o.push_back(c[0]);
        for (size_t k = 1; k < c.size(); ++k) {
            const auto& a = c[k - 1]; const auto& b = c[k];
            const double L = std::sqrt(d2pt(a.data(), b.data()));
            totalLen += L;
            const int n = std::max(1, (int)std::ceil(L / maxSeg - 1e-12));
            for (int j = 1; j <= n; ++j) {
                const double t = (double)j / n;
                o.push_back({a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])});
            }
        }
        out.push_back(std::move(o));
    }
    return out;
}

}

void Line3dTerm::Kd::build(const std::vector<Curve>& curves)
{
    std::vector<double> P; std::vector<int> pv, nx;
    for (const Curve& c : curves) {
        const int base = (int)(P.size() / 3);
        for (size_t k = 0; k < c.size(); ++k) {
            P.insert(P.end(), {c[k][0], c[k][1], c[k][2]});
            pv.push_back(k > 0 ? base + (int)k - 1 : -1);
            nx.push_back(k + 1 < c.size() ? base + (int)k + 1 : -1);
        }
    }
    const int n = (int)(P.size() / 3);
    std::vector<int> idx((size_t)n); std::iota(idx.begin(), idx.end(), 0);
    axis.assign((size_t)n, 0);

    struct Rng { int lo, hi; };
    std::vector<Rng> stack; if (n > 0) stack.push_back({0, n});
    while (!stack.empty()) {
        const Rng r = stack.back(); stack.pop_back();
        if (r.hi - r.lo <= 0) continue;
        double mn[3] = {DBL_MAX, DBL_MAX, DBL_MAX}, mx[3] = {-DBL_MAX, -DBL_MAX, -DBL_MAX};
        for (int i = r.lo; i < r.hi; ++i) for (int a = 0; a < 3; ++a) { const double v = P[(size_t)idx[(size_t)i] * 3 + a]; mn[a] = std::min(mn[a], v); mx[a] = std::max(mx[a], v); }
        int ax = 0; for (int a = 1; a < 3; ++a) if (mx[a] - mn[a] > mx[ax] - mn[ax]) ax = a;
        const int mid = (r.lo + r.hi) / 2;
        std::nth_element(idx.begin() + r.lo, idx.begin() + mid, idx.begin() + r.hi,
                         [&](int u, int v) { return P[(size_t)u * 3 + ax] < P[(size_t)v * 3 + ax]; });
        axis[(size_t)mid] = (uint8_t)ax;
        stack.push_back({r.lo, mid}); stack.push_back({mid + 1, r.hi});
    }
    std::vector<int> pos((size_t)n);
    for (int i = 0; i < n; ++i) pos[(size_t)idx[(size_t)i]] = i;
    pts.resize((size_t)n * 3); prev.resize((size_t)n); next.resize((size_t)n);
    for (int i = 0; i < n; ++i) {
        const int o = idx[(size_t)i];
        for (int a = 0; a < 3; ++a) pts[(size_t)i * 3 + a] = P[(size_t)o * 3 + a];
        prev[(size_t)i] = pv[(size_t)o] >= 0 ? pos[(size_t)pv[(size_t)o]] : -1;
        next[(size_t)i] = nx[(size_t)o] >= 0 ? pos[(size_t)nx[(size_t)o]] : -1;
    }
}

double Line3dTerm::Kd::nearestDist(const double q[3]) const
{
    const int n = (int)prev.size();
    if (n == 0) return 0.0;
    double best = DBL_MAX; int bi = -1;

    struct Item { int lo, hi; double bound; };
    Item st[128]; int top = 0;
    st[top++] = {0, n, 0.0};
    while (top > 0) {
        const Item it = st[--top];
        if (it.bound >= best || it.hi <= it.lo) continue;
        const int mid = (it.lo + it.hi) / 2;
        const double* p = &pts[(size_t)mid * 3];
        const double d2 = d2pt(q, p);
        if (d2 < best) { best = d2; bi = mid; }
        const int ax = axis[(size_t)mid];
        const double diff = q[ax] - p[ax], b2 = diff * diff;

        if (diff < 0) { st[top++] = {mid + 1, it.hi, b2}; st[top++] = {it.lo, mid, 0.0}; }
        else          { st[top++] = {it.lo, mid, b2};     st[top++] = {mid + 1, it.hi, 0.0}; }
    }

    const double* v = &pts[(size_t)bi * 3];
    if (prev[(size_t)bi] >= 0) best = std::min(best, d2seg(q, v, &pts[(size_t)prev[(size_t)bi] * 3]));
    if (next[(size_t)bi] >= 0) best = std::min(best, d2seg(q, v, &pts[(size_t)next[(size_t)bi] * 3]));
    return std::sqrt(best);
}

void Line3dTerm::Fast::build(const Kd& kd)
{
    nodes.clear(); items.clear(); ipts.clear();
    const int n = (int)kd.prev.size();
    if (n == 0) return;
    items.resize((size_t)n); std::iota(items.begin(), items.end(), 0);
    struct Job { int node, lo, hi; };
    std::vector<Job> st;
    nodes.push_back(Node{}); st.push_back({0, 0, n});
    while (!st.empty()) {
        const Job j = st.back(); st.pop_back();
        Node nd; nd.lo = j.lo; nd.hi = j.hi; nd.left = nd.right = -1;
        for (int a = 0; a < 3; ++a) { nd.mn[a] = DBL_MAX; nd.mx[a] = -DBL_MAX; }
        for (int i = j.lo; i < j.hi; ++i) for (int a = 0; a < 3; ++a) {
            const double v = kd.pts[(size_t)items[(size_t)i] * 3 + a]; nd.mn[a] = std::min(nd.mn[a], v); nd.mx[a] = std::max(nd.mx[a], v); }
        if (j.hi - j.lo > 8) {
            int ax = 0; for (int a = 1; a < 3; ++a) if (nd.mx[a] - nd.mn[a] > nd.mx[ax] - nd.mn[ax]) ax = a;
            const int mid = (j.lo + j.hi) / 2;
            std::nth_element(items.begin() + j.lo, items.begin() + mid, items.begin() + j.hi,
                             [&](int u, int v) { const double a = kd.pts[(size_t)u * 3 + ax], b = kd.pts[(size_t)v * 3 + ax]; return a < b || (a == b && u < v); });
            nd.left = (int)nodes.size(); nodes.push_back(Node{}); nd.right = (int)nodes.size(); nodes.push_back(Node{});
            st.push_back({nd.right, mid, j.hi}); st.push_back({nd.left, j.lo, mid});
        }
        nodes[(size_t)j.node] = nd;
    }
    ipts.resize((size_t)n * 3);
    for (int i = 0; i < n; ++i) for (int a = 0; a < 3; ++a) ipts[(size_t)i * 3 + a] = kd.pts[(size_t)items[(size_t)i] * 3 + a];
    itemPos.assign((size_t)n, -1);
    for (int i = 0; i < n; ++i) itemPos[(size_t)items[(size_t)i]] = i;
}

namespace {
inline double box2(const double* q, const double* mn, const double* mx)
{
    double g[3];
    for (int a = 0; a < 3; ++a) g[a] = q[a] < mn[a] ? mn[a] - q[a] : (q[a] > mx[a] ? q[a] - mx[a] : 0.0);
    return g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
}
}

double Line3dTerm::Fast::nearest(const double q[3], int& bi, int& ties) const
{
    double best = DBL_MAX; bi = -1; ties = 0;
    if (nodes.empty()) return best;
    struct Item { int node; double b2; };
    Item st[128]; int top = 0;
    st[top++] = {0, 0.0};
    while (top > 0) {
        const Item it = st[--top];
        if (it.b2 > best) continue;
        const Node& nd = nodes[(size_t)it.node];
        if (nd.left < 0) {
            for (int i = nd.lo; i < nd.hi; ++i) {
                const double d2 = d2pt(q, &ipts[(size_t)i * 3]);
                if (d2 < best) { best = d2; bi = items[(size_t)i]; ties = 1; }
                else if (d2 == best) ++ties;
            }
            continue;
        }
        const Node& L = nodes[(size_t)nd.left]; const Node& R = nodes[(size_t)nd.right];
        const double bl = box2(q, L.mn, L.mx), br = box2(q, R.mn, R.mx);

        if (bl <= br) { if (br <= best) st[top++] = {nd.right, br}; if (bl <= best) st[top++] = {nd.left, bl}; }
        else          { if (bl <= best) st[top++] = {nd.left, bl};  if (br <= best) st[top++] = {nd.right, br}; }
    }
    return best;
}

double Line3dTerm::Fast::nearestHint(const double q[3], int hint, int& bi, int& ties) const
{
    if (hint < 0 || nodes.empty()) return nearest(q, bi, ties);
    const int hp = itemPos[(size_t)hint];
    double best = d2pt(q, &ipts[(size_t)hp * 3]); bi = hint; ties = 1;
    struct Item { int node; double b2; };
    Item st[128]; int top = 0;
    st[top++] = {0, 0.0};
    while (top > 0) {
        const Item it = st[--top];
        if (it.b2 > best) continue;
        const Node& nd = nodes[(size_t)it.node];
        if (nd.left < 0) {
            for (int i = nd.lo; i < nd.hi; ++i) {
                if (i == hp) continue;
                const double d2 = d2pt(q, &ipts[(size_t)i * 3]);
                if (d2 < best) { best = d2; bi = items[(size_t)i]; ties = 1; }
                else if (d2 == best) ++ties;
            }
            continue;
        }
        const Node& L = nodes[(size_t)nd.left]; const Node& R = nodes[(size_t)nd.right];
        const double bl = box2(q, L.mn, L.mx), br = box2(q, R.mn, R.mx);
        if (bl <= br) { if (br <= best) st[top++] = {nd.right, br}; if (bl <= best) st[top++] = {nd.left, bl}; }
        else          { if (bl <= best) st[top++] = {nd.left, bl};  if (br <= best) st[top++] = {nd.right, br}; }
    }
    return best;
}

Line3dTerm::Search Line3dTerm::defaultSearch()
{
    const char* e = std::getenv("CMDR_LINE3D_SEARCH");
    return (e && std::strcmp(e, "kd") == 0) ? Search::KD : Search::FAST;
}

Line3dTerm::Line3dTerm(const Line3dSpec& spec)
{
    maxSeg_ = spec.maxSegMm > 0 ? spec.maxSegMm : 0.5;
    for (int l = 0; l < kLayers; ++l) {
        tgt_[(size_t)l] = spec.targetXyz[(size_t)l];
        if (tgt_[(size_t)l].size() % 3) { err_ = "targetXyz not n*3"; return; }
        curves_[(size_t)l] = subdivide(spec.sourceCurves[(size_t)l], maxSeg_, len_[(size_t)l]);
        src_[(size_t)l].build(curves_[(size_t)l]);
        fast_[(size_t)l].build(src_[(size_t)l]);
        present_[(size_t)l] = !tgt_[(size_t)l].empty() && !src_[(size_t)l].prev.empty();
    }
    if (nLayersPresent() == 0) { err_ = "no layer has both target points and a source curve"; return; }
    search_ = defaultSearch();
    ok_ = true;
}
Line3dTerm::~Line3dTerm() = default;

double Line3dTerm::eval(const mm::Mat4f& M, int  ) const
{
    Line3dDetail d;
    return evalDetail(M, d);
}

double Line3dTerm::evalDetail(const mm::Mat4f& M, Line3dDetail& out) const
{
    return evalDetailWith(M, out, search_);
}

bool Line3dTerm::poseInv(const mm::Mat4f& M, PoseInv& P, double& s) const
{

    double A[3][3], t[3];
    for (int r = 0; r < 3; ++r) { for (int c = 0; c < 3; ++c) A[r][c] = M.at(r, c); t[r] = M.at(r, 3); }
    const double det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
    if (!(std::fabs(det) > 1e-300)) return false;
    double* Ai = P.Ai;
    Ai[0] = (A[1][1] * A[2][2] - A[1][2] * A[2][1]) / det; Ai[1] = (A[0][2] * A[2][1] - A[0][1] * A[2][2]) / det; Ai[2] = (A[0][1] * A[1][2] - A[0][2] * A[1][1]) / det;
    Ai[3] = (A[1][2] * A[2][0] - A[1][0] * A[2][2]) / det; Ai[4] = (A[0][0] * A[2][2] - A[0][2] * A[2][0]) / det; Ai[5] = (A[0][2] * A[1][0] - A[0][0] * A[1][2]) / det;
    Ai[6] = (A[1][0] * A[2][1] - A[1][1] * A[2][0]) / det; Ai[7] = (A[0][1] * A[2][0] - A[0][0] * A[2][1]) / det; Ai[8] = (A[0][0] * A[1][1] - A[0][1] * A[1][0]) / det;
    for (int r = 0; r < 3; ++r) P.t[r] = t[r];
    s = std::cbrt(std::fabs(det));
    return true;
}

double Line3dTerm::evalDetailWith(const mm::Mat4f& M, Line3dDetail& out, Search search, std::vector<double>* perPoint) const
{
    evals_.fetch_add(1, std::memory_order_relaxed);
    if (perPoint) perPoint->clear();
    out = Line3dDetail();
    PoseInv P; double s = 0;
    if (!poseInv(M, P, s)) return 0.0;
    return evalCore(P, s, out, search, perPoint, nullptr);
}

double Line3dTerm::evalCore(const PoseInv& P, double s, Line3dDetail& out, Search search, std::vector<double>* perPoint, const int* given) const
{
    const double (*Ai)[3] = reinterpret_cast<const double (*)[3]>(P.Ai);
    const double* t = P.t;
    double sumAll = 0; long nAll = 0;
    long nUnproven = 0;
    for (int l = 0; l < kLayers; ++l) {
        if (!present_[(size_t)l]) continue;
        const std::vector<float>& T = tgt_[(size_t)l];
        const Kd& kd = src_[(size_t)l];
        const Fast& fs = fast_[(size_t)l];
        long nTie = 0; int hint = -1;
        const size_t n = T.size() / 3;
        double sum = 0, sumD = 0, mx = 0;
        for (size_t i = 0; i < n; ++i) {
            const double q[3] = {T[i * 3] - t[0], T[i * 3 + 1] - t[1], T[i * 3 + 2] - t[2]};
            const double p[3] = {Ai[0][0] * q[0] + Ai[0][1] * q[1] + Ai[0][2] * q[2],
                                 Ai[1][0] * q[0] + Ai[1][1] * q[1] + Ai[1][2] * q[2],
                                 Ai[2][0] * q[0] + Ai[2][1] * q[1] + Ai[2][2] * q[2]};
            double dn;
            if (search == Search::KD) dn = kd.nearestDist(p);
            else {
                int bi = given ? given[i] : -1, ties = 1;
                double best;
                if (bi >= 0) best = d2pt(p, &kd.pts[(size_t)bi * 3]);
                else { if (given) ++nUnproven; best = fs.nearestHint(p, hint, bi, ties); }
                hint = bi;
                if (ties != 1) { dn = kd.nearestDist(p); ++nTie; }
                else {
                    const double* v = &kd.pts[(size_t)bi * 3];
                    if (kd.prev[(size_t)bi] >= 0) best = std::min(best, d2seg(p, v, &kd.pts[(size_t)kd.prev[(size_t)bi] * 3]));
                    if (kd.next[(size_t)bi] >= 0) best = std::min(best, d2seg(p, v, &kd.pts[(size_t)kd.next[(size_t)bi] * 3]));
                    dn = std::sqrt(best);
                }
            }
            const double d = s * dn;
            if (perPoint) perPoint->push_back(d);
            sum += d * d; sumD += d; mx = std::max(mx, d);
        }
        if (given) given += n;
        if (nTie) ties_.fetch_add(nTie, std::memory_order_relaxed);
        out.nLayer[(size_t)l] = (long)n;
        out.rmseLayer[(size_t)l] = n ? std::sqrt(sum / (double)n) : 0.0;
        out.meanLayer[(size_t)l] = n ? sumD / (double)n : 0.0;
        out.maxLayer[(size_t)l] = mx;
        sumAll += sum; nAll += (long)n;
    }
    if (nUnproven) unproven_.fetch_add(nUnproven, std::memory_order_relaxed);
    out.n = nAll;
    out.rmse = nAll ? std::sqrt(sumAll / (double)nAll) : 0.0;
    return out.rmse;
}

bool Line3dTerm::setBackend(std::shared_ptr<NearestBackend> b, std::string* err)
{
    backend_.reset();
    if (!b) return true;
    std::array<std::vector<double>, kLayers> verts;
    for (int l = 0; l < kLayers; ++l) verts[(size_t)l] = src_[(size_t)l].pts;
    if (!b->setup(verts, tgt_, present_)) { if (err) *err = "backend setup failed: " + b->info(); return false; }
    backend_ = std::move(b);
    return true;
}

bool Line3dTerm::evalBatchDetail(const std::vector<mm::Mat4f>& M, std::vector<Line3dDetail>& out, std::vector<std::vector<double>>* perPoint) const
{
    const size_t nP = M.size();
    out.assign(nP, Line3dDetail());
    if (perPoint) perPoint->assign(nP, std::vector<double>());
    if (nP == 0) return true;
    std::vector<PoseInv> P(nP); std::vector<double> S(nP, 0.0); std::vector<unsigned char> okP(nP, 0);
    std::vector<PoseInv> live; std::vector<size_t> liveIdx;
    for (size_t i = 0; i < nP; ++i) { okP[i] = poseInv(M[i], P[i], S[i]) ? 1 : 0; if (okP[i]) { live.push_back(P[i]); liveIdx.push_back(i); } }
    evals_.fetch_add((long)nP, std::memory_order_relaxed);
    size_t perPose = 0; for (int l = 0; l < kLayers; ++l) if (present_[(size_t)l]) perPose += tgt_[(size_t)l].size() / 3;
    const int* G = nullptr;
    if (backend_ && !live.empty()) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!backend_->run(live, bidx_) || bidx_.size() != live.size() * perPose) bidx_.assign(live.size() * perPose, -1);
        bsec_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        bqueries_.fetch_add((long)(live.size() * perPose), std::memory_order_relaxed);
        G = bidx_.data();
    }
    #pragma omp parallel for schedule(dynamic, 1) num_threads(batchThreads_)
    for (long k = 0; k < (long)liveIdx.size(); ++k) {
        const size_t i = liveIdx[(size_t)k];
        evalCore(P[i], S[i], out[i], search_, perPoint ? &(*perPoint)[i] : nullptr, G ? G + (size_t)k * perPose : nullptr);
    }
    return true;
}

double Line3dTerm::rmseFromSums(const std::array<double, kLayers>& sum) const
{
    double sumAll = 0; long nAll = 0;
    for (int l = 0; l < kLayers; ++l) {
        if (!present_[(size_t)l]) continue;
        sumAll += sum[(size_t)l]; nAll += (long)(tgt_[(size_t)l].size() / 3);
    }
    return nAll ? std::sqrt(sumAll / (double)nAll) : 0.0;
}

bool Line3dTerm::evalBatch(const std::vector<mm::Mat4f>& M, std::vector<double>& out) const
{
    std::vector<Line3dDetail> d;
    evalBatchDetail(M, d, nullptr);
    out.resize(d.size());
    for (size_t i = 0; i < d.size(); ++i) out[i] = d[i].rmse;
    return true;
}

}
}

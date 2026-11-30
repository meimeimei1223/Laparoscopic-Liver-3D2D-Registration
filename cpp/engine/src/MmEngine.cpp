#include "engine/MmEngine.h"
#include "engine/MmEngineInternal.h"
#include "engine/Objective.h"
#include "engine/Driver.h"
#include "engine/Line3dTerm.h"
#include "engine/ObjectiveFast.h"

#include <omp.h>
#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <cstdlib>
#include <cstdio>
#include <cstring>

namespace cmdr {
namespace mm {

Mat4f mul(const Mat4f& A, const Mat4f& B)
{
    Mat4f C;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) {
            float s = 0.0f;
            for (int k = 0; k < 4; ++k) s += A.at(r, k) * B.at(k, c);
            C.at(r, c) = s;
        }
    return C;
}

CompatTable CompatTable::identity(int nClasses)
{
    CompatTable t;
    t.sets.resize((size_t)std::max(0, nClasses));
    for (int c = 0; c < nClasses; ++c) t.sets[(size_t)c] = { (uint8_t)c };
    return t;
}
void CompatTable::set(uint8_t tgtClass, const std::vector<uint8_t>& srcClasses)
{
    if (sets.size() <= tgtClass) sets.resize((size_t)tgtClass + 1);
    sets[tgtClass] = srcClasses;
}
void CompatTable::add(uint8_t tgtClass, uint8_t srcClass)
{
    if (sets.size() <= tgtClass) sets.resize((size_t)tgtClass + 1);
    auto& s = sets[tgtClass];
    if (std::find(s.begin(), s.end(), srcClass) == s.end()) s.push_back(srcClass);
}
bool CompatTable::allows(uint8_t tgtClass, uint8_t srcClass) const
{
    if (tgtClass == kUnlabeled || srcClass == kUnlabeled || tgtClass >= sets.size()) return false;
    const auto& s = sets[tgtClass];
    return std::find(s.begin(), s.end(), srcClass) != s.end();
}
std::string CompatTable::describe() const
{
    std::ostringstream o;
    for (size_t c = 0; c < sets.size(); ++c) {
        if (sets[c].empty()) continue;
        o << (o.tellp() > 0 ? " " : "") << c << ":{";
        for (size_t k = 0; k < sets[c].size(); ++k) o << (k ? "," : "") << (int)sets[c][k];
        o << "}";
    }
    return o.str();
}

namespace {

inline Mat4f toMat4f(const Mat4& M) { Mat4f o; for (int c = 0; c < 4; ++c) for (int r = 0; r < 4; ++r) o.at(r, c) = M[c][r]; return o; }
inline Mat4  toMat4 (const Mat4f& M) { Mat4 o(1.0f); for (int c = 0; c < 4; ++c) for (int r = 0; r < 4; ++r) o[c][r] = M.at(r, c); return o; }

inline Vec3 cvToInt(float x, float y, float z) { return Vec3(-x, -y, z); }
inline Mat4 flipMat() { Mat4 F(1.0f); F[0][0] = -1.0f; F[1][1] = -1.0f; return F; }

}

namespace detail {

void CompatTrees::build(const std::vector<Vec3>& positions, const std::vector<uint8_t>& labSrc,
           const CompatTable& compat, const std::vector<uint8_t>& classesPresent)
{
    nCls = compat.maxTargetClass() + 1;
    pts.assign((size_t)nCls, {}); idx.assign((size_t)nCls, {});
    adaptor.clear(); tree.clear(); adaptor.resize((size_t)nCls); tree.resize((size_t)nCls);
    for (uint8_t c : classesPresent) {
        if (c >= nCls) continue;

        for (size_t vi = 0; vi < positions.size(); ++vi) {
            const uint8_t ls = (vi < labSrc.size()) ? labSrc[vi] : kUnlabeled;
            if (!compat.allows(c, ls)) continue;
            pts[c].push_back(positions[vi]);
            idx[c].push_back((int)vi);
        }
        if (pts[c].empty()) continue;
        adaptor[c] = std::make_unique<Reg3DCustom::NanoflannAdaptor>(pts[c]);
        tree[c]    = Reg3DCustom::buildKDTree(*adaptor[c]);
    }
}
int CompatTrees::match(const Vec3& p, uint8_t c, float bound, float* outD2) const
{
    if (c >= nCls || !tree[c]) return -1;
    size_t nn; float d2;
    if (Reg3DCustom::searchKNN1(*tree[c], p, nn, d2) && d2 < bound && nn < idx[c].size()) {
        if (outD2) *outD2 = d2;
        return idx[c][nn];
    }
    return -1;
}

std::vector<uint8_t> classesPresent(const std::vector<uint8_t>& labTgt, const CompatTable& compat)
{
    std::array<bool, 256> present{}; for (uint8_t l : labTgt) present[l] = true;
    std::vector<uint8_t> out;
    for (int cl = 0; cl < 255; ++cl)
        if (present[(size_t)cl] && cl <= compat.maxTargetClass() && !compat.sets[(size_t)cl].empty()) out.push_back((uint8_t)cl);
    return out;
}

Ctx buildCtx(const std::vector<Vec3>& srcAfterJitter, const std::vector<uint8_t>& labSrc,
             const std::vector<Vec3>& tgtVoxel, const std::vector<uint8_t>& labTgt, const Frame& F)
{
    Ctx S;
    if (srcAfterJitter.empty() || tgtVoxel.empty()) return S;
    S.tgt      = tgtVoxel;
    S.base     = srcAfterJitter;
    S.centroid = centroidOf(S.base);
    S.maxDistSq = F.maxDistSqV3R;
    CompatTrees trees;
    trees.build(S.base, labSrc, *F.compat, F.tgtClassesPresent);
    S.tgtToEval.assign(S.tgt.size(), -1);
    const float bound = F.keepFar ? std::numeric_limits<float>::max() : S.maxDistSq;
    int matched = 0; float sumSq = 0.0f;
    for (size_t i = 0; i < S.tgt.size(); ++i) {
        const uint8_t c = (i < labTgt.size()) ? labTgt[i] : kUnlabeled;
        float d2 = 0.0f;
        const int vi = trees.match(S.tgt[i], c, bound, &d2);
        if (vi >= 0) {
            S.tgtToEval[i] = vi; matched++;
            const float d = std::sqrt(d2);
            sumSq += d * d;
        }
    }
    S.initialRmseMm = (matched == 0) ? 0.0f : std::sqrt(sumSq / (float)matched);
    int minOk = (int)(matched * F.minMatchRatio);
    if (minOk < F.minMatchAbs) minOk = F.minMatchAbs;
    S.matchedMin = minOk;
    S.matched = matched;
    return S;
}

void rebuildCtx(Ctx& S, const SrtParams& curBest, const std::vector<uint8_t>& labSrc,
                const std::vector<uint8_t>& labTgt, const Frame& F)
{
    if (S.base.empty() || S.tgt.empty()) return;
    const Mat4 M = buildSrtMatrix(curBest, S.centroid);
    std::vector<Vec3> transformed;
    applySrt(M, S.base, transformed);
    CompatTrees trees;
    trees.build(transformed, labSrc, *F.compat, F.tgtClassesPresent);
    const float bound = F.keepFar ? std::numeric_limits<float>::max() : S.maxDistSq;
    for (size_t i = 0; i < S.tgt.size(); ++i) {
        const uint8_t c = (i < labTgt.size()) ? labTgt[i] : kUnlabeled;
        S.tgtToEval[i] = trees.match(S.tgt[i], c, bound, nullptr);
    }
}

float innerMm(const Ctx& S, std::vector<Vec3>& work, const SrtParams& srt, bool keepFar, int& matched)
{
    const Mat4 M = buildSrtMatrix(srt, S.centroid);
    applySrt(M, S.base, work);
    float sumSq_w = 0.0f, w_sum = 0.0f; int count = 0;
    const size_t T = S.tgt.size();
    for (size_t i = 0; i < T; ++i) {
        const int j = S.tgtToEval[i];
        if (j < 0) continue;
        const Vec3  d  = work[(size_t)j] - S.tgt[i];
        const float sq = glm::dot(d, d);
        if (sq < S.maxDistSq || keepFar) {
            const float w = 1.0f;
            sumSq_w += w * sq;
            w_sum   += w;
            count++;
        }
    }
    matched = count;
    if (count == 0 || w_sum <= 0.0f) return 9.9f;
    return std::sqrt(sumSq_w / w_sum);
}

}

namespace {
using namespace detail;

std::string stopPrefix(const std::string& s) { const size_t c = s.find(':'); return c == std::string::npos ? s : s.substr(0, c); }

}

struct Engine::Impl {
    Settings   set;
    Config     cfg;
    std::string err; bool ok = false;
    float      a0 = 1.0f; double U = 1.0; float sceneDiag = 0.0f; SceneScale sc;
    CompatTable compat; Frame frame;

    std::vector<Vec3> tgt; std::vector<uint8_t> tgtLab;
    std::vector<Vec3> model; std::vector<uint8_t> modelLab;
    std::vector<std::vector<Vec3>> extras;
    Mat4 poseInt = Mat4(1.0f);

    std::vector<Vec3> tgtVoxel; std::vector<uint8_t> labTgtVoxel; bool tgtCached = false;

    uint32_t callIdx = 0; float bestSessionRmseMm = FLT_MAX; bool haveSnap = false;
    std::vector<Vec3> snapModel; std::vector<std::vector<Vec3>> snapExtras; Mat4 snapPose = Mat4(1.0f);
    std::vector<SessionLine> traj; int lastSrcVox = 0, lastTgtVox = 0;

    std::vector<Vec3> accVox, snapAccVox; std::vector<uint8_t> accVoxLab; bool accBuilt = false; long accN = -1;
    double bestSessionE = std::numeric_limits<double>::max();
    struct SrcVox { std::vector<Vec3> pos; std::vector<int> toOrig; std::vector<uint8_t> lab; };

    void voxeliseTarget()
    {
        if (tgtCached) return;
        const float vs = (set.tgtVoxelRatio > 0.0f) ? set.tgtVoxelRatio * sceneDiag : 0.0f;
        CmaesRefine::voxel_downsample_v3(tgt, vs, tgtVoxel);
        labTgtVoxel = CmaesRefineV3R::derive_label_tgt_voxel(tgt, tgtLab, tgtVoxel);
        if (labTgtVoxel.empty()) labTgtVoxel.assign(tgtVoxel.size(), kUnlabeled);
        tgtCached = true;
    }
    SrcVox voxeliseSource(const std::vector<Vec3>& m) const
    {
        SrcVox v;
        const float vs = (set.srcVoxelRatio > 0.0f) ? set.srcVoxelRatio * sceneDiag : 0.0f;
        CmaesRefine::voxel_downsample_v3(m, vs, v.pos);
        v.toOrig = CmaesRefineV3R::build_voxel_to_orig(m, v.pos);
        v.lab    = CmaesRefineV3R::derive_label_src_voxel(modelLab, v.toOrig);
        if (v.lab.empty()) v.lab.assign(v.pos.size(), kUnlabeled);
        return v;
    }
    void accEnsure()
    {
        if (accBuilt) return;
        voxeliseTarget();
        const SrcVox v = voxeliseSource(model);
        accVox = v.pos; accVoxLab = v.lab; snapAccVox = accVox; accBuilt = true;
    }

    double eAccOf(const Mat4* M, long* nOut = nullptr) const
    {
        std::vector<Vec3> moved;
        if (M) { moved = accVox; bake(moved, *M); }
        const std::vector<Vec3>& P = M ? moved : accVox;
        CompatTrees trees;
        trees.build(P, accVoxLab, *frame.compat, frame.tgtClassesPresent);
        double s = 0.0; long n = 0;
        for (size_t i = 0; i < tgtVoxel.size(); ++i) {
            const uint8_t c = (i < labTgtVoxel.size()) ? labTgtVoxel[i] : kUnlabeled;
            float d2 = 0.0f;
            if (trees.match(tgtVoxel[i], c, std::numeric_limits<float>::max(), &d2) >= 0) { s += (double)d2; ++n; }
        }
        if (nOut) *nOut = n;
        return n > 0 ? std::sqrt(s / (double)n) : 9.9;
    }
    SrtParams decode(const double* x) const
    {
        SrtParams s;
        s.tx     = (float)(x[0] * sc.cmaLocalT);
        s.ty     = (float)(x[1] * sc.cmaLocalT);
        s.tz     = (float)(x[2] * sc.cmaLocalT);
        s.rx_deg = (float)(x[3] * set.rxRange);
        s.ry_deg = (float)(x[4] * set.ryRange);
        s.rz_deg = (float)(x[5] * set.rzRange);
        if (!set.optimiseScale)                      s.scale = 1.0f;
        else if (set.scaleParam == ScaleParam::LOG_A) s.scale = (float)std::exp(-x[6] * set.logARange);
        else s.scale = set.scaleLo + (float)((x[6] + 1.0) * 0.5) * (set.scaleHi - set.scaleLo);
        return s;
    }
    UnifiedMetrics phaseMetric() const
    {
        std::vector<float> flat; flat.reserve(model.size() * 3);
        for (const Vec3& v : model) { flat.push_back(v.x); flat.push_back(v.y); flat.push_back(v.z); }
        return unifiedMetricsRmse(flat, tgt, sc.maxDistSqRA);
    }
    static void bake(std::vector<Vec3>& v, const Mat4& M)
    {
        for (Vec3& p : v) { const glm::vec4 q = M * glm::vec4(p, 1.0f); p = Vec3(q); }
    }

    struct RunOut { RunLine line; SrtParams jitter, bestSrt; float bestFullMm = -1.0f; };

    RunOut runOne(int run, const OuterDraw& draw, uint32_t cmaSeed, const SrcVox& sv, double sigmaRun = 1.0) const
    {

        RunOut o;
        o.line.run = run; o.line.isLocal = draw.isLocal; o.line.cmaSeed = cmaSeed; o.line.sigma0 = draw.sigma0; o.jitter = draw.jitter;
        const Vec3 cj = centroidOf(sv.pos);
        const Mat4 Mj = buildSrtMatrix(draw.jitter, cj);
        std::vector<Vec3> after; applySrt(Mj, sv.pos, after);
        Ctx S = buildCtx(after, sv.lab, tgtVoxel, labTgtVoxel, frame);
        if (S.base.empty() || S.tgt.empty()) { o.line.inner = 9.9f; o.line.stop = "EmptyContext"; return o; }
        double lb[kDim], ub[kDim], x0[kDim];
        for (int d = 0; d < kDim; ++d) { lb[d] = -1.0; ub[d] = 1.0; x0[d] = 0.0; }
        cmaes_t* evo = cmaes_init(kDim, x0, draw.sigma0, set.lambda, lb, ub);
        if (cmaSeed != 0) cmaes_set_seed(evo, (unsigned)cmaSeed);
        double best_x[kDim] = {0, 0, 0, 0, 0, 0, 0};
        float  best = (float)((double)S.initialRmseMm / U);
        if (set.scalePriorKappaMm > 0) best = (float)(((double)S.initialRmseMm + scalePen(sigmaRun)) / U);
        std::vector<Vec3> work;
        const char* stop = nullptr;
        for (int gen = 0; gen < set.maxgen && !stop; ++gen) {
            double** pop = cmaes_SamplePopulation(evo);
            std::vector<double> fval((size_t)evo->lambda);
            for (int k = 0; k < evo->lambda; ++k) {
                const SrtParams srt = decode(pop[k]);
                int m = 0;
                const float r = innerMm(S, work, srt, frame.keepFar, m);
                const bool bad = (m < S.matchedMin) || (r == 0.0f);
                fval[(size_t)k] = bad ? (double)set.penaltyValue : (double)r / U;
                if (!bad && set.scalePriorKappaMm > 0) fval[(size_t)k] += scalePen(sigmaRun * (double)srt.scale) / U;
                if (fval[(size_t)k] < best) { best = (float)fval[(size_t)k]; for (int d = 0; d < kDim; ++d) best_x[d] = pop[k][d]; }
            }
            cmaes_UpdateDistribution(evo, fval.data());
            if (gen > 0 && gen % set.updateInterval == 0) rebuildCtx(S, decode(best_x), sv.lab, labTgtVoxel, frame);
            stop = cmaes_TestForTermination(evo, set.maxgen, set.tolfun, set.tolx);
        }
        o.line.gens = evo->gen; o.line.stop = stop ? stop : "MaxGen";
        cmaes_exit(evo);
        o.bestSrt = decode(best_x);
        o.line.inner = best; o.line.innerMm = (float)((double)best * U);
        return o;
    }

    SessionLine session()
    {
        const auto t0 = std::chrono::steady_clock::now();
        SessionLine L;
        L.callIdx = callIdx; L.session = (int)callIdx + 1;
        SessionSeeds seeds = sessionSeeds(set.trialSeed, callIdx); seeds.cmaBase += set.cmaSeedOffset;
        L.outerSeed = seeds.outerSeed; L.cmaBase = seeds.cmaBase;

        const UnifiedMetrics before = phaseMetric();
        L.rmseBeforeMm = before.rmse; L.rmseBefore = (float)((double)before.rmse / U); L.matchedBefore = before.count;

        voxeliseTarget();
        const SrcVox sv = voxeliseSource(model);
        L.srcVoxels = (int)sv.pos.size(); L.tgtVoxels = (int)tgtVoxel.size();
        lastSrcVox = L.srcVoxels; lastTgtVox = L.tgtVoxels;
        accEnsure(); long nB6 = 0; const double eB6 = eAccOf(nullptr, &nB6);
        if (accN < 0) accN = nB6; else if (nB6 != accN) std::printf("[MM] WARNING E_acc N %ld != %ld\n", nB6, accN);
        L.eAccBefore = eB6; L.eAccN = nB6;
        if (set.verbose)
            std::cout << "[MM] session " << L.session << "  outer=" << L.outerSeed << " base=" << L.cmaBase
                      << "  rmse_before=" << std::setprecision(7) << L.rmseBefore << " (" << L.rmseBeforeMm << " mm)  matched=" << before.count
                      << "  voxel src=" << L.srcVoxels << " tgt=" << L.tgtVoxels << std::endl;

        auto draws = bipopOuterRng(seeds.outerSeed, sc, cfg);
        if (!set.optimiseScale) for (auto& d : draws) d.jitter.scale = 1.0f;
        const double sigma0 = set.scalePriorKappaMm > 0 ? (double)Pose7::fromMatrix(poseInt).s : 1.0;
        std::array<RunOut, kNumStarts> runs;
        const int nThreads = set.parallelRuns ? std::max(1, std::min(kNumStarts, omp_get_max_threads())) : 1;
        #pragma omp parallel for schedule(dynamic, 1) num_threads(nThreads)
        for (int run = 0; run < kNumStarts; ++run)
            runs[(size_t)run] = runOne(run, draws[(size_t)run], seeds.cmaSeed(run), sv, sigma0 * (double)draws[(size_t)run].jitter.scale);

        if (set.fullRmseThreads > 0) omp_set_num_threads(set.fullRmseThreads);
        std::vector<std::pair<float, int>> rank(kNumStarts);
        for (int i = 0; i < kNumStarts; ++i) rank[(size_t)i] = { runs[(size_t)i].line.inner, i };
        std::partial_sort(rank.begin(), rank.begin() + kNumStarts, rank.end());
        float bestFullMm = before.rmse; int bestRun = -1; double bestE6 = eB6;
        const bool pr = set.scalePriorKappaMm > 0; double bestScore = pr ? (double)before.rmse + scalePen(sigma0) : 0.0;
        for (int ki = 0; ki < kNumStarts; ++ki) {
            RunOut& r = runs[(size_t)rank[(size_t)ki].second];
            r.bestFullMm = computeFullRmseLocal(r.jitter, r.bestSrt, sv.pos, model, tgt, sc.maxDistSqV3R);
            r.line.full = (float)((double)r.bestFullMm / U);
            const Mat4 Mr6 = composeFinalMatrix(r.jitter, r.bestSrt, sv.pos);
            const double eR6 = eAccOf(&Mr6); r.line.eAccMm = eR6;
            r.line.improved = eR6 < eB6;
            if (sigmaOutOfRange(Mr6)) { r.line.improved = false; continue; }
            if (pr) {
                const double sc = (double)r.bestFullMm + scalePen((double)Pose7::fromMatrix(composeFinalMatrix(r.jitter, r.bestSrt, sv.pos) * poseInt).s);
                r.line.improved = sc < (double)before.rmse + scalePen(sigma0);
                if (sc < bestScore) { bestScore = sc; bestFullMm = r.bestFullMm; bestRun = rank[(size_t)ki].second; }
                continue;
            }
            if (eR6 < bestE6) { bestE6 = eR6; bestFullMm = r.bestFullMm; bestRun = rank[(size_t)ki].second; }
        }
        L.bestRun = bestRun; L.bestFullMm = bestFullMm; L.bestFull = (float)((double)bestFullMm / U);
        L.improved = bestRun >= 0;
        for (int i = 0; i < kNumStarts; ++i) { L.runs[(size_t)i] = runs[(size_t)i].line; L.totalGens += runs[(size_t)i].line.gens; }
        if (set.verbose) {
            for (int i = 0; i < kNumStarts; ++i) {
                const RunLine& r = L.runs[(size_t)i];
                std::cout << "[MM] Run " << (i + 1) << "/10  " << (r.isLocal ? "Local " : "Global") << "  sigma0=" << std::fixed << std::setprecision(4) << r.sigma0
                          << "  cma_seed=" << r.cmaSeed << "  inner=" << std::setprecision(6) << r.inner << "  full=" << r.full
                          << (r.improved ? "  [+]" : "  [-]") << "  gens=" << r.gens << "  stop=" << stopPrefix(r.stop) << std::defaultfloat << "\n";
            }
        }

        if (L.improved && bestRun >= 0) {
            const RunOut& b = runs[(size_t)bestRun];
            const Mat4 M = composeFinalMatrix(b.jitter, b.bestSrt, sv.pos);
            bake(model, M);
            for (auto& e : extras) bake(e, M);
            bake(accVox, M);
            poseInt = M * poseInt;
        }

        const UnifiedMetrics after = phaseMetric();
        L.rmseAfterMm = after.rmse; L.rmseAfter = (float)((double)after.rmse / U); L.matchedAfter = after.count;
        const double eA6 = eAccOf(nullptr); L.eAccAfter = eA6;
        callIdx++;

        if (pr) {
            const float gs = (float)((double)after.rmse + scalePen((double)Pose7::fromMatrix(poseInt).s));
            L.accepted = (gs <= bestSessionScore); if (L.accepted) bestSessionScore = gs;
        } else
        L.accepted = (eA6 <= bestSessionE);
        if (L.accepted) { bestSessionRmseMm = after.rmse; bestSessionE = eA6; snapModel = model; snapExtras = extras; snapPose = poseInt; haveSnap = true; snapAccVox = accVox; }
        else if (haveSnap) { model = snapModel; extras = snapExtras; poseInt = snapPose; accVox = snapAccVox; }
        L.sigmaKept = (double)Pose7::fromMatrix(poseInt).s;
        L.eAccState = haveSnap ? bestSessionE : eA6;
        std::printf("[MM] session %d E_acc %.9g -> %.9g mm (N %ld)%s%s\n", L.session, eB6, eA6, nB6, L.improved ? "  improved" : "", L.accepted ? "  accepted" : "  rejected");
        L.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (set.verbose)
            std::cout << std::defaultfloat << std::setprecision(6) << "[MM] Best: " << L.rmseBefore << " -> " << L.rmseAfter
                      << " (" << L.rmseBeforeMm << " -> " << L.rmseAfterMm << " mm)  best_run="
                      << (bestRun < 0 ? std::string("none") : std::to_string(bestRun + 1)) << "  total_gens=" << L.totalGens
                      << (L.improved ? "  [IMPROVED]" : "  [NO CHANGE]") << (L.accepted ? "" : "  [REJECTED -> reverted]")
                      << "  " << std::fixed << std::setprecision(2) << L.seconds << " s" << std::defaultfloat << std::endl;
        traj.push_back(L);
        return L;
    }

    ExtraHook hook;
    std::vector<ExtraLine> extraTraj;
    bool termMoved = false;

    struct HookStats { long evals = 0; double sec = 0; };
    double termAt(const Mat4& ctToInt, int slot, HookStats& st) const
    {
        const auto t0 = std::chrono::steady_clock::now();
        double d = hook.term->eval(toMat4f(flipMat() * ctToInt), slot);
        if (hook.add) d = d + hook.add->eval(toMat4f(flipMat() * ctToInt), slot);
        st.evals++; st.sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return d;
    }
    SrtParams decodeK(const double* x, bool freezeScale) const
    {
        SrtParams s = decode(x);
        if (freezeScale) s.scale = 1.0f;
        return s;
    }
    struct RunOutH { RunOut o; HookStats st; };

    RunOutH runOneHook(int run, const OuterDraw& draw, uint32_t cmaSeed, const SrcVox& sv, SessionKind kind, double rmse0, double d0) const
    {
        RunOutH R; RunOut& o = R.o;
        const bool extraOnly = (kind == SessionKind::EXTRA);
        const bool sum3d = (kind == SessionKind::SUM3D);
        o.line.run = run; o.line.isLocal = draw.isLocal; o.line.cmaSeed = cmaSeed; o.line.sigma0 = draw.sigma0; o.jitter = draw.jitter;
        const Vec3 cj = centroidOf(sv.pos);
        const Mat4 Mj = buildSrtMatrix(draw.jitter, cj);
        std::vector<Vec3> after; applySrt(Mj, sv.pos, after);
        const Mat4 MjP = Mj * poseInt;
        Ctx S;
        if (extraOnly) { S.base = after; S.centroid = centroidOf(after); }
        else {
            S = buildCtx(after, sv.lab, tgtVoxel, labTgtVoxel, frame);
            if (S.base.empty() || S.tgt.empty()) { o.line.inner = 9.9f; o.line.stop = "EmptyContext"; return R; }
        }
        double lb[kDim], ub[kDim], x0[kDim];
        for (int d = 0; d < kDim; ++d) { lb[d] = -1.0; ub[d] = 1.0; x0[d] = 0.0; }
        cmaes_t* evo = cmaes_init(kDim, x0, draw.sigma0, set.lambda, lb, ub);
        if (cmaSeed != 0) cmaes_set_seed(evo, (unsigned)cmaSeed);
        double best_x[kDim] = {0, 0, 0, 0, 0, 0, 0};
        const double dStart = termAt(MjP, run, R.st);
        float best = extraOnly ? (float)(dStart / d0)
                   : (sum3d ? (float)(((double)S.initialRmseMm + dStart) / U)
                            : (float)((double)S.initialRmseMm / rmse0 + dStart / d0));
        std::vector<Vec3> work;
        const char* stop = nullptr;
        for (int gen = 0; gen < set.maxgen && !stop; ++gen) {
            double** pop = cmaes_SamplePopulation(evo);
            std::vector<double> fval((size_t)evo->lambda);
            for (int k = 0; k < evo->lambda; ++k) {
                const SrtParams srt = decodeK(pop[k], extraOnly);
                double f;
                if (extraOnly) {
                    f = termAt(buildSrtMatrix(srt, S.centroid) * MjP, run, R.st) / d0;
                } else {
                    int m = 0;
                    const float r = innerMm(S, work, srt, frame.keepFar, m);
                    const bool bad = (m < S.matchedMin) || (r == 0.0f);
                    if (sum3d) f = bad ? (double)set.penaltyValue : ((double)r + termAt(buildSrtMatrix(srt, S.centroid) * MjP, run, R.st)) / U;
                    else
                    f = bad ? (double)set.penaltyValue : (double)r / rmse0 + termAt(buildSrtMatrix(srt, S.centroid) * MjP, run, R.st) / d0;
                }
                fval[(size_t)k] = f;
                if (f < best) { best = (float)f; for (int d = 0; d < kDim; ++d) best_x[d] = pop[k][d]; }
            }
            cmaes_UpdateDistribution(evo, fval.data());
            if (!extraOnly && gen > 0 && gen % set.updateInterval == 0) rebuildCtx(S, decodeK(best_x, false), sv.lab, labTgtVoxel, frame);
            stop = cmaes_TestForTermination(evo, set.maxgen, set.tolfun, set.tolx);
        }
        o.line.gens = evo->gen; o.line.stop = stop ? stop : "MaxGen";
        cmaes_exit(evo);
        o.bestSrt = decodeK(best_x, extraOnly);
        o.line.inner = best; o.line.innerMm = 0.0f;
        return R;
    }

    mutable double profLs[3] = {0, 0, 0};
    mutable double profG[3] = {0, 0, 0}; mutable double profS = 0;
    mutable bool gpuTargetsSet = false;
    double scalePen(double s) const { const double q = std::log(s) / std::log(1.1); return set.scalePriorKappaMm * q * q; }
    float bestSessionScore = FLT_MAX;
    mutable long sigmaRangeRej = 0;
    bool sigmaOutOfRange(const Mat4& M) const { if (!(set.sigmaTotalHi > 0)) return false; const double s = Pose7::fromMatrix(M * poseInt).s; const bool out = s < set.sigmaTotalLo || s > set.sigmaTotalHi; if (out) ++sigmaRangeRej; return out; }
    mutable long gpuChecked = 0, gpuMismatch = 0, gpuFallback = 0;
    static bool envOn(const char* name) { const char* e = std::getenv(name); return !(e && std::strcmp(e, "0") == 0); }

    mutable bool nnCloudSet = false; mutable std::vector<Vec3> nnBase; mutable long nnCheckPts = 0, nnCheckBad = 0, nnCheckVal = 0, nnCheckValBad = 0;

    bool gpuMode() const { return hook.gpu && hook.combine == Combine::SUM3D; }
    bool fullDetMode() const { return gpuMode() || (std::getenv("CMDR_FULLRMSE_DET") && std::strcmp(std::getenv("CMDR_FULLRMSE_DET"), "1") == 0); }
    mutable bool nnBroken = false, gpuBroken = false;
    bool nnOn() const { return gpuMode() && !nnBroken && envOn("CMDR_GPU_NN"); }
    bool nnFail(const char* what) const { nnBroken = true; nnBase.clear(); std::printf("[GPU] 1-NN: %s failed -> CPU from here on\n", what); return false; }
    bool nnEnsure() const
    {
        if (!nnCloudSet) {
            std::vector<float> f; f.reserve(tgt.size() * 3);
            for (const Vec3& v : tgt) { f.push_back(v.x); f.push_back(v.y); f.push_back(v.z); }
            if (!hook.gpu->nnSetCloud(f)) return nnFail("nnSetCloud");
            nnCloudSet = true;
        }
        if (nnBase.size() != model.size() || std::memcmp(nnBase.data(), model.data(), model.size() * sizeof(Vec3)) != 0) {
            std::vector<float> f; f.reserve(model.size() * 3);
            for (const Vec3& v : model) { f.push_back(v.x); f.push_back(v.y); f.push_back(v.z); }
            const double R = std::sqrt((double)std::max(sc.maxDistSqRA, sc.maxDistSqV3R)) / 0.75;
            if (!hook.gpu->nnSetBase(f, R)) return nnFail("nnSetBase");
            nnBase = model;
        }
        return true;
    }
    static std::vector<float> flat3(const std::vector<Vec3>& v) { std::vector<float> f; f.reserve(v.size() * 3); for (const Vec3& p : v) { f.push_back(p.x); f.push_back(p.y); f.push_back(p.z); } return f; }
    bool nnCheckOn() const { return std::getenv("CMDR_GPU_CHECK") != nullptr; }

    void nnCheckPoints(const std::vector<Vec3>& pts, const std::vector<float>& d2, float maxDistSq) const
    {
        auto cloud = std::make_shared<Reg3DCustom::PointCloud>();
        for (const Vec3& v : pts) cloud->addPoint(v);
        Reg3DCustom::NanoflannAdaptor adaptor(cloud->points);
        auto tree = Reg3DCustom::buildKDTree(adaptor);
        long bad = 0;
        #pragma omp parallel for schedule(static) reduction(+:bad)
        for (long i = 0; i < (long)tgt.size(); ++i) {
            size_t nn; float c = 0; Reg3DCustom::searchKNN1(*tree, tgt[(size_t)i], nn, c);
            const bool ci = c < maxDistSq, gi = d2[(size_t)i] < maxDistSq;
            if (ci != gi || (ci && std::memcmp(&c, &d2[(size_t)i], 4) != 0)) ++bad;
        }
        nnCheckPts += (long)tgt.size(); nnCheckBad += bad;
    }
    UnifiedMetrics phaseMetricHook() const
    {
        if (nnOn() && nnEnsure()) {
            std::vector<float> d2;
            std::array<double, 16> I4{}; I4[0] = I4[5] = I4[10] = I4[15] = 1.0;
            const float mx = std::max(sc.maxDistSqRA, sc.maxDistSqV3R);
            if (!hook.gpu->nnQuery(I4, flat3(model), mx, d2)) nnFail("nnQuery");
            else {
                const UnifiedMetrics g = metricsFromD2(d2, sc.maxDistSqRA);
                if (nnCheckOn()) {
                    nnCheckPoints(model, d2, mx);
                    const UnifiedMetrics c = phaseMetric(); ++nnCheckVal;
                    if (std::memcmp(&c.rmse, &g.rmse, 4) != 0 || c.count != g.count || std::memcmp(&c.avg, &g.avg, 4) != 0 || std::memcmp(&c.max, &g.max, 4) != 0) ++nnCheckValBad;
                }
                return g;
            }
        }
        if (!envOn("CMDR_SPEEDUP_D")) return phaseMetric();
        std::vector<float> flat; flat.reserve(model.size() * 3);
        for (const Vec3& v : model) { flat.push_back(v.x); flat.push_back(v.y); flat.push_back(v.z); }
        return unifiedMetricsRmsePar(flat, tgt, sc.maxDistSqRA, omp_get_max_threads());
    }
    bool lockstepOk(SessionKind kind) const
    {
        return kind == SessionKind::SUM3D && set.parallelRuns && envOn("CMDR_SPEEDUP_A")
            && (dynamic_cast<const line3d::Line3dTerm*>(hook.term.get()) != nullptr
                || hook.term->hasBatch()
                || (hook.add && hook.add->hasBatch()));
    }
    std::array<RunOutH, kNumStarts> runAllHookLockstep(const std::array<OuterDraw, kNumStarts>& draws, const SessionSeeds& seeds,
                                                       const SrcVox& sv, SessionKind kind, double rmse0, double d0) const
    {
        const bool extraOnly = (kind == SessionKind::EXTRA);
        const bool sum3d = (kind == SessionKind::SUM3D);
        struct RunState {
            RunOutH R; Ctx S; Mat4 MjP = Mat4(1.0f); cmaes_t* evo = nullptr;
            double best_x[kDim] = {0, 0, 0, 0, 0, 0, 0}; float best = 0.0f; const char* stop = nullptr; int gen = 0; bool live = false;
            double** pop = nullptr; std::vector<double> fval; bool rebuilt = false;
        };
        std::array<RunState, kNumStarts> rs;
        const int nThreads = std::max(1, omp_get_max_threads());
        auto tl = std::chrono::steady_clock::now();
        auto lapL = [&](int i) { const auto n = std::chrono::steady_clock::now(); profLs[i] += std::chrono::duration<double>(n - tl).count(); tl = n; };

        #pragma omp parallel for schedule(dynamic, 1) num_threads(std::min(kNumStarts, nThreads))
        for (int run = 0; run < kNumStarts; ++run) {
            RunState& q = rs[(size_t)run]; RunOut& o = q.R.o; const OuterDraw& draw = draws[(size_t)run]; const uint32_t cmaSeed = seeds.cmaSeed(run);
            o.line.run = run; o.line.isLocal = draw.isLocal; o.line.cmaSeed = cmaSeed; o.line.sigma0 = draw.sigma0; o.jitter = draw.jitter;
            const Vec3 cj = centroidOf(sv.pos);
            const Mat4 Mj = buildSrtMatrix(draw.jitter, cj);
            std::vector<Vec3> after; applySrt(Mj, sv.pos, after);
            q.MjP = Mj * poseInt;
            if (extraOnly) { q.S.base = after; q.S.centroid = centroidOf(after); }
            else {
                q.S = buildCtx(after, sv.lab, tgtVoxel, labTgtVoxel, frame);
                if (q.S.base.empty() || q.S.tgt.empty()) { o.line.inner = 9.9f; o.line.stop = "EmptyContext"; continue; }
            }
            double lb[kDim], ub[kDim], x0[kDim];
            for (int d = 0; d < kDim; ++d) { lb[d] = -1.0; ub[d] = 1.0; x0[d] = 0.0; }
            q.evo = cmaes_init(kDim, x0, draw.sigma0, set.lambda, lb, ub);
            if (cmaSeed != 0) cmaes_set_seed(q.evo, (unsigned)cmaSeed);
            const double dStart = termAt(q.MjP, run, q.R.st);
            q.best = extraOnly ? (float)(dStart / d0)
                   : (sum3d ? (float)(((double)q.S.initialRmseMm + dStart) / U) : (float)((double)q.S.initialRmseMm / rmse0 + dStart / d0));
            q.live = true;
        }

        const auto* l3 = dynamic_cast<const line3d::Line3dTerm*>(hook.term.get());

        bool genGpu = sum3d && l3 && hook.gpu && !gpuBroken && envOn("CMDR_GPU_GEN");
        auto gpuFail = [&](const char* what) { gpuBroken = true; genGpu = false; std::printf("[GPU] generation evaluator: %s failed -> CPU from here on (same values)\n", what); };
        if (genGpu) {
            if (!gpuTargetsSet) {
                std::vector<float> tf; tf.reserve(tgtVoxel.size() * 3);
                for (const Vec3& v : tgtVoxel) { tf.push_back(v.x); tf.push_back(v.y); tf.push_back(v.z); }
                if (hook.gpu->setTargets(tf)) gpuTargetsSet = true; else gpuFail("setTargets");
            }
            for (int run = 0; run < kNumStarts && genGpu; ++run) {
                const RunState& q = rs[(size_t)run];
                if (!q.live) continue;
                std::vector<float> bf; bf.reserve(q.S.base.size() * 3);
                for (const Vec3& v : q.S.base) { bf.push_back(v.x); bf.push_back(v.y); bf.push_back(v.z); }
                if (!hook.gpu->setRun(run, bf, q.S.maxDistSq, frame.keepFar) || !hook.gpu->setTgtToEval(run, q.S.tgtToEval)) gpuFail("setRun");
            }
        }
        const bool genCheck = genGpu && std::getenv("CMDR_GPU_CHECK") != nullptr;
        lapL(0);
        const bool batchTerm = !genGpu && sum3d && l3 && l3->hasBackend() && envOn("CMDR_SPEEDUP_C");

        const bool batchHook = !genGpu && !batchTerm && sum3d && !l3 && (hook.term->hasBatch() || (hook.add && hook.add->hasBatch()));
        std::vector<std::vector<Vec3>> work((size_t)nThreads);
        struct Task { int run, k; };
        std::vector<Task> tasks; std::vector<HookStats> tst;
        std::vector<int> active;
        for (;;) {
            active.clear();
            for (int run = 0; run < kNumStarts; ++run) { RunState& q = rs[(size_t)run]; if (q.live && q.gen < set.maxgen && !q.stop) active.push_back(run); }
            if (active.empty()) break;
            const auto ts0 = std::chrono::steady_clock::now();
            #pragma omp parallel for schedule(dynamic, 1) num_threads(std::min((int)active.size(), nThreads))
            for (int ai = 0; ai < (int)active.size(); ++ai) { RunState& q = rs[(size_t)active[(size_t)ai]]; q.pop = cmaes_SamplePopulation(q.evo); q.fval.assign((size_t)q.evo->lambda, 0.0); }
            profS += std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();
            tasks.clear();
            for (int run : active) for (int k = 0; k < rs[(size_t)run].evo->lambda; ++k) tasks.push_back({run, k});
            tst.assign(tasks.size(), HookStats());
            if (genGpu) {

                const size_t nTk = tasks.size();
                std::vector<GenTask> gt(nTk); std::vector<mm::Mat4f> lpose(nTk);
                for (long ti = 0; ti < (long)nTk; ++ti) {
                    const Task tk = tasks[(size_t)ti]; const RunState& q = rs[(size_t)tk.run];
                    const SrtParams srt = decodeK(q.pop[tk.k], extraOnly);
                    const Mat4 Mi = buildSrtMatrix(srt, q.S.centroid);
                    GenTask& g = gt[(size_t)ti]; g.run = tk.run;
                    for (int c = 0; c < 4; ++c) for (int r = 0; r < 4; ++r) g.M[(size_t)(c * 4 + r)] = Mi[c][r];
                    lpose[(size_t)ti] = toMat4f(flipMat() * (Mi * q.MjP));
                    line3d::PoseInv P; double sc = 0;
                    g.line = l3->poseOf(lpose[(size_t)ti], P, sc);
                    if (g.line) { for (int e = 0; e < 9; ++e) g.Ai[(size_t)e] = P.Ai[e]; for (int r = 0; r < 3; ++r) g.t[(size_t)r] = P.t[r]; g.s = sc; }
                }
                std::vector<GenResult> gr;
                const auto tb0 = std::chrono::steady_clock::now();
                profG[0] += std::chrono::duration<double>(tb0 - tl).count();

                static const int cpuShareEnv = std::getenv("CMDR_CPU_SHARE") ? std::atoi(std::getenv("CMDR_CPU_SHARE")) : 0;
                size_t nCpu = std::min(nTk, (size_t)std::max(0, cpuShareEnv)), nGpu = nTk - nCpu;
                std::vector<double> cpuF(nTk, 0.0); std::vector<int> cpuM(nTk, 0); std::vector<float> cpuR(nTk, 0.0f);

                auto cpuEval = [&](size_t c, size_t ti, std::vector<Vec3>& wk) {
                    const Task tk = tasks[ti]; const RunState& q = rs[(size_t)tk.run];
                    const SrtParams srt = decodeK(q.pop[tk.k], extraOnly);
                    int m = 0; const float r = innerMm(q.S, wk, srt, frame.keepFar, m);
                    cpuR[c] = r; cpuM[c] = m;
                    if (!((m < q.S.matchedMin) || (r == 0.0f))) cpuF[c] = hook.term->eval(lpose[ti], tk.run);
                };
                bool gok = true;

                static const bool silOverlap = std::getenv("CMDR_SIL3D_OVERLAP") && std::strcmp(std::getenv("CMDR_SIL3D_OVERLAP"), "1") == 0;
                std::vector<double> silD(hook.add ? nTk : 0, 0.0); std::atomic<size_t> nextSil{0};
                auto silDrain = [&]() { for (size_t c; (c = nextSil.fetch_add(1)) < silD.size(); ) silD[c] = hook.add->eval(lpose[c], tasks[c].run); };
                if (nCpu == 0 && hook.add && silOverlap && !hook.add->hasBatch()) {
                    #pragma omp parallel num_threads(std::max(2, nThreads))
                    {
                        if (omp_get_thread_num() == 0) gok = hook.gpu->evaluate(gt, gr);
                        silDrain();
                    }
                } else
                if (nCpu == 0) gok = hook.gpu->evaluate(gt, gr);
                else {
                    std::vector<GenTask> gtG(gt.begin(), gt.begin() + (long)nGpu);
                    std::atomic<size_t> next{0};
                    #pragma omp parallel num_threads(std::max(2, std::min(nThreads, (int)nCpu + 1)))
                    {
                        std::vector<Vec3> wk;
                        if (omp_get_thread_num() == 0 && nGpu) gok = hook.gpu->evaluate(gtG, gr);

                        for (size_t c; (c = next.fetch_add(1)) < nCpu; ) cpuEval(c, nGpu + c, wk);
                    }
                    gr.resize(nTk);
                }
                if (!gok) {
                    gpuFail("evaluate");
                    nCpu = nTk; nGpu = 0; gr.assign(nTk, GenResult());
                    #pragma omp parallel num_threads(nThreads)
                    {
                        std::vector<Vec3> wk;
                        #pragma omp for schedule(dynamic, 1)
                        for (long ti = 0; ti < (long)nTk; ++ti) cpuEval((size_t)ti, (size_t)ti, wk);
                    }
                }

                std::vector<float> rv(nTk, 0.0f); std::vector<int> mv(nTk, 0); std::vector<unsigned char> badv(nTk, 0);
                for (size_t ti = 0; ti < nTk; ++ti) {
                    const RunState& q = rs[(size_t)tasks[ti].run]; const GenResult& R = gr[ti];
                    const bool onCpu = ti >= nGpu;

                    const float wsum = (float)R.count;
                    rv[ti] = onCpu ? cpuR[ti - nGpu] : ((R.count == 0 || wsum <= 0.0f) ? 9.9f : std::sqrt(R.sumSq / wsum));
                    mv[ti] = onCpu ? cpuM[ti - nGpu] : R.count;
                    badv[ti] = ((mv[ti] < q.S.matchedMin) || (rv[ti] == 0.0f)) ? 1 : 0;
                }
                if (hook.add && nextSil.load() < silD.size()) {
                    std::vector<size_t> idx; std::vector<mm::Mat4f> np;
                    for (size_t ti = 0; ti < nTk; ++ti) if (!badv[ti]) { idx.push_back(ti); np.push_back(lpose[ti]); }
                    bool done = idx.empty();
                    if (!done && hook.add->hasBatch()) {

                        std::vector<double> sv;
                        if (hook.add->evalBatch(np, sv) && sv.size() == np.size()) { for (size_t j = 0; j < idx.size(); ++j) silD[idx[j]] = sv[j]; done = true; }
                    }
                    if (!done) {
                        #pragma omp parallel for schedule(dynamic, 1) num_threads(nThreads)
                        for (long j = 0; j < (long)idx.size(); ++j) silD[idx[(size_t)j]] = hook.add->eval(lpose[idx[(size_t)j]], tasks[idx[(size_t)j]].run);
                    }
                }
                const double tb = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
                profG[1] += tb;
                long nTerm = 0;
                for (size_t ti = 0; ti < nTk; ++ti) {
                    const Task tk = tasks[ti]; RunState& q = rs[(size_t)tk.run]; const GenResult& R = gr[ti];
                    const bool onCpu = ti >= nGpu;
                    const float r = rv[ti];
                    const int m = mv[ti];
                    const bool bad = badv[ti] != 0;
                    double D = 0.0;
                    if (!bad) {
                        ++nTerm; tst[ti].evals++;
                        if (onCpu) D = cpuF[ti - nGpu];
                        else if (!gt[ti].line) { D = 0.0; l3->countEvals(1); }
                        else if (R.lineFallback) { D = hook.term->eval(lpose[ti], tk.run); ++gpuFallback; }
                        else { D = l3->rmseFromSums(R.lineSum); l3->countEvals(1); }
                        if (hook.add) D = D + silD[ti];
                    }
                    q.fval[(size_t)tk.k] = bad ? (double)set.penaltyValue : ((double)r + D) / U;
                    if (genCheck) {
                        std::vector<Vec3> wk; int mc = 0;
                        const SrtParams srt = decodeK(q.pop[tk.k], extraOnly);
                        const float rc = innerMm(q.S, wk, srt, frame.keepFar, mc);
                        double fc;
                        const bool badc = (mc < q.S.matchedMin) || (rc == 0.0f);
                        if (badc) fc = (double)set.penaltyValue;
                        else { HookStats dummy; fc = ((double)rc + termAt(buildSrtMatrix(srt, q.S.centroid) * q.MjP, tk.run, dummy)) / U; }
                        ++gpuChecked;
                        if (std::memcmp(&fc, &q.fval[(size_t)tk.k], sizeof(double)) != 0 || mc != m) {
                            if (gpuMismatch < 5) std::printf("[GPU check] mismatch run %d k %d: cpu f %.17g m %d  gpu f %.17g m %d (r cpu %.9g gpu %.9g)\n", tk.run, tk.k, fc, mc, q.fval[(size_t)tk.k], m, rc, r);
                            ++gpuMismatch;
                        }
                    }
                }
                for (size_t ti = 0; ti < nTk; ++ti) if (tst[ti].evals) tst[ti].sec = nTerm ? tb / (double)nTerm : 0.0;
                profG[2] += std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count() - tb;
            } else
            if (batchTerm) {

                std::vector<float> rr(tasks.size(), 0.0f); std::vector<unsigned char> bad(tasks.size(), 0);
                std::vector<mm::Mat4f> pose(tasks.size());
                #pragma omp parallel for schedule(dynamic, 4) num_threads(nThreads)
                for (long ti = 0; ti < (long)tasks.size(); ++ti) {
                    const Task tk = tasks[(size_t)ti]; RunState& q = rs[(size_t)tk.run];
                    std::vector<Vec3>& wk = work[(size_t)omp_get_thread_num()];
                    const SrtParams srt = decodeK(q.pop[tk.k], extraOnly);
                    int m = 0;
                    rr[(size_t)ti] = innerMm(q.S, wk, srt, frame.keepFar, m);
                    bad[(size_t)ti] = ((m < q.S.matchedMin) || (rr[(size_t)ti] == 0.0f)) ? 1 : 0;
                    if (!bad[(size_t)ti]) pose[(size_t)ti] = toMat4f(flipMat() * (buildSrtMatrix(srt, q.S.centroid) * q.MjP));
                }
                std::vector<mm::Mat4f> need; std::vector<size_t> needIdx;
                for (size_t ti = 0; ti < tasks.size(); ++ti) if (!bad[ti]) { need.push_back(pose[ti]); needIdx.push_back(ti); }
                std::vector<double> dv;
                const auto tb0 = std::chrono::steady_clock::now();
                if (!need.empty()) hook.term->evalBatch(need, dv);
                if (hook.add && !need.empty()) {
                    std::vector<double> sv2(need.size(), 0.0);
                    #pragma omp parallel for schedule(dynamic, 1) num_threads(nThreads)
                    for (long j = 0; j < (long)need.size(); ++j) sv2[(size_t)j] = hook.add->eval(need[(size_t)j], tasks[needIdx[(size_t)j]].run);
                    for (size_t j = 0; j < need.size(); ++j) dv[j] = dv[j] + sv2[j];
                }
                const double tb = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
                std::vector<double> dd(tasks.size(), 0.0);
                for (size_t j = 0; j < needIdx.size(); ++j) { dd[needIdx[j]] = dv[j]; tst[needIdx[j]].evals++; tst[needIdx[j]].sec += tb / (double)needIdx.size(); }
                for (size_t ti = 0; ti < tasks.size(); ++ti) {
                    const Task tk = tasks[ti]; RunState& q = rs[(size_t)tk.run];
                    q.fval[(size_t)tk.k] = bad[ti] ? (double)set.penaltyValue : ((double)rr[ti] + dd[ti]) / U;
                }
            } else
            if (batchHook) {

                std::vector<float> rr(tasks.size(), 0.0f); std::vector<unsigned char> bad(tasks.size(), 0);
                std::vector<mm::Mat4f> pose(tasks.size());
                #pragma omp parallel for schedule(dynamic, 4) num_threads(nThreads)
                for (long ti = 0; ti < (long)tasks.size(); ++ti) {
                    const Task tk = tasks[(size_t)ti]; RunState& q = rs[(size_t)tk.run];
                    std::vector<Vec3>& wk = work[(size_t)omp_get_thread_num()];
                    const SrtParams srt = decodeK(q.pop[tk.k], extraOnly);
                    int m = 0;
                    rr[(size_t)ti] = innerMm(q.S, wk, srt, frame.keepFar, m);
                    bad[(size_t)ti] = ((m < q.S.matchedMin) || (rr[(size_t)ti] == 0.0f)) ? 1 : 0;
                    if (!bad[(size_t)ti]) pose[(size_t)ti] = toMat4f(flipMat() * (buildSrtMatrix(srt, q.S.centroid) * q.MjP));
                }
                std::vector<mm::Mat4f> need; std::vector<size_t> needIdx;
                for (size_t ti = 0; ti < tasks.size(); ++ti) if (!bad[ti]) { need.push_back(pose[ti]); needIdx.push_back(ti); }
                const auto tb0 = std::chrono::steady_clock::now();
                std::vector<double> dv, sv2;
                if (!need.empty()) {
                    if (!(hook.term->hasBatch() && hook.term->evalBatch(need, dv)) || dv.size() != need.size()) {
                        dv.assign(need.size(), 0.0);
                        #pragma omp parallel for schedule(dynamic, 1) num_threads(nThreads)
                        for (long j = 0; j < (long)need.size(); ++j) dv[(size_t)j] = hook.term->eval(need[(size_t)j], tasks[needIdx[(size_t)j]].run);
                    }
                    if (hook.add) {
                        if (!(hook.add->hasBatch() && hook.add->evalBatch(need, sv2) && sv2.size() == need.size())) {
                            sv2.assign(need.size(), 0.0);
                            #pragma omp parallel for schedule(dynamic, 1) num_threads(nThreads)
                            for (long j = 0; j < (long)need.size(); ++j) sv2[(size_t)j] = hook.add->eval(need[(size_t)j], tasks[needIdx[(size_t)j]].run);
                        }
                        for (size_t j = 0; j < need.size(); ++j) dv[j] = dv[j] + sv2[j];
                    }
                }
                const double tb = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
                std::vector<double> dd(tasks.size(), 0.0);
                for (size_t j = 0; j < needIdx.size(); ++j) { dd[needIdx[j]] = dv[j]; tst[needIdx[j]].evals++; tst[needIdx[j]].sec += tb / (double)needIdx.size(); }
                for (size_t ti = 0; ti < tasks.size(); ++ti) {
                    const Task tk = tasks[ti]; RunState& q = rs[(size_t)tk.run];
                    q.fval[(size_t)tk.k] = bad[ti] ? (double)set.penaltyValue : ((double)rr[ti] + dd[ti]) / U;
                }
            } else {
            #pragma omp parallel for schedule(dynamic, 1) num_threads(nThreads)
            for (long ti = 0; ti < (long)tasks.size(); ++ti) {
                const Task tk = tasks[(size_t)ti]; RunState& q = rs[(size_t)tk.run]; HookStats& st = tst[(size_t)ti];
                std::vector<Vec3>& wk = work[(size_t)omp_get_thread_num()];
                const SrtParams srt = decodeK(q.pop[tk.k], extraOnly);
                double f;
                if (extraOnly) {
                    f = termAt(buildSrtMatrix(srt, q.S.centroid) * q.MjP, tk.run, st) / d0;
                } else {
                    int m = 0;
                    const float r = innerMm(q.S, wk, srt, frame.keepFar, m);
                    const bool bad = (m < q.S.matchedMin) || (r == 0.0f);
                    if (sum3d) f = bad ? (double)set.penaltyValue : ((double)r + termAt(buildSrtMatrix(srt, q.S.centroid) * q.MjP, tk.run, st)) / U;
                    else
                    f = bad ? (double)set.penaltyValue : (double)r / rmse0 + termAt(buildSrtMatrix(srt, q.S.centroid) * q.MjP, tk.run, st) / d0;
                }
                q.fval[(size_t)tk.k] = f;
            }
            }
            lapL(1);
            for (size_t ti = 0; ti < tasks.size(); ++ti) { HookStats& st = rs[(size_t)tasks[ti].run].R.st; st.evals += tst[ti].evals; st.sec += tst[ti].sec; }
            #pragma omp parallel for schedule(dynamic, 1) num_threads(std::min((int)active.size(), nThreads))
            for (int ai = 0; ai < (int)active.size(); ++ai) {
                RunState& q = rs[(size_t)active[(size_t)ai]];
                for (int k = 0; k < q.evo->lambda; ++k)
                    if (q.fval[(size_t)k] < q.best) { q.best = (float)q.fval[(size_t)k]; for (int d = 0; d < kDim; ++d) q.best_x[d] = q.pop[k][d]; }
                cmaes_UpdateDistribution(q.evo, q.fval.data());
                if (!extraOnly && q.gen > 0 && q.gen % set.updateInterval == 0) { rebuildCtx(q.S, decodeK(q.best_x, false), sv.lab, labTgtVoxel, frame); q.rebuilt = true; }
                q.stop = cmaes_TestForTermination(q.evo, set.maxgen, set.tolfun, set.tolx);
                ++q.gen;
            }
            for (int run : active) {
                RunState& q = rs[(size_t)run];
                if (q.rebuilt && genGpu && !hook.gpu->setTgtToEval(run, q.S.tgtToEval)) gpuFail("setTgtToEval");
                q.rebuilt = false;
            }
            lapL(2);
        }
        if (genCheck) std::printf("[GPU check] session %d: candidates %ld  mismatch %ld  CPU fallback (ties) %ld  (cumulative)\n", (int)callIdx + 1, gpuChecked, gpuMismatch, gpuFallback);
        std::array<RunOutH, kNumStarts> out;
        for (int run = 0; run < kNumStarts; ++run) {
            RunState& q = rs[(size_t)run];
            if (q.live) {
                RunOut& o = q.R.o;
                o.line.gens = q.evo->gen; o.line.stop = q.stop ? q.stop : "MaxGen";
                cmaes_exit(q.evo);
                o.bestSrt = decodeK(q.best_x, extraOnly);
                o.line.inner = q.best; o.line.innerMm = 0.0f;
            }
            out[(size_t)run] = std::move(q.R);
        }
        return out;
    }

    static constexpr float kFullRmseNoMatch = 9.9f;
    int cloudMinMatched(int n0) const
    {
        int m = (int)((float)n0 * set.minMatchRatio);
        if (m < set.minMatchAbs) m = set.minMatchAbs;
        return std::max(1, m);
    }

    bool guardOn() const { return (hook.term && hook.term->hasGuard()) || (hook.add && hook.add->hasGuard()); }
    void guardBeginAt(const Mat4& ctToInt) const
    {
        const Mat4f M = toMat4f(flipMat() * ctToInt);
        if (hook.term && hook.term->hasGuard()) hook.term->guardBegin(M);
        if (hook.add && hook.add->hasGuard()) hook.add->guardBegin(M);
    }
    bool guardOkAt(const Mat4& ctToInt, std::string* why) const
    {
        const Mat4f M = toMat4f(flipMat() * ctToInt);
        bool ok = true;
        if (hook.term && hook.term->hasGuard()) ok = hook.term->guardOk(M, why) && ok;
        if (hook.add && hook.add->hasGuard()) ok = hook.add->guardOk(M, why) && ok;
        return ok;
    }

    SessionLine sessionHook()
    {
        const int sessNo = (int)callIdx + 1;
        const SessionKind kind = (hook.combine == Combine::SUM) ? SessionKind::SUM
                               : (hook.combine == Combine::SUM3D) ? SessionKind::SUM3D
                               : (hook.combine == Combine::LINE_ONLY) ? SessionKind::EXTRA
                               : ((sessNo % 2 == 1) ? SessionKind::CLOUD : SessionKind::EXTRA);
        const int callerSlot = kNumStarts;
        ExtraLine X; X.session = sessNo; X.kind = kind;
        HookStats st;
        if (kind == SessionKind::CLOUD) {

            if (termMoved) {
                const UnifiedMetrics m = phaseMetric();
                bestSessionRmseMm = m.rmse; snapModel = model; snapExtras = extras; snapPose = poseInt; haveSnap = true; termMoved = false;
                accEnsure(); bestSessionE = eAccOf(nullptr); snapAccVox = accVox;
            }
            X.d0 = termAt(poseInt, callerSlot, st);

            const std::vector<Vec3> gModel = model; const std::vector<std::vector<Vec3>> gExtras = extras; const Mat4 gPose = poseInt;
            const float gBest = bestSessionRmseMm; const bool gHave = haveSnap; const double gBestE = bestSessionE; const std::vector<Vec3> gAccVox = accVox, gSnapAccVox = snapAccVox;
            const std::vector<Vec3> gSnapModel = snapModel; const std::vector<std::vector<Vec3>> gSnapExtras = snapExtras; const Mat4 gSnapPose = snapPose;
            const bool vg = guardOn();
            if (vg) guardBeginAt(poseInt);
            SessionLine L = session();
            const int gMin = cloudMinMatched(L.matchedBefore);
            std::string vgWhy;
            const bool vgBad = vg && L.improved && L.accepted && L.matchedAfter >= gMin && !guardOkAt(poseInt, &vgWhy);
            if (vgBad) std::cout << "[MM+] session " << sessNo << " CLOUD visguard:" << vgWhy << " -> rejected, reverted" << std::endl;
            if (L.improved && (L.matchedAfter < gMin || vgBad)) {
                if (!vgBad)
                std::cout << "[MM+] session " << sessNo << " CLOUD guard: cloud matched " << L.matchedAfter << " < min " << gMin
                          << " (start " << L.matchedBefore << ") -> rejected, reverted" << std::endl;
                model = gModel; extras = gExtras; poseInt = gPose;
                bestSessionRmseMm = gBest; haveSnap = gHave; snapModel = gSnapModel; snapExtras = gSnapExtras; snapPose = gSnapPose; bestSessionE = gBestE; accVox = gAccVox; snapAccVox = gSnapAccVox;
                L.accepted = false;
                L.rmseAfterMm = L.rmseBeforeMm; L.rmseAfter = L.rmseBefore; L.matchedAfter = L.matchedBefore;
                if (!traj.empty()) traj.back() = L;
            }
            X.rmse0Mm = L.rmseBeforeMm; X.rmseAfterMm = L.rmseAfterMm; X.dAfter = termAt(poseInt, callerSlot, st);
            X.eBefore = L.rmseBeforeMm; X.eAfter = L.rmseAfterMm; X.improved = L.improved; X.accepted = L.accepted;
            X.bestRunRmseMm = L.bestRun >= 0 ? L.bestFullMm : -1.0;
            X.evals = st.evals; X.evalSeconds = st.sec;
            if (set.verbose)
                std::cout << "[MM+] session " << sessNo << " CLOUD  D " << X.d0 << " -> " << X.dAfter << "  RMSE " << X.rmse0Mm << " -> " << X.rmseAfterMm << " mm" << std::endl;
            std::cout << "[MM+] session " << sessNo << " CLOUD cloud matched " << L.matchedBefore << " -> " << ((L.accepted || !L.improved) ? L.matchedAfter : L.matchedBefore)
                      << " (min " << gMin << ")  RMSE " << L.rmseBeforeMm << " -> " << ((L.accepted || !L.improved) ? L.rmseAfterMm : L.rmseBeforeMm) << " mm" << (L.accepted ? "  accepted" : "") << std::endl;
            extraTraj.push_back(X);
            return L;
        }
        const auto t0 = std::chrono::steady_clock::now();

        const bool prof = std::getenv("CMDR_PROF") != nullptr; double pT[4] = {0, 0, 0, 0}; auto pt = t0;
        auto lap = [&]() { const auto n = std::chrono::steady_clock::now(); const double d = std::chrono::duration<double>(n - pt).count(); pt = n; return d; };
        profLs[0] = profLs[1] = profLs[2] = 0; profG[0] = profG[1] = profG[2] = 0; profS = 0;
        SessionLine L;
        L.callIdx = callIdx; L.session = sessNo;
        SessionSeeds seeds = sessionSeeds(set.trialSeed, callIdx); seeds.cmaBase += set.cmaSeedOffset;
        L.outerSeed = seeds.outerSeed; L.cmaBase = seeds.cmaBase;
        const UnifiedMetrics before = phaseMetricHook();
        L.rmseBeforeMm = before.rmse; L.rmseBefore = (float)((double)before.rmse / U); L.matchedBefore = before.count;
        if (prof) { pT[0] = lap(); }
        voxeliseTarget();
        const SrcVox sv = voxeliseSource(model);
        L.srcVoxels = (int)sv.pos.size(); L.tgtVoxels = (int)tgtVoxel.size();
        lastSrcVox = L.srcVoxels; lastTgtVox = L.tgtVoxels;
        accEnsure(); long nB6 = 0; const double eB6 = eAccOf(nullptr, &nB6);
        if (accN < 0) accN = nB6; else if (nB6 != accN) std::printf("[MM] WARNING E_acc N %ld != %ld\n", nB6, accN);
        L.eAccBefore = eB6; L.eAccN = nB6;
        const double rmse0 = std::max(1e-9, (double)before.rmse);
        const double d0raw = termAt(poseInt, callerSlot, st), d0 = std::max(1e-9, d0raw);
        const bool vg = guardOn();
        if (vg) guardBeginAt(poseInt);
        int vgRejRuns = 0; std::string vgRunWhy;
        const bool extraOnly = (kind == SessionKind::EXTRA);
        const bool sum3d = (kind == SessionKind::SUM3D);
        const double base = extraOnly ? 1.0 : (sum3d ? eB6 + d0raw : 2.0);
        X.rmse0Mm = before.rmse; X.d0 = d0raw; X.eBefore = extraOnly ? d0raw : (sum3d ? base : 2.0);
        auto draws = bipopOuterRng(seeds.outerSeed, sc, cfg);
        if (extraOnly || !set.optimiseScale) for (auto& d : draws) d.jitter.scale = 1.0f;
        std::array<RunOutH, kNumStarts> runs;
        const int nThreads = set.parallelRuns ? std::max(1, std::min(kNumStarts, omp_get_max_threads())) : 1;
        if (prof) { pT[1] = lap(); }
        if (lockstepOk(kind)) runs = runAllHookLockstep(draws, seeds, sv, kind, rmse0, d0);
        else {
        #pragma omp parallel for schedule(dynamic, 1) num_threads(nThreads)
        for (int run = 0; run < kNumStarts; ++run)
            runs[(size_t)run] = runOneHook(run, draws[(size_t)run], seeds.cmaSeed(run), sv, kind, rmse0, d0);
        }
        for (auto& r : runs) { st.evals += r.st.evals; st.sec += r.st.sec; }
        if (set.fullRmseThreads > 0) omp_set_num_threads(set.fullRmseThreads);
        std::vector<std::pair<float, int>> rank(kNumStarts);
        for (int i = 0; i < kNumStarts; ++i) rank[(size_t)i] = { runs[(size_t)i].o.line.inner, i };
        std::partial_sort(rank.begin(), rank.begin() + kNumStarts, rank.end());
        double bestScore = base; int bestRun = -1; double bestRunD = -1, bestRunFull = -1;
        if (prof) { pT[2] = lap(); }
        for (int ki = 0; ki < kNumStarts; ++ki) {
            const int ri = rank[(size_t)ki].second;
            RunOut& r = runs[(size_t)ri].o;
            if (r.line.stop == "EmptyContext") continue;
            bool fullDone = false;
            if (nnOn()) {
                std::vector<Vec3> ab; Mat4 Mj, Mb;
                fullRmseAfterBest(r.jitter, r.bestSrt, sv.pos, model, ab, Mj, Mb);
                const glm::dmat4 C = glm::dmat4(Mb) * glm::dmat4(Mj);
                const double sdet = std::cbrt(std::fabs(glm::determinant(glm::dmat3(C))));
                if (sdet >= 0.75 && nnEnsure()) {
                    const glm::dmat4 Ci = glm::inverse(C);
                    std::array<double, 16> tb; for (int c = 0; c < 4; ++c) for (int rr = 0; rr < 4; ++rr) tb[(size_t)(c * 4 + rr)] = Ci[c][rr];
                    std::vector<float> d2;
                    if (!hook.gpu->nnQuery(tb, flat3(ab), sc.maxDistSqV3R, d2)) nnFail("nnQuery");
                    else {
                        r.bestFullMm = fullRmseFromD2(d2, sc.maxDistSqV3R, omp_get_max_threads()); fullDone = true;
                        if (nnCheckOn()) {
                            nnCheckPoints(ab, d2, sc.maxDistSqV3R);
                            const float c = computeFullRmseLocalDet(r.jitter, r.bestSrt, sv.pos, model, tgt, sc.maxDistSqV3R, omp_get_max_threads()); ++nnCheckVal;
                            if (std::memcmp(&c, &r.bestFullMm, 4) != 0) ++nnCheckValBad;
                        }
                    }
                }
            }
            if (!fullDone)
            r.bestFullMm = fullDetMode()
                         ? computeFullRmseLocalDet(r.jitter, r.bestSrt, sv.pos, model, tgt, sc.maxDistSqV3R, omp_get_max_threads())
                         : computeFullRmseLocal(r.jitter, r.bestSrt, sv.pos, model, tgt, sc.maxDistSqV3R);
            r.line.full = (float)((double)r.bestFullMm / U);
            if (!sum3d && r.bestFullMm == kFullRmseNoMatch) continue;
            const Mat4 Mr = composeFinalMatrix(r.jitter, r.bestSrt, sv.pos);
            if (sigmaOutOfRange(Mr)) continue;
            if (vg) {
                std::string why;
                if (!guardOkAt(Mr * poseInt, &why)) { ++vgRejRuns; vgRunWhy += " run" + std::to_string(ri + 1) + ":" + why; continue; }
            }
            const double dr = termAt(Mr * poseInt, callerSlot, st);
            const double eR6 = sum3d ? eAccOf(&Mr) : -1.0; r.line.eAccMm = eR6;
            const double score = extraOnly ? dr / d0 : (sum3d ? eR6 + dr : (double)r.bestFullMm / rmse0 + dr / d0);
            r.line.improved = score < base;
            if (score < bestScore) { bestScore = score; bestRun = ri; bestRunD = dr; bestRunFull = r.bestFullMm; }
        }
        L.bestRun = bestRun; L.bestFullMm = bestRun >= 0 ? (float)bestRunFull : before.rmse; L.bestFull = (float)((double)L.bestFullMm / U);
        L.improved = bestRun >= 0;
        for (int i = 0; i < kNumStarts; ++i) { L.runs[(size_t)i] = runs[(size_t)i].o.line; L.totalGens += runs[(size_t)i].o.line.gens; }

        const std::vector<Vec3> startModel = model; const std::vector<std::vector<Vec3>> startExtras = extras; const Mat4 startPose = poseInt; const std::vector<Vec3> startAccVox = accVox;
        if (L.improved) {
            const RunOut& b = runs[(size_t)bestRun].o;
            const Mat4 M = composeFinalMatrix(b.jitter, b.bestSrt, sv.pos);
            bake(model, M);
            for (auto& e : extras) bake(e, M);
            bake(accVox, M);
            poseInt = M * poseInt;
        }

        if (prof) { pT[3] = lap(); }
        const UnifiedMetrics after = phaseMetricHook();
        const double dAfter = termAt(poseInt, callerSlot, st);
        const double eAccA6 = sum3d ? eAccOf(nullptr) : -1.0; L.eAccAfter = eAccA6;
        const double eAfter = extraOnly ? dAfter / d0 : (sum3d ? eAccA6 + dAfter : (double)after.rmse / rmse0 + dAfter / d0);
        const int gMin = cloudMinMatched(before.count);
        const bool degenerate = L.improved && after.count < gMin && !sum3d;
        if (sum3d && L.improved && after.count < gMin) std::printf("[MM+] session %d SUM3D note: full-RMSE matched %d < min %d (r5 guard; not a gate in r6)\n", sessNo, (int)after.count, (int)gMin);
        if (degenerate)
            std::cout << "[MM+] session " << sessNo << (extraOnly ? " EXTRA" : (sum3d ? " SUM3D" : " SUM")) << " guard: cloud matched " << after.count << " < min " << gMin
                      << " (start " << before.count << ") -> rejected, reverted" << std::endl;

        std::string vgWhy;
        const bool vgBad = vg && L.improved && !guardOkAt(poseInt, &vgWhy);
        if (vg)
            std::cout << "[MM+] session " << sessNo << (extraOnly ? " EXTRA" : (sum3d ? " SUM3D" : " SUM")) << " visguard: runs excluded " << vgRejRuns << " / " << kNumStarts
                      << vgRunWhy << (vgBad ? "  Phase-F:" + vgWhy + " -> rejected, reverted" : std::string(L.improved ? "  Phase-F ok" : "  no run selected")) << std::endl;
        L.accepted = L.improved && (eAfter < base) && !degenerate && !vgBad;
        if (L.improved && !L.accepted) { model = startModel; extras = startExtras; poseInt = startPose; accVox = startAccVox; }
        L.sigmaKept = (double)Pose7::fromMatrix(poseInt).s;
        L.eAccState = sum3d ? (L.accepted ? eAccA6 : eB6) : -1.0;
        if (sum3d) std::printf("[MM+] session %d SUM3D E_acc %.9g -> %.9g mm (N %ld)  E %.9g -> %.9g%s%s\n", sessNo, eB6, eAccA6, nB6, base, eAfter, L.improved ? "  improved" : "", L.accepted ? "  accepted" : "");
        if (L.accepted) termMoved = true;
        const UnifiedMetrics fin = L.accepted || !L.improved ? after : phaseMetricHook();
        L.rmseAfterMm = fin.rmse; L.rmseAfter = (float)((double)fin.rmse / U); L.matchedAfter = fin.count;
        callIdx++;
        if (nnOn() && nnCheckOn()) std::printf("[GPU check] 1-NN: points %ld mismatch %ld  values %ld mismatch %ld (cumulative)\n", nnCheckPts, nnCheckBad, nnCheckVal, nnCheckValBad);
        if (prof) { const auto tq = std::chrono::steady_clock::now(); std::printf("[PROF] session %d  phaseA %.2f  vox %.2f  runs %.2f (init %.2f eval %.2f [sample %.2f prep %.2f gpu %.2f finish %.2f] update %.2f)  full %.2f  phaseF+gate %.2f  total %.2f s\n", sessNo, pT[0], pT[1], pT[2], profLs[0], profLs[1], profS, profG[0], profG[1], profG[2], profLs[2], pT[3], std::chrono::duration<double>(tq - pt).count(), std::chrono::duration<double>(tq - t0).count()); }
        L.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        X.rmseAfterMm = fin.rmse; X.dAfter = L.accepted ? dAfter : d0raw;
        X.eAfter = L.accepted ? (extraOnly ? dAfter : eAfter) : X.eBefore;
        X.bestRunRmseMm = bestRunFull; X.bestRunD = bestRunD;
        X.improved = L.improved; X.accepted = L.accepted; X.evals = st.evals; X.evalSeconds = st.sec;
        if (set.verbose)
            std::cout << std::defaultfloat << std::setprecision(6) << "[MM+] session " << sessNo << (extraOnly ? " EXTRA" : (sum3d ? " SUM3D" : " SUM  "))
                      << "  RMSE " << before.rmse << " -> " << fin.rmse << " mm  D " << d0raw << " -> " << X.dAfter
                      << "  E " << X.eBefore << " -> " << X.eAfter << "  best_run=" << (bestRun < 0 ? std::string("none") : std::to_string(bestRun + 1))
                      << "  total_gens=" << L.totalGens << (L.improved ? (L.accepted ? "  [ACCEPTED]" : "  [REJECTED -> reverted]") : "  [NO CHANGE]")
                      << "  evals=" << st.evals << " (" << std::fixed << std::setprecision(3) << (st.evals ? 1e3 * st.sec / st.evals : 0.0) << " ms/eval)  "
                      << std::setprecision(2) << L.seconds << " s" << std::defaultfloat << std::endl;
        std::cout << "[MM+] session " << sessNo << (extraOnly ? " EXTRA" : (sum3d ? " SUM3D" : " SUM")) << " cloud matched " << before.count << " -> " << fin.count << " (min " << gMin << ")  RMSE "
                  << before.rmse << " -> " << fin.rmse << " mm" << (L.accepted ? "  accepted" : "") << std::endl;
        traj.push_back(L);
        extraTraj.push_back(X);
        return L;
    }

};

Engine::Engine(const Problem& P, const Settings& S) : impl_(new Impl)
{
    Impl& I = *impl_;
    I.set = S;
    try {
        if (P.cloudXyz.size() < 3 || P.cloudXyz.size() % 3) throw std::runtime_error("cloudXyz empty or not n*3");
        if (P.modelXyz.size() < 3 || P.modelXyz.size() % 3) throw std::runtime_error("modelXyz empty or not n*3");
        const size_t n = P.cloudXyz.size() / 3, nV = P.modelXyz.size() / 3;
        if (!P.cloudLabel.empty() && P.cloudLabel.size() != n) throw std::runtime_error("cloudLabel size != cloud points");
        if (!P.modelLabel.empty() && P.modelLabel.size() != nV) throw std::runtime_error("modelLabel size != model vertices");
        if (P.depthOffsetMm != 0.0f && P.cloudRay.size() != P.cloudXyz.size()) throw std::runtime_error("depthOffsetMm needs cloudRay (n*3)");
        if (!(P.cloudScale0 > 0.0f)) throw std::runtime_error("cloudScale0 must be > 0");
        I.a0 = P.cloudScale0;
        I.U  = (S.fitnessUnitMm > 0.0) ? S.fitnessUnitMm : (double)I.a0;

        Config& c = I.cfg;
        c.trialSeed = S.trialSeed; c.refSceneDiag = S.refSceneDiag; c.refMaxDist = S.refMaxDist; c.refCmaLocalT = S.refCmaLocalT; c.refCmaGlobalT = S.refCmaGlobalT;
        c.srcVoxelRatio = S.srcVoxelRatio; c.tgtVoxelRatio = S.tgtVoxelRatio;
        c.sigma0LocalBase = S.sigma0LocalBase; c.sigma0LocalSpan = S.sigma0LocalSpan; c.sigma0GlobalBase = S.sigma0GlobalBase; c.sigma0GlobalSpan = S.sigma0GlobalSpan;
        c.jitterLocalRotDeg = S.jitterLocalRotDeg; c.jitterGlobalRotDeg = S.jitterGlobalRotDeg;
        c.jitterLocalScale0 = S.jitterLocalScale0; c.jitterLocalScaleSpan = S.jitterLocalScaleSpan;
        c.jitterGlobalScale0 = S.jitterGlobalScale0; c.jitterGlobalScaleSpan = S.jitterGlobalScaleSpan;
        c.parallelRuns = S.parallelRuns; c.fullRmseThreads = S.fullRmseThreads;

        I.tgt.resize(n); I.tgtLab = P.cloudLabel.empty() ? std::vector<uint8_t>(n, kUnlabeled) : P.cloudLabel;
        for (size_t i = 0; i < n; ++i) {
            float x = P.cloudXyz[i*3], y = P.cloudXyz[i*3+1], z = P.cloudXyz[i*3+2];
            if (P.depthOffsetMm != 0.0f) { x += P.depthOffsetMm * P.cloudRay[i*3]; y += P.depthOffsetMm * P.cloudRay[i*3+1]; z += P.depthOffsetMm * P.cloudRay[i*3+2]; }
            I.tgt[i] = cvToInt(x, y, z);
        }
        I.model.resize(nV); I.modelLab = P.modelLabel.empty() ? std::vector<uint8_t>(nV, kUnlabeled) : P.modelLabel;
        for (size_t i = 0; i < nV; ++i) I.model[i] = cvToInt(P.modelXyz[i*3], P.modelXyz[i*3+1], P.modelXyz[i*3+2]);
        for (const auto& e : P.extraXyz) {
            std::vector<Vec3> v(e.size() / 3);
            for (size_t i = 0; i < v.size(); ++i) v[i] = cvToInt(e[i*3], e[i*3+1], e[i*3+2]);
            I.extras.push_back(std::move(v));
        }
        I.poseInt = flipMat() * toMat4(P.pose0);

        if (P.sceneDiagMm > 0.0f) I.sceneDiag = P.sceneDiagMm;
        else {
            Vec3 mn(FLT_MAX), mx(-FLT_MAX);
            for (const Vec3& p : I.tgt) { mn = glm::min(mn, p); mx = glm::max(mx, p); }
            I.sceneDiag = std::max(glm::length(mx - mn), 1e-3f * I.a0);
        }
        I.sc = makeSceneScale(I.sceneDiag, c);

        I.compat = P.compat;
        if (I.compat.sets.empty()) {
            int maxC = -1;
            for (uint8_t l : I.tgtLab) if (l != kUnlabeled) maxC = std::max(maxC, (int)l);
            for (uint8_t l : I.modelLab) if (l != kUnlabeled) maxC = std::max(maxC, (int)l);
            I.compat = CompatTable::identity(maxC + 1);
        }
        I.frame.tgtClassesPresent = detail::classesPresent(I.tgtLab, I.compat);
        I.frame.compat = &I.compat; I.frame.maxDistSqV3R = I.sc.maxDistSqV3R;
        I.frame.minMatchRatio = S.minMatchRatio; I.frame.minMatchAbs = S.minMatchAbs; I.frame.keepFar = S.keepFar;
        I.ok = true;
        if (S.verbose)
            std::cout << "[MM] engine: cloud " << n << " pts, model " << nV << " verts, a0=" << std::setprecision(7) << I.a0 << "  U=" << I.U
                      << "  sceneDiag=" << I.sceneDiag << " mm  tx_range=" << I.sc.cmaLocalT << " mm  max_dist=" << I.sc.maxDistV3R << " mm  voxel=" << I.sc.voxelSize
                      << " mm  compat " << I.compat.describe() << "  tgt classes present=" << I.frame.tgtClassesPresent.size() << std::endl;
    } catch (const std::exception& e) {
        I.err = e.what(); I.ok = false;
    }
}
Engine::~Engine() = default;

bool               Engine::ok() const            { return impl_->ok; }
const std::string& Engine::error() const         { return impl_->err; }
const Settings&    Engine::settings() const      { return impl_->set; }
float  Engine::cloudScale0() const               { return impl_->a0; }
float  Engine::sceneDiagMm() const               { return impl_->sceneDiag; }
double Engine::fitnessUnitMm() const             { return impl_->U; }
int    Engine::srcVoxels() const                 { return impl_->lastSrcVox; }
int    Engine::tgtVoxels() const                 { return impl_->lastTgtVox; }
const std::vector<SessionLine>& Engine::trajectory() const { return impl_->traj; }
int    Engine::sessionsDone() const              { return (int)impl_->traj.size(); }

SessionLine Engine::runSession()
{
    if (!impl_->ok) throw std::runtime_error("mm::Engine not ready: " + impl_->err);
    if (impl_->hook.term) return impl_->sessionHook();
    return impl_->session();
}

void Engine::setExtraHook(const ExtraHook& hook) { impl_->hook = hook; }
const std::vector<ExtraLine>& Engine::extraTrajectory() const { return impl_->extraTraj; }

std::vector<SessionLine> Engine::run(int n, const std::function<void(const SessionLine&)>& cb, std::atomic<bool>* cancel)
{
    std::vector<SessionLine> out;
    for (int k = 0; k < n; ++k) {
        if (cancel && cancel->load()) break;
        out.push_back(runSession());
        if (cb) cb(out.back());
    }
    return out;
}

Pose Engine::pose() const
{
    const Impl& I = *impl_;
    Pose p;
    const Mat4 cv = flipMat() * I.poseInt;
    p.similarity = toMat4f(cv);
    const Pose7 d = Pose7::fromMatrix(I.poseInt);
    p.sigmaTotal = d.s;
    p.a = (double)I.a0 / d.s;
    Mat4 rigid = cv;
    for (int c = 0; c < 4; ++c) for (int r = 0; r < 3; ++r) rigid[c][r] = (float)((double)cv[c][r] / d.s);
    p.rigid = toMat4f(rigid);
    return p;
}

void Engine::modelXyzCurrent(std::vector<float>& out) const
{
    out.clear(); out.reserve(impl_->model.size() * 3);
    for (const Vec3& v : impl_->model) { out.push_back(-v.x); out.push_back(-v.y); out.push_back(v.z); }
}
void Engine::extraXyzCurrent(int i, std::vector<float>& out) const
{
    out.clear();
    if (i < 0 || (size_t)i >= impl_->extras.size()) return;
    const auto& e = impl_->extras[(size_t)i];
    out.reserve(e.size() * 3);
    for (const Vec3& v : e) { out.push_back(-v.x); out.push_back(-v.y); out.push_back(v.z); }
}

bool Engine::correspondences(CorrSample& out, int maxPairs) const
{
    Impl& I = *impl_;
    if (!I.ok) return false;
    I.voxeliseTarget();
    const Impl::SrcVox sv = I.voxeliseSource(I.model);
    const Vec3 c = centroidOf(sv.pos);
    const SrtParams identity;
    const Mat4 Mj = buildSrtMatrix(identity, c);
    std::vector<Vec3> after; applySrt(Mj, sv.pos, after);
    const Ctx S = buildCtx(after, sv.lab, I.tgtVoxel, I.labTgtVoxel, I.frame);
    out = CorrSample();
    out.matched = S.matched; out.maxDistMm = std::sqrt(S.maxDistSq); out.initialRmseMm = S.initialRmseMm;
    std::vector<int> idx;
    for (size_t i = 0; i < S.tgt.size(); ++i) {
        const int j = S.tgtToEval[i];
        if (j < 0) continue;
        const Vec3 d = S.base[(size_t)j] - S.tgt[i];
        out.nTotal++; out.nFar += !(glm::dot(d, d) < S.maxDistSq);
        out.pairsPerClass[I.labTgtVoxel[i]]++;
        idx.push_back((int)i);
    }
    const int n = (int)idx.size();
    const int step = (maxPairs > 0 && n > maxPairs) ? (n + maxPairs - 1) / maxPairs : 1;
    for (int q = 0; q < n; q += step) {
        const size_t i = (size_t)idx[(size_t)q];
        const Vec3& s = S.base[(size_t)S.tgtToEval[i]]; const Vec3& t = S.tgt[i];
        out.src.push_back(-s.x); out.src.push_back(-s.y); out.src.push_back(s.z);
        out.tgt.push_back(-t.x); out.tgt.push_back(-t.y); out.tgt.push_back(t.z);
        out.cls.push_back(I.labTgtVoxel[i]);
        const Vec3 d = s - t;
        out.farFlag.push_back(glm::dot(d, d) < S.maxDistSq ? 0 : 1);
    }
    return true;
}

bool Engine::exportStl(int extraIdx, const std::vector<uint32_t>& faces, float originalLiverDiagMm,
                       const std::string& path, float* scaleOut, std::string* err) const
{
    const Impl& I = *impl_;
    if (extraIdx < 0 || (size_t)extraIdx >= I.extras.size()) { if (err) *err = "no such extra mesh"; return false; }
    const auto& T = I.extras[(size_t)extraIdx];
    if (T.size() < 3 || I.model.size() < 3) { if (err) *err = "empty mesh"; return false; }

    Vec3 mn = I.model[0], mx = I.model[0];
    for (const Vec3& v : I.model) { mn = glm::min(mn, v); mx = glm::max(mx, v); }
    const float den = glm::length(mx - mn);
    float SCALE = 1.0f;
    if (den > 1e-9f) SCALE = originalLiverDiagMm / den;
    Mesh m;
    m.mVertices.reserve(T.size() * 3);
    for (const Vec3& v : T) { m.mVertices.push_back(-v.x * SCALE); m.mVertices.push_back(v.y * SCALE); m.mVertices.push_back(-v.z * SCALE); }
    m.mIndices.assign(faces.begin(), faces.end());
    const bool ok = m.exportStlFile(path);
    if (scaleOut) *scaleOut = SCALE;
    if (!ok && err) *err = "STL write failed: " + path;
    if (I.set.verbose) std::cout << "[MM] export num=" << originalLiverDiagMm << " den=" << den << " SCALE=" << SCALE << " -> " << path << std::endl;
    return ok;
}

}
}

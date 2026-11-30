#include "engine/Driver.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <omp.h>

namespace cmdr {

namespace {
    SessionTrace* g_trace     = nullptr;
    int           g_runOneImpl = 0;
}
void setSessionTrace(SessionTrace* t) { g_trace = t; }
void setRunOneImpl(int impl)          { g_runOneImpl = impl; }

SessionSeeds sessionSeeds(uint32_t trialSeed, uint32_t callIdx)
{
    SessionSeeds s;
    s.outerSeed = trialSeed + 1000u + callIdx * 97u;
    s.cmaBase   = trialSeed + 2000u + callIdx * 10u;
    return s;
}

std::array<OuterDraw, kNumStarts> bipopOuterRng(uint32_t outerSeed, const SceneScale& sc, const Config& cfg)
{

    std::array<OuterDraw, kNumStarts> out{};
    std::mt19937 rng(outerSeed);
    std::uniform_real_distribution<float> d01(0.0f, 1.0f);
    for (int run = 0; run < kNumStarts; run++) {
        OuterDraw& o = out[run];
        o.isLocal = (run % 2 == 0);
        SrtParams jitter;
        if (o.isLocal) {
            o.raw[0] = d01(rng); o.sigma0 = cfg.sigma0LocalBase + o.raw[0] * cfg.sigma0LocalSpan;
            const float lt = sc.cmaLocalT;
            o.raw[1] = d01(rng); jitter.tx     = (o.raw[1] * 2.0f - 1.0f) * lt;
            o.raw[2] = d01(rng); jitter.ty     = (o.raw[2] * 2.0f - 1.0f) * lt;
            o.raw[3] = d01(rng); jitter.tz     = (o.raw[3] * 2.0f - 1.0f) * lt;
            o.raw[4] = d01(rng); jitter.rx_deg = (o.raw[4] * 2.0f - 1.0f) * cfg.jitterLocalRotDeg;
            o.raw[5] = d01(rng); jitter.ry_deg = (o.raw[5] * 2.0f - 1.0f) * cfg.jitterLocalRotDeg;
            o.raw[6] = d01(rng); jitter.rz_deg = (o.raw[6] * 2.0f - 1.0f) * cfg.jitterLocalRotDeg;
            o.raw[7] = d01(rng); jitter.scale  = cfg.jitterLocalScale0 + o.raw[7] * cfg.jitterLocalScaleSpan;
        } else {
            o.raw[0] = d01(rng); o.sigma0 = cfg.sigma0GlobalBase + o.raw[0] * cfg.sigma0GlobalSpan;
            const float gt = sc.cmaGlobalT;
            o.raw[1] = d01(rng); jitter.tx     = (o.raw[1] * 2.0f - 1.0f) * gt;
            o.raw[2] = d01(rng); jitter.ty     = (o.raw[2] * 2.0f - 1.0f) * gt;
            o.raw[3] = d01(rng); jitter.tz     = (o.raw[3] * 2.0f - 1.0f) * gt;
            o.raw[4] = d01(rng); jitter.rx_deg = (o.raw[4] * 2.0f - 1.0f) * cfg.jitterGlobalRotDeg;
            o.raw[5] = d01(rng); jitter.ry_deg = (o.raw[5] * 2.0f - 1.0f) * cfg.jitterGlobalRotDeg;
            o.raw[6] = d01(rng); jitter.rz_deg = (o.raw[6] * 2.0f - 1.0f) * cfg.jitterGlobalRotDeg;
            o.raw[7] = d01(rng); jitter.scale  = cfg.jitterGlobalScale0 + o.raw[7] * cfg.jitterGlobalScaleSpan;
        }
        o.jitter = (run == 0) ? SrtParams{} : jitter;
    }
    return out;
}

RunResult runOneBipop(int run, const OuterDraw& draw, uint32_t cmaSeed, const SessionInputs& in, const Config& cfg)
{

    (void)cfg;
    RunResult res;
    res.run = run; res.isLocal = draw.isLocal; res.cmaSeed = cmaSeed; res.sigma0 = draw.sigma0; res.jitter = draw.jitter;

    const ParamsV3R&         p        = *in.params;
    const std::vector<Vec3>& srcVoxel = in.voxel->srcVoxel;
    const std::vector<Vec3>& tgtVoxel = in.voxel->tgtVoxel;
    if (srcVoxel.empty() || tgtVoxel.empty()) {
        res.bestInner = 9.9f; res.stopReason = "EmptyInput"; return res;
    }
    if (p.quadrant_mask != LiverLeftRightLabel::QUAD_ALL)
        throw std::logic_error("runOneBipop: PORT covers QUAD_ALL only (jitter retry path not ported)");
    const bool gatePath = p.label_hard_gate && p.label_hard_keep_far && !p.lab_src_voxel.empty() && !p.lab_tgt_voxel.empty();
    if (!gatePath)
        throw std::logic_error("runOneBipop: PORT covers the hard-gate weighted evaluator only (evaluate_one_v3 path not ported)");

    const Vec3 c_jitter = centroidOf(srcVoxel);
    const Mat4 M_jitter = buildSrtMatrix(draw.jitter, c_jitter);
    std::vector<Vec3> liverAfterJitter;
    applySrt(M_jitter, srcVoxel, liverAfterJitter);
    int postJitterMatched = 0;
    EvalContext ctx = buildEvalContext(liverAfterJitter, tgtVoxel, p, in.initMatched, &postJitterMatched);
    res.postJitterMatched = postJitterMatched;
    res.initialRmse       = ctx.initial_rmse;
    if (ctx.base_positions.empty() || ctx.tgt_points.empty()) {
        res.bestInner = 9.9f; res.stopReason = "EmptyContext"; return res;
    }

    double lb[kDim], ub[kDim], xstart[kDim];
    for (int d = 0; d < kDim; d++) { lb[d] = -1.0; ub[d] = 1.0; xstart[d] = 0.0; }
    cmaes_t* evo = cmaes_init(kDim, xstart, draw.sigma0, p.lambda, lb, ub);
    if (cmaSeed != 0) cmaes_set_seed(evo, (unsigned int)cmaSeed);

    double best_x[kDim] = {0, 0, 0, 0, 0, 0, 0};
    float  best_rmse    = ctx.initial_rmse;
    EvalScratch scratch;
    const CmaesRefineV3R::LabelTermCfg labcfg = makeLabelCfg(p, *in.voxel);

    const char* stop = nullptr;
    for (int gen = 0; gen < p.maxgen && !stop; gen++) {
        double**            pop = cmaes_SamplePopulation(evo);
        std::vector<double> fval(evo->lambda);
        for (int k = 0; k < evo->lambda; k++) {
            const SrtParams srt = decodePopulation(pop[k], p);
            int   matched = 0;
            const float rmse = innerObjective(ctx, scratch, srt, labcfg, matched);
            fval[k] = fitnessOf(rmse, matched, ctx, p);
            if (fval[k] < best_rmse) {
                best_rmse = (float)fval[k];
                for (int d = 0; d < kDim; d++) best_x[d] = pop[k][d];
            }
        }
        cmaes_UpdateDistribution(evo, fval.data());
        if (gen > 0 && gen % p.update_interval == 0) {
            const SrtParams curBest = CmaesRefineV3R::srt_from_xvec_v3r_mode(best_x, p);
            rebuildCorrespondences(ctx, curBest, p);
            res.rebuildCalls++;
        }
        stop = cmaes_TestForTermination(evo, p.maxgen, p.tolfun, p.tolx);
    }
    res.generations = evo->gen;
    res.stopReason  = stop ? stop : "MaxGen";
    cmaes_exit(evo);

    res.bestSrt   = CmaesRefineV3R::srt_from_xvec_v3r_mode(best_x, p);
    for (int d = 0; d < kDim; d++) res.bestX[d] = best_x[d];
    res.bestInner = best_rmse;
    res.bestFull  = -1.0f;
    res.improved  = false;
    return res;
}

RunResult runOneBipopVerbatim(int run, const OuterDraw& draw, uint32_t cmaSeed, const SessionInputs& in, const Config& cfg)
{

    (void)cfg;
    static const std::vector<Vec3> kNoNormals;
    CmaesRefine::RunContext rc;
    rc.run_index             = run;
    rc.is_local_regime       = draw.isLocal;
    rc.cma_seed              = cmaSeed;
    rc.rmse_before           = in.rmseBefore;
    rc.init_matched          = in.initMatched;
    rc.max_dist_sq           = in.scale->maxDistSqV3R;
    rc.liver_full_positions  = in.liverFull;
    rc.liver_full_normals    = &kNoNormals;
    rc.liver_voxel_positions = &in.voxel->srcVoxel;
    rc.tgt_full_points       = in.tgtFull;
    rc.tgt_voxel_points      = &in.voxel->tgtVoxel;
    rc.sigma0                = draw.sigma0;
    rc.jitter                = draw.jitter;
    ParamsV3R quiet = *in.params;
    quiet.verbose = false;
    CmaesRefineV3R::run_one_bipop_v3r(rc, quiet);

    RunResult res;
    res.run = run; res.isLocal = draw.isLocal; res.cmaSeed = cmaSeed; res.sigma0 = draw.sigma0;
    res.jitter      = rc.jitter;
    res.bestSrt     = rc.best_srt;
    res.bestInner   = rc.best_rmse_inner;
    res.initialRmse = rc.ctx.initial_rmse;
    res.generations = rc.generations;
    res.stopReason  = rc.stop_reason;
    res.rebuildCalls = (rc.generations > 0) ? (rc.generations - 1) / in.params->update_interval : 0;
    res.bestFull    = -1.0f;
    return res;
}

void selectBest(SessionResult& r, const SessionInputs& in, const Config& cfg)
{
    (void)cfg;

    std::vector<std::pair<float, int>> inner_rank(kNumStarts);
    for (int i = 0; i < kNumStarts; i++) inner_rank[i] = { r.runs[i].bestInner, i };
    std::partial_sort(inner_rank.begin(), inner_rank.begin() + kNumStarts, inner_rank.end());
    float best_full = r.rmseBefore;
    r.bestRunIdx = -1;
    for (int ki = 0; ki < kNumStarts; ki++) {
        const int run = inner_rank[ki].second;
        RunResult& s = r.runs[run];
        s.bestFull = computeFullRmseLocal(s.jitter, s.bestSrt, in.voxel->srcVoxel, *in.liverFull,
                                          *in.tgtFull, in.scale->maxDistSqV3R);
        s.improved = (s.bestFull < r.rmseBefore);
        if (s.bestFull < best_full) {
            best_full = s.bestFull; r.bestRunIdx = run;
            r.bestJitter = s.jitter; r.bestSrt = s.bestSrt; r.bestStopReason = s.stopReason;
        }
    }
    r.bestFull = best_full;
    r.improved = (best_full < r.rmseBefore);
    if (r.bestRunIdx < 0) r.bestStopReason = "NoImprovement";
}

Mat4 composeFinalMatrix(const SrtParams& bestJitter, const SrtParams& bestSrt, const std::vector<Vec3>& srcVoxel)
{

    const Vec3 c_pre = centroidOf(srcVoxel);
    const Mat4 M_jit = buildSrtMatrix(bestJitter, c_pre);
    std::vector<Vec3> voxel_after_jitter;
    applySrt(M_jit, srcVoxel, voxel_after_jitter);
    const Vec3 c_post = centroidOf(voxel_after_jitter);
    const Mat4 M_best = buildSrtMatrix(bestSrt, c_post);
    return M_best * M_jit;
}

SessionResult runSession(const SessionInputs& in, const SessionSeeds& seeds, const Config& cfg)
{
    SessionResult r;
    r.rmseBefore = in.rmseBefore;
    r.voxelDiag  = *in.voxel;
    const auto draws = bipopOuterRng(seeds.outerSeed, *in.scale, cfg);
    const int  impl  = g_runOneImpl;
    const int n_threads = cfg.parallelRuns ? std::max(1, std::min(kNumStarts, omp_get_max_threads())) : 1;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
    for (int run = 0; run < kNumStarts; run++) {
        r.runs[run] = (impl == 1) ? runOneBipopVerbatim(run, draws[run], seeds.cmaSeed(run), in, cfg)
                                  : runOneBipop(run, draws[run], seeds.cmaSeed(run), in, cfg);
    }
    r.totalGenerations = 0;
    for (const auto& s : r.runs) r.totalGenerations += s.generations;
    if (cfg.fullRmseThreads > 0) omp_set_num_threads(cfg.fullRmseThreads);
    selectBest(r, in, cfg);
    r.bestWorldMatrix = (r.bestRunIdx >= 0) ? composeFinalMatrix(r.bestJitter, r.bestSrt, in.voxel->srcVoxel) : Mat4(1.0f);

    std::ostringstream os;
    os << std::defaultfloat << std::setprecision(6);
    for (int run = 0; run < kNumStarts; run++) {
        const RunResult& s = r.runs[run];
        os << "[B] Run " << (run + 1) << "/" << kNumStarts << "  " << (s.isLocal ? "Local " : "Global")
           << "  sigma0=" << std::fixed << std::setprecision(4) << s.sigma0 << "  cma_seed=" << s.cmaSeed
           << "  inner=" << std::setprecision(6) << s.bestInner << "  full=" << s.bestFull
           << (s.improved ? "  [+]" : "  [-]") << "  gens=" << s.generations << "  stop=" << s.stopReason
           << std::defaultfloat << "\n";
    }
    os << "[B] session best_run=" << (r.bestRunIdx < 0 ? std::string("none") : std::to_string(r.bestRunIdx + 1))
       << "  best_full=" << std::fixed << std::setprecision(6) << r.bestFull
       << "  total_gens=" << r.totalGenerations << std::defaultfloat << "\n";
    std::cout << os.str() << std::flush;
    return r;
}

bool exportTumorStl(const OrganSet& organs, float originalLiverDiagMm, const std::string& outStlPath,
                    const Config& cfg, ExportStats* stats)
{
    (void)cfg;
    if (!organs.present[TUMOR] || organs.tumor().mVertices.size() < 3) return false;
    auto bboxDiag = [](const Mesh& m) -> float {
        if (m.mVertices.size() < 3) return 0.0f;
        Vec3 mn(m.mVertices[0], m.mVertices[1], m.mVertices[2]), mx = mn;
        for (size_t i = 0; i + 2 < m.mVertices.size(); i += 3) {
            Vec3 v(m.mVertices[i], m.mVertices[i+1], m.mVertices[i+2]);
            mn = glm::min(mn, v); mx = glm::max(mx, v);
        }
        return glm::length(mx - mn);
    };
    float SCALE = 1.0f;
    const float scaleNum = originalLiverDiagMm;
    const float scaleDen = bboxDiag(organs.liver());
    if (scaleDen > 1e-9f) SCALE = scaleNum / scaleDen;
    Mesh out = organs.tumor();
    for (size_t i = 0; i + 2 < out.mVertices.size(); i += 3) {
        const Vec3 v(out.mVertices[i], out.mVertices[i+1], out.mVertices[i+2]);
        out.mVertices[i]   = -v.x * SCALE;
        out.mVertices[i+1] =  v.y * SCALE;
        out.mVertices[i+2] = -v.z * SCALE;
    }
    const bool ok = out.exportStlFile(outStlPath);
    std::cout << "[TumorExport] liverDiam=aabb  num=" << std::setprecision(2) << scaleNum << "  den=" << scaleDen
              << "  SCALE=" << SCALE << std::defaultfloat << std::setprecision(6)
              << "  triangles=" << (out.mIndices.size() / 3) << "  -> " << outStlPath << std::endl;
    if (stats) { stats->scaleNum = scaleNum; stats->scaleDen = scaleDen; stats->scale = SCALE;
                 stats->triangles = (int)(out.mIndices.size() / 3); stats->path = outStlPath; }
    return ok;
}

}

#include "engine/Objective.h"
#include "engine/Validate.h"

#include <Eigen/Dense>

#include <omp.h>
#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>

namespace cmdr {

ParamsV3R makeParamsV3R(const SceneScale& sc, const GeometricLabels& labels,
                        const std::vector<uint8_t>& liverLabels, const std::vector<uint8_t>& targetLabels,
                        const Config& cfg, bool verbose)
{

    ParamsV3R p;
    p.verbose         = verbose;
    p.log_every       = 100;
    p.save_debug_jpg  = false;
    p.tx_range        = sc.cmaLocalT;
    p.ty_range        = sc.cmaLocalT;
    p.tz_range        = sc.cmaLocalT;
    p.rx_range = cfg.rxRange; p.ry_range = cfg.ryRange; p.rz_range = cfg.rzRange;
    p.scale_lo = cfg.scaleLo; p.scale_hi = cfg.scaleHi;
    p.scene_diag      = sc.sceneDiag;
    p.jitter_local_t  = sc.cmaLocalT;
    p.jitter_global_t = sc.cmaGlobalT;
    p.src_voxel_ratio = cfg.srcVoxelRatio;
    p.tgt_voxel_ratio = cfg.tgtVoxelRatio;
    p.maxgen = cfg.maxgen; p.lambda = cfg.lambda; p.tolfun = cfg.tolfun; p.tolx = cfg.tolx;
    p.update_interval = cfg.updateInterval;
    p.min_match_ratio = cfg.minMatchRatio;
    p.penalty_value   = cfg.penaltyValue;

    p.quadrant_mask        = cfg.quadrantMask;
    p.region_labels        = labels.region.labels;
    p.lr_labels            = labels.lr.labels;
    p.full_rmse_use_subset = false;
    p.use_arvis_filter     = cfg.useArVisFilter;
    p.beta_rim_weight      = std::max(0.0f, cfg.betaRimWeight);
    p.use_caudal_only      = cfg.useCaudalOnly;
    p.search_mode          = CmaesRefineV3R::SearchMode::SEVEN_DOF;
    p.gamma_redge_weight   = std::max(0.0f, cfg.gammaRedgeWeight);
    p.bidirectional_matching   = false;
    p.bidirectional_all_points = false;

    p.lambda_label_weight    = 0.0f;
    p.label_participate_mask = cfg.labelParticipate;
    const bool labelTermWanted = cfg.labelHardGate;
    if (labelTermWanted && !liverLabels.empty() && !targetLabels.empty()) {
        p.lab_src_orig          = liverLabels;
        p.lab_tgt_full          = targetLabels;
        p.lambda_label_weight   = cfg.lambdaLabel;
        p.lambda_label_mismatch = cfg.lambdaMismatch;
        for (int c = 0; c < kNumClasses; c++) p.label_class_weight[c] = 1.0f;
        p.label_hard_gate     = cfg.labelHardGate;
        p.label_hard_keep_far = cfg.labelHardKeepFar;
        p.label_hard_bidir    = cfg.labelHardBidir;
        p.label_auto_balance  = false;
    }
    return p;
}

CmaesRefineV3R::LabelTermCfg makeLabelCfg(const ParamsV3R& p, const VoxelSession& session)
{

    CmaesRefineV3R::LabelTermCfg lab;
    const bool gate_path = p.label_hard_gate && p.label_hard_keep_far &&
                           !session.labSrcVoxel.empty() && !session.labTgtVoxel.empty();
    const bool label_path = (((p.lambda_label_weight > 0.0f) || (p.lambda_label_mismatch > 0.0f)) &&
                             !session.labSrcVoxel.empty() && !session.labTgtVoxel.empty()) || gate_path;
    if (label_path) {
        lab.src             = &session.labSrcVoxel;
        lab.tgt             = &session.labTgtVoxel;
        lab.lambda_match    = p.lambda_label_weight;
        lab.lambda_mismatch = p.lambda_label_mismatch;
        lab.participate     = p.label_participate_mask;
        lab.keep_far            = gate_path;
        lab.class_weight_direct = gate_path;
        for (int c = 0; c < kNumClasses; c++) lab.class_weight[c] = p.label_class_weight[c];
    }
    return lab;
}

Mat4 buildSrtMatrix(const SrtParams& srt, const Vec3& centroid)
{
    return CmaesRefine::build_srt_matrix_v3(srt, centroid);
}

Vec3 centroidOf(const std::vector<Vec3>& pts)
{
    return CmaesRefine::compute_centroid_v3(pts);
}

void applySrt(const Mat4& M, const std::vector<Vec3>& src, std::vector<Vec3>& dst)
{
    CmaesRefine::apply_srt_to_points(M, src, dst);
}

SrtParams decodePopulation(const double* x, const ParamsV3R& p)
{
    return CmaesRefineV3R::srt_from_population_v3r_mode(x, p);
}

void fillSessionIntoParams(ParamsV3R& p, const VoxelSession& session)
{
    p.voxel_to_orig    = session.voxelToOrig;
    p.subset_idx_voxel = session.subsetIdxVoxel;
    p.lab_src_voxel    = session.labSrcVoxel;
    p.lab_tgt_voxel    = session.labTgtVoxel;
}

EvalContext buildEvalContext(const std::vector<Vec3>& srcAfterJitter, const std::vector<Vec3>& tgtVoxel,
                             const ParamsV3R& p, int initMatched, int* postJitterMatched)
{
    static const std::vector<Vec3> kNoNormals;
    return CmaesRefineV3R::build_eval_context_v3r(srcAfterJitter, kNoNormals, tgtVoxel, p, initMatched,
                                                  p.subset_idx_voxel, postJitterMatched);
}

void rebuildCorrespondences(EvalContext& S, const SrtParams& curBest, const ParamsV3R& p)
{
    CmaesRefineV3R::rebuild_correspondences_v3r(S, curBest, p, p.subset_idx_voxel);
}

float innerObjective(const EvalContext& S, EvalScratch& W, const SrtParams& srt,
                     const CmaesRefineV3R::LabelTermCfg& labcfg, int& matched)
{
    static const std::vector<uint8_t> kEmpty;
    return CmaesRefineV3R::evaluate_one_v3r_weighted(S, W, srt, kEmpty, kEmpty, 0.0f, matched,
                                                     kEmpty, 0.0f, false, labcfg);
}

double fitnessOf(float rmse, int matched, const EvalContext& S, const ParamsV3R& p)
{
    const bool bad = (matched < S.matched_min_required) || (rmse == 0.0f);
    return bad ? (double)p.penalty_value : (double)rmse;
}

float computeFullRmseLocal(const SrtParams& jitter, const SrtParams& cmaBest,
                           const std::vector<Vec3>& liverVoxel, const std::vector<Vec3>& liverFull,
                           const std::vector<Vec3>& tgtFull, float maxDistSq)
{
    return CmaesRefine::compute_full_rmse_local(jitter, cmaBest, liverVoxel, liverFull, tgtFull, maxDistSq);
}

UnifiedMetrics unifiedMetricsRmse(const std::vector<float>& liverVerts,
                                  const std::vector<Vec3>& targetPoints, float maxDistSqRA)
{

    auto sourceCloud = std::make_shared<Reg3DCustom::PointCloud>();
    for (size_t i = 0; i + 2 < liverVerts.size(); i += 3)
        sourceCloud->addPoint(Vec3(liverVerts[i], liverVerts[i+1], liverVerts[i+2]));

    Reg3DCustom::NanoflannAdaptor adaptor(sourceCloud->points);
    auto tree = Reg3DCustom::buildKDTree(adaptor);

    float totalErr = 0.0f, sumSq = 0.0f, maxErr = 0.0f;
    int   count = 0;
    for (size_t i = 0; i < targetPoints.size(); i++) {
        size_t nn;  float d2;
        if (Reg3DCustom::searchKNN1(*tree, targetPoints[i], nn, d2)) {
            if (d2 < maxDistSqRA) {
                float d = std::sqrt(d2);
                totalErr += d;
                sumSq    += d*d;
                if (d > maxErr) maxErr = d;
                count++;
            }
        }
    }
    float n = count ? (float)count : 1.0f;
    UnifiedMetrics m;
    m.rmse  = std::sqrt(sumSq / n);
    m.avg   = totalErr / n;
    m.max   = maxErr;
    m.count = count;
    return m;
}

void ClassTreesPorted::build(const std::vector<Vec3>& positions, const std::vector<int>& subsetIdxVoxel,
                             const std::vector<uint8_t>& labSrcVoxel, uint16_t participate)
{
    for (int c = 0; c < kNumClasses; c++) { pts[c].clear(); idx[c].clear(); adaptor[c].reset(); tree[c].reset(); }
    for (int vi : subsetIdxVoxel) {
        if (vi < 0 || (size_t)vi >= positions.size()) continue;
        const uint8_t c = ((size_t)vi < labSrcVoxel.size()) ? labSrcVoxel[(size_t)vi] : (uint8_t)255;
        if (c >= kNumClasses) continue;
        if (!((participate >> c) & 1u)) continue;
        pts[c].push_back(positions[(size_t)vi]);
        idx[c].push_back(vi);
    }
    for (int c = 0; c < kNumClasses; c++) {
        if (pts[c].empty()) continue;
        adaptor[c] = std::make_unique<Reg3DCustom::NanoflannAdaptor>(pts[c]);
        tree[c]    = Reg3DCustom::buildKDTree(*adaptor[c]);
    }
}

int ClassTreesPorted::match(const Vec3& p, uint8_t c, float maxDistSq, uint16_t participate, float* outDistSq) const
{
    if (c >= kNumClasses) return -1;
    if (!((participate >> c) & 1u)) return -1;
    if (!tree[c]) return -1;
    size_t nnLocal; float distSq;
    if (Reg3DCustom::searchKNN1(*tree[c], p, nnLocal, distSq) && distSq < maxDistSq && nnLocal < idx[c].size()) {
        if (outDistSq) *outDistSq = distSq;
        return idx[c][nnLocal];
    }
    return -1;
}

namespace {

std::string f9(double v)  { std::ostringstream o; o << std::setprecision(9) << v; return o.str(); }
std::string bits(float v) { uint32_t u; std::memcpy(&u, &v, 4); char b[16]; std::snprintf(b, sizeof b, "0x%08X", u); return b; }

}

}

namespace cmdr {

}

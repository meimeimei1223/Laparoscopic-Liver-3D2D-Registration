#pragma once
#ifndef CMAES_REFINE_V3R_H
#define CMAES_REFINE_V3R_H

#include "CmaesRefineV3.h"
#include "LiverLeftRightLabel.h"
#include "DepthUtils.h"

#include <vector>
#include <cstdint>
#include <unordered_set>
#include <algorithm>
#include <memory>
#include <cmath>
#include <atomic>
#include <sstream>
#include <limits>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace CmaesRefineV3R {

inline bool   g_v3rParallelRuns   = true;
inline int    g_v3rLastRunThreads  = 1;
inline double g_v3rLastRunLoopMs   = 0.0;

enum class SearchMode : uint8_t {
    SEVEN_DOF       = 0,
    SIX_DOF_RIGID   = 1,
    FOUR_DOF_XYRXRY = 2,
};

inline int dim_for_search_mode(SearchMode m) {
    switch (m) {
        case SearchMode::SEVEN_DOF:       return 7;
        case SearchMode::SIX_DOF_RIGID:   return 6;
        case SearchMode::FOUR_DOF_XYRXRY: return 4;
    }
    return 7;
}

inline const char* name_of_search_mode(SearchMode m) {
    switch (m) {
        case SearchMode::SEVEN_DOF:       return "7-DoF";
        case SearchMode::SIX_DOF_RIGID:   return "6-DoF-rigid";
        case SearchMode::FOUR_DOF_XYRXRY: return "4-DoF-xyRxRy";
    }
    return "?";
}

struct ParamsV3R : public CmaesRefine::ParamsV3 {

    uint8_t quadrant_mask = LiverLeftRightLabel::QUAD_ALL;

    std::vector<uint8_t> region_labels;
    std::vector<uint8_t> lr_labels;

    bool full_rmse_use_subset = false;

    std::vector<int> voxel_to_orig;

    std::vector<int> subset_idx_voxel;

    bool use_arvis_filter = false;

    std::vector<uint8_t> arvis_orig;

    std::vector<uint8_t> is_rim_orig;

    std::vector<float> tgt_boundary_dist_full;

    float rim_tgt_threshold_px = 12.0f;

    float beta_rim_weight = 0.0f;

    std::vector<uint8_t> is_redge_orig;
    float gamma_redge_weight = 0.0f;

    std::vector<uint8_t> lab_src_orig;
    std::vector<uint8_t> lab_tgt_full;
    float    lambda_label_weight   = 0.0f;
    float    lambda_label_mismatch = 0.0f;

    bool     label_hard_gate       = false;

    bool     label_hard_keep_far   = true;

    bool     label_hard_bidir      = false;

    bool     label_auto_balance    = false;

    uint16_t label_participate_mask = 0x00FF;

    float    label_class_weight[LABEL_N_CLASS] = {1,1,1,1,1,1,1,1};

    std::vector<uint8_t> arvis_voxel;

    std::vector<uint8_t> is_rim_src_voxel;

    std::vector<uint8_t> is_redge_src_voxel;

    std::vector<uint8_t> is_rim_tgt_voxel;

    std::vector<uint8_t> lab_src_voxel;
    std::vector<uint8_t> lab_tgt_voxel;

    bool use_caudal_only = false;

    uint8_t arvis_caudal_combine = 0;

    std::vector<uint8_t> is_caudal_orig;

    std::vector<uint8_t> is_caudal_voxel;

    SearchMode search_mode = SearchMode::SEVEN_DOF;
};

inline CmaesRefine::SRTParamsV3 srt_from_population_v3r_mode(
    const double* pop_k, const ParamsV3R& p)
{
    using CmaesRefine::SRTParamsV3;
    SRTParamsV3 s;
    switch (p.search_mode) {
    case SearchMode::SEVEN_DOF: {

        s.tx     = (float)(pop_k[0] * p.tx_range);
        s.ty     = (float)(pop_k[1] * p.ty_range);
        s.tz     = (float)(pop_k[2] * p.tz_range);
        s.rx_deg = (float)(pop_k[3] * p.rx_range);
        s.ry_deg = (float)(pop_k[4] * p.ry_range);
        s.rz_deg = (float)(pop_k[5] * p.rz_range);
        s.scale  = p.scale_lo
                 + (float)((pop_k[6] + 1.0) * 0.5)
                       * (p.scale_hi - p.scale_lo);
        return s;
    }
    case SearchMode::SIX_DOF_RIGID: {

        s.tx     = (float)(pop_k[0] * p.tx_range);
        s.ty     = (float)(pop_k[1] * p.ty_range);
        s.tz     = (float)(pop_k[2] * p.tz_range);
        s.rx_deg = (float)(pop_k[3] * p.rx_range);
        s.ry_deg = (float)(pop_k[4] * p.ry_range);
        s.rz_deg = (float)(pop_k[5] * p.rz_range);
        s.scale  = 1.0f;
        return s;
    }
    case SearchMode::FOUR_DOF_XYRXRY: {

        s.tx     = (float)(pop_k[0] * p.tx_range);
        s.ty     = (float)(pop_k[1] * p.ty_range);
        s.tz     = 0.0f;
        s.rx_deg = (float)(pop_k[2] * p.rx_range);
        s.ry_deg = (float)(pop_k[3] * p.ry_range);
        s.rz_deg = 0.0f;
        s.scale  = 1.0f;
        return s;
    }
    }
    return s;
}

inline CmaesRefine::SRTParamsV3 srt_from_xvec_v3r_mode(
    const double* x, const ParamsV3R& p)
{
    return srt_from_population_v3r_mode(x, p);
}

inline std::vector<int> build_voxel_to_orig(
    const std::vector<glm::vec3>& full_liver,
    const std::vector<glm::vec3>& voxel_liver)
{
    std::vector<int> voxel_to_orig(voxel_liver.size(), -1);
    if (full_liver.empty() || voxel_liver.empty()) {
        return voxel_to_orig;
    }

    Reg3DCustom::NanoflannAdaptor adaptor(full_liver);
    auto tree = Reg3DCustom::buildKDTree(adaptor);

    for (size_t i = 0; i < voxel_liver.size(); i++) {
        size_t nnIdx;
        float  dist_sq;
        if (Reg3DCustom::searchKNN1(*tree, voxel_liver[i], nnIdx, dist_sq)) {
            voxel_to_orig[i] = (int)nnIdx;
        }

    }
    return voxel_to_orig;
}

inline std::vector<int> filter_by_quadrant(
    const std::vector<int>&       voxel_to_orig,
    const std::vector<uint8_t>&   region_labels,
    const std::vector<uint8_t>&   lr_labels,
    uint8_t                        quadrant_mask)
{
    std::vector<int> out;
    out.reserve(voxel_to_orig.size());

    if (quadrant_mask == LiverLeftRightLabel::QUAD_ALL) {
        for (int i = 0; i < (int)voxel_to_orig.size(); i++) {
            out.push_back(i);
        }
        return out;
    }

    std::vector<int> subset_orig =
        LiverLeftRightLabel::makeQuadrantSubsetIdx(
            region_labels, lr_labels, quadrant_mask);
    std::unordered_set<int> orig_set(subset_orig.begin(), subset_orig.end());

    for (int i = 0; i < (int)voxel_to_orig.size(); i++) {
        const int idx_orig = voxel_to_orig[i];
        if (idx_orig >= 0 && orig_set.count(idx_orig) > 0) {
            out.push_back(i);
        }
    }
    return out;
}

struct LabelTermCfg {
    const std::vector<uint8_t>* src = nullptr;
    const std::vector<uint8_t>* tgt = nullptr;
    float    lambda_match    = 0.0f;
    float    lambda_mismatch = 0.0f;
    uint16_t participate     = 0x00FF;
    float    class_weight[LABEL_N_CLASS] = {1,1,1,1,1,1,1,1};

    bool     keep_far        = false;

    bool     class_weight_direct = false;

    bool bonusOn() const {
        return lambda_match > 0.0f && src && tgt && !src->empty() && !tgt->empty();
    }
    bool penaltyOn() const {
        return lambda_mismatch > 0.0f && src && tgt && !src->empty() && !tgt->empty();
    }
    bool active() const { return bonusOn() || penaltyOn() || keep_far; }
};

inline std::vector<uint8_t> derive_label_src_voxel(
    const std::vector<uint8_t>& lab_orig,
    const std::vector<int>&     voxel_to_orig)
{
    if (lab_orig.empty() || voxel_to_orig.empty()) return {};
    std::vector<uint8_t> out(voxel_to_orig.size(), LABEL_UNLABELED);
    for (size_t k = 0; k < voxel_to_orig.size(); k++) {
        const int io = voxel_to_orig[k];
        if (io >= 0 && (size_t)io < lab_orig.size()) {
            out[k] = lab_orig[(size_t)io];
        }
    }
    return out;
}

inline std::vector<uint8_t> derive_label_tgt_voxel(
    const std::vector<glm::vec3>& tgt_full,
    const std::vector<uint8_t>&   lab_tgt_full,
    const std::vector<glm::vec3>& tgt_voxel)
{
    if (lab_tgt_full.empty() || tgt_full.empty() || tgt_voxel.empty() ||
        lab_tgt_full.size() != tgt_full.size())
    {
        return {};
    }

    Reg3DCustom::NanoflannAdaptor adaptor(tgt_full);
    auto tree = Reg3DCustom::buildKDTree(adaptor);

    std::vector<uint8_t> out(tgt_voxel.size(), LABEL_UNLABELED);
    for (size_t i = 0; i < tgt_voxel.size(); i++) {
        size_t nnIdx;
        float  dist_sq;
        if (Reg3DCustom::searchKNN1(*tree, tgt_voxel[i], nnIdx, dist_sq)) {
            out[i] = lab_tgt_full[nnIdx];
        }
    }
    return out;
}

struct LabelClassTrees {
    std::vector<glm::vec3> pts[LABEL_N_CLASS];
    std::vector<int>       idx[LABEL_N_CLASS];
    std::vector<std::unique_ptr<Reg3DCustom::NanoflannAdaptor>> adaptor;
    std::vector<std::unique_ptr<Reg3DCustom::KDTree3D>>         tree;

    LabelClassTrees() : adaptor(LABEL_N_CLASS), tree(LABEL_N_CLASS) {}

    LabelClassTrees(const LabelClassTrees&)            = delete;
    LabelClassTrees& operator=(const LabelClassTrees&) = delete;
    LabelClassTrees(LabelClassTrees&&)                 = delete;
    LabelClassTrees& operator=(LabelClassTrees&&)      = delete;

    bool build(const std::vector<glm::vec3>& positions,
               const std::vector<int>&       subset_idx_voxel,
               const std::vector<uint8_t>&   lab_src_voxel,
               uint16_t                      participate)
    {
        for (int c = 0; c < LABEL_N_CLASS; c++) { pts[c].clear(); idx[c].clear(); }
        for (int vi : subset_idx_voxel) {
            if (vi < 0 || (size_t)vi >= positions.size()) continue;
            const uint8_t c = ((size_t)vi < lab_src_voxel.size())
                                  ? lab_src_voxel[(size_t)vi] : (uint8_t)255;
            if (c >= LABEL_N_CLASS) continue;
            if (!((participate >> c) & 1u)) continue;
            pts[c].push_back(positions[(size_t)vi]);
            idx[c].push_back(vi);
        }
        bool any = false;
        for (int c = 0; c < LABEL_N_CLASS; c++) {
            if (pts[c].empty()) { adaptor[c].reset(); tree[c].reset(); continue; }
            adaptor[c] = std::make_unique<Reg3DCustom::NanoflannAdaptor>(pts[c]);
            tree[c]    = Reg3DCustom::buildKDTree(*adaptor[c]);
            any = true;
        }
        return any;
    }

    int match(const glm::vec3& p, uint8_t c, float max_dist_sq,
              uint16_t participate,
              long& drop_unlabelled, long& drop_no_class,
              float* out_dist_sq = nullptr) const
    {
        if (c >= LABEL_N_CLASS)              { drop_unlabelled++; return -1; }
        if (!((participate >> c) & 1u))      { drop_no_class++;   return -1; }
        if (!tree[c])                        { drop_no_class++;   return -1; }
        size_t nn_local; float dist_sq;
        if (Reg3DCustom::searchKNN1(*tree[c], p, nn_local, dist_sq)
            && dist_sq < max_dist_sq
            && nn_local < idx[c].size()) {
            if (out_dist_sq) *out_dist_sq = dist_sq;
            return idx[c][nn_local];
        }
        return -1;
    }
};

inline bool label_hard_gate_active(const ParamsV3R& params) {
    return params.label_hard_gate &&
           !params.lab_src_voxel.empty() && !params.lab_tgt_voxel.empty();
}

inline float label_hard_search_bound(const ParamsV3R& params, float max_dist_sq) {
    return params.label_hard_keep_far ? std::numeric_limits<float>::max()
                                      : max_dist_sq;
}

inline int build_label_gate_reverse(
    const std::vector<glm::vec3>& src_positions,
    const std::vector<glm::vec3>& tgt_points,
    const std::vector<int>&       subset_idx_voxel,
    const ParamsV3R&              params,
    float                         max_dist_sq,
    std::vector<int>&             src_to_eval_out)
{
    src_to_eval_out.assign(src_positions.size(), -1);
    if (tgt_points.empty() || params.lab_tgt_voxel.size() != tgt_points.size())
        return 0;

    std::vector<int> all_tgt(tgt_points.size());
    for (size_t i = 0; i < all_tgt.size(); i++) all_tgt[i] = (int)i;
    LabelClassTrees tgtTrees;
    tgtTrees.build(tgt_points, all_tgt, params.lab_tgt_voxel,
                   params.label_participate_mask);

    const float bound = label_hard_search_bound(params, max_dist_sq);
    long dropUnlab = 0, dropNoClass = 0;
    int  n = 0;
    for (int vi : subset_idx_voxel) {
        if (vi < 0 || (size_t)vi >= src_positions.size()) continue;
        const uint8_t c = ((size_t)vi < params.lab_src_voxel.size())
                              ? params.lab_src_voxel[(size_t)vi] : (uint8_t)255;
        const int t = tgtTrees.match(src_positions[(size_t)vi], c, bound,
                                     params.label_participate_mask,
                                     dropUnlab, dropNoClass);
        if (t >= 0) { src_to_eval_out[(size_t)vi] = t; n++; }
    }
    return n;
}

inline std::atomic<bool> g_hardGateRebuildAnnounced{false};

inline std::atomic<bool> g_topkWidenAnnounced{false};

inline float evaluate_one_v3r_weighted(
    const CmaesRefine::EvalContextStaticV3& S,
    CmaesRefine::EvalContextScratchV3&      W,
    const CmaesRefine::SRTParamsV3&         srt,
    const std::vector<uint8_t>&             is_rim_src_voxel,
    const std::vector<uint8_t>&             is_rim_tgt_voxel,
    float                                    beta,
    int&                                     matched_out,

    const std::vector<uint8_t>&             is_redge_src_voxel = {},
    float                                    gamma = 0.0f,

    bool                                     bidir_all_points = false,

    const LabelTermCfg&                     lab = LabelTermCfg{})
{
    using namespace CmaesRefine;

    const bool lab_bonus   = lab.bonusOn();
    const bool lab_penalty = lab.penaltyOn();

    auto label_boost = [&](size_t j, size_t i) -> float {
        if (!lab_bonus) return 0.0f;
        if (j >= lab.src->size() || i >= lab.tgt->size()) return 0.0f;
        const uint8_t ls = (*lab.src)[j], lt = (*lab.tgt)[i];
        if (ls != lt || ls >= LABEL_N_CLASS) return 0.0f;
        if (!((lab.participate >> ls) & 1u)) return 0.0f;
        return lab.class_weight[ls];
    };

    auto class_w = [&](size_t j) -> float {
        if (!lab.class_weight_direct || !lab.src) return 1.0f;
        if (j >= lab.src->size()) return 1.0f;
        const uint8_t ls = (*lab.src)[j];
        if (ls >= LABEL_N_CLASS) return 1.0f;
        if (!((lab.participate >> ls) & 1u)) return 1.0f;
        return lab.class_weight[ls];
    };

    long n_lab_pairs = 0, n_lab_mismatch = 0;
    auto count_mismatch = [&](size_t j, size_t i) {
        if (!lab_penalty) return;
        if (j >= lab.src->size() || i >= lab.tgt->size()) return;
        const uint8_t ls = (*lab.src)[j], lt = (*lab.tgt)[i];
        if (ls >= LABEL_N_CLASS || lt >= LABEL_N_CLASS) return;
        if (!((lab.participate >> ls) & 1u) && !((lab.participate >> lt) & 1u)) return;
        n_lab_pairs++;
        if (ls != lt) n_lab_mismatch++;
    };

    const glm::mat4 M = build_srt_matrix_v3(srt, S.centroid);

    apply_srt_to_points(M, S.base_positions, W.work_positions);

    const size_t T = S.tgt_points.size();
    float sumSq_w = 0.0f;
    float w_sum   = 0.0f;
    int   count   = 0;
    for (size_t i = 0; i < T; i++) {
        const int j = S.tgt_to_eval[i];
        if (j < 0) continue;
        const glm::vec3 d  = W.work_positions[(size_t)j] - S.tgt_points[i];
        const float     sq = glm::dot(d, d);
        if (sq < S.max_dist_sq || lab.keep_far) {

            float boost_rim   = 0.0f;
            float boost_redge = 0.0f;
            if (i < is_rim_tgt_voxel.size()) {
                const uint8_t tgt_b = is_rim_tgt_voxel[i];
                if ((size_t)j < is_rim_src_voxel.size())
                    boost_rim = (float)(is_rim_src_voxel[(size_t)j] & tgt_b);
                if ((size_t)j < is_redge_src_voxel.size())
                    boost_redge = (float)(is_redge_src_voxel[(size_t)j] & tgt_b);
            }

            const float w = class_w((size_t)j)
                                * (1.0f + beta * boost_rim + gamma * boost_redge)
                            + lab.lambda_match * label_boost((size_t)j, i);
            count_mismatch((size_t)j, i);
            sumSq_w += w * sq;
            w_sum   += w;
            count++;
        }
    }

    if (!S.src_to_eval.empty()) {
        const size_t NS = W.work_positions.size();
        for (size_t k = 0; k < NS; k++) {
            const bool k_rim   = (k < is_rim_src_voxel.size())   && (is_rim_src_voxel[k]   != 0);
            const bool k_redge = (k < is_redge_src_voxel.size()) && (is_redge_src_voxel[k] != 0);

            const bool k_lab   = (lab_bonus || lab.keep_far) && lab.src &&
                                 (k < lab.src->size()) &&
                                 ((*lab.src)[k] < LABEL_N_CLASS);
            if (!bidir_all_points && !k_rim && !k_redge && !k_lab) continue;
            if (k >= S.src_to_eval.size()) break;
            const int t = S.src_to_eval[k];
            if (t < 0) continue;
            const glm::vec3 d  = W.work_positions[k] - S.tgt_points[(size_t)t];
            const float     sq = glm::dot(d, d);
            if (sq < S.max_dist_sq || lab.keep_far) {
                const uint8_t tgt_b = ((size_t)t < is_rim_tgt_voxel.size())
                                          ? is_rim_tgt_voxel[(size_t)t] : (uint8_t)0;
                const float boost_rim   = (float)((uint8_t)(k_rim   ? 1 : 0) & tgt_b);
                const float boost_redge = (float)((uint8_t)(k_redge ? 1 : 0) & tgt_b);
                const float w = class_w(k)
                                    * (1.0f + beta * boost_rim + gamma * boost_redge)
                                + lab.lambda_match * label_boost(k, (size_t)t);
                sumSq_w += w * sq;
                w_sum   += w;
            }
        }
    }

    matched_out     = count;
    W.matched_count = count;

    if (count == 0 || w_sum <= 0.0f) {
        W.last_rmse = 9.9f;
        return 9.9f;
    }
    float rmse = std::sqrt(sumSq_w / w_sum);

    if (lab_penalty && n_lab_pairs > 0) {
        const float rate = (float)n_lab_mismatch / (float)n_lab_pairs;
        rmse *= (1.0f + lab.lambda_mismatch * rate);
    }

    W.last_rmse = rmse;
    return W.last_rmse;
}

inline CmaesRefine::EvalContextStaticV3 build_eval_context_v3r(
    const std::vector<glm::vec3>& src_positions,
    const std::vector<glm::vec3>& src_normals,
    const std::vector<glm::vec3>& tgt_points,
    const ParamsV3R&              params,
    int                           init_matched,
    const std::vector<int>&       subset_idx_voxel,
    int*                          out_post_jitter_matched = nullptr)
{
    using namespace CmaesRefine;
    EvalContextStaticV3 S;

    if (src_positions.empty() || tgt_points.empty() ||
        subset_idx_voxel.empty()) {
        if (params.verbose) {
            std::cerr << "[V3R] build_eval_context: empty src ("
                      << src_positions.size() << "), tgt ("
                      << tgt_points.size() << "), or subset ("
                      << subset_idx_voxel.size() << "); aborting build."
                      << std::endl;
        }
        if (out_post_jitter_matched) *out_post_jitter_matched = 0;
        return S;
    }

    S.tgt_points = tgt_points;

    S.base_positions = src_positions;
    S.base_normals   = src_normals;

    S.centroid = compute_centroid_v3(S.base_positions);

    constexpr float kRefSceneDiag = 7.36f;
    const float max_dist = params.scene_diag * (1.0f / kRefSceneDiag);
    S.max_dist_sq = max_dist * max_dist;

    std::vector<glm::vec3> liver_subset;
    liver_subset.reserve(subset_idx_voxel.size());
    for (int vi : subset_idx_voxel) {

        if (vi >= 0 && (size_t)vi < S.base_positions.size()) {
            liver_subset.push_back(S.base_positions[(size_t)vi]);
        }
    }
    if (liver_subset.empty()) {
        if (params.verbose) {
            std::cerr << "[V3R] build_eval_context: subset mapped to "
                         "empty cloud; aborting build." << std::endl;
        }

        S.base_positions.clear();
        return S;
    }

    const bool hard_gate = label_hard_gate_active(params);
    LabelClassTrees classTrees;
    if (hard_gate) {
        classTrees.build(S.base_positions, subset_idx_voxel,
                         params.lab_src_voxel, params.label_participate_mask);
    }

    Reg3DCustom::NanoflannAdaptor adaptor(liver_subset);
    auto tree = Reg3DCustom::buildKDTree(adaptor);

    S.tgt_to_eval.assign(S.tgt_points.size(), -1);
    int   post_jitter_matched = 0;
    float post_jitter_sumSq   = 0.0f;
    long  gate_dropped_unlabelled = 0, gate_dropped_noclass = 0;
    long  gate_far_pairs = 0;
    const float gate_bound = label_hard_search_bound(params, S.max_dist_sq);
    for (size_t i = 0; i < S.tgt_points.size(); i++) {
        size_t nn_local;
        float  dist_sq;
        if (hard_gate) {
            const uint8_t c = (i < params.lab_tgt_voxel.size())
                                  ? params.lab_tgt_voxel[i] : (uint8_t)255;
            const int vi = classTrees.match(S.tgt_points[i], c, gate_bound,
                                            params.label_participate_mask,
                                            gate_dropped_unlabelled,
                                            gate_dropped_noclass, &dist_sq);
            if (vi >= 0) {
                if (dist_sq >= S.max_dist_sq) gate_far_pairs++;
                S.tgt_to_eval[i] = vi;
                post_jitter_matched++;

                const float d = std::sqrt(dist_sq);
                post_jitter_sumSq += d * d;
            }
            continue;
        }
        if (Reg3DCustom::searchKNN1(*tree, S.tgt_points[i], nn_local, dist_sq)
            && dist_sq < S.max_dist_sq) {

            S.tgt_to_eval[i] = subset_idx_voxel[nn_local];
            post_jitter_matched++;

            const float d = std::sqrt(dist_sq);
            post_jitter_sumSq += d * d;
        }
    }

    if (post_jitter_matched == 0) {
        S.initial_rmse = 0.0f;
    } else {
        S.initial_rmse = std::sqrt(post_jitter_sumSq
                                   / (float)post_jitter_matched);
    }

    if (hard_gate && params.label_hard_bidir) {

        const int n_src_corr = build_label_gate_reverse(
            S.base_positions, S.tgt_points, subset_idx_voxel, params,
            S.max_dist_sq, S.src_to_eval);
        if (params.verbose) {
            std::cout << "[V3R] gate bidir: " << n_src_corr
                      << " reverse corr  (subset=" << subset_idx_voxel.size()
                      << ")" << std::endl;
        }
    } else if (params.bidirectional_matching) {
        S.src_to_eval.assign(S.base_positions.size(), -1);
        Reg3DCustom::NanoflannAdaptor tgt_adaptor(S.tgt_points);
        auto tgt_tree = Reg3DCustom::buildKDTree(tgt_adaptor);
        int n_src_corr = 0;
        for (int vi : subset_idx_voxel) {
            if (vi < 0 || (size_t)vi >= S.base_positions.size()) continue;
            size_t nn_t;
            float  dist_sq;
            if (Reg3DCustom::searchKNN1(*tgt_tree, S.base_positions[(size_t)vi],
                                        nn_t, dist_sq)
                && dist_sq < S.max_dist_sq) {
                S.src_to_eval[(size_t)vi] = (int)nn_t;
                n_src_corr++;
            }
        }
        if (params.verbose) {
            std::cout << "[V3R] bidir src_to_eval: " << n_src_corr
                      << " reverse corr  (subset=" << subset_idx_voxel.size()
                      << ", tgt=" << S.tgt_points.size() << ")" << std::endl;
        }
    } else {
        S.src_to_eval.clear();
    }

    (void)init_matched;
    int min_ok = (int)(post_jitter_matched * params.min_match_ratio);
    if (min_ok < 10) min_ok = 10;
    S.matched_min_required = min_ok;

    if (params.verbose) {
        std::cout << "[V3R] build_eval_context"
                  << "  src=" << S.base_positions.size()
                  << "  subset=" << liver_subset.size()
                  << "  tgt=" << S.tgt_points.size()
                  << "  session_init_matched=" << init_matched
                  << "  post_jitter_matched=" << post_jitter_matched
                  << "  matched_min=" << S.matched_min_required
                  << (hard_gate
                        ? ("  [hard-gate dropped unlabelled=" +
                           std::to_string(gate_dropped_unlabelled) +
                           " no-src-class=" + std::to_string(gate_dropped_noclass) +
                           " far-kept=" + std::to_string(gate_far_pairs) + "]")
                        : std::string())
                  << "  post_jitter_rmse=" << S.initial_rmse
                  << "  max_dist=" << std::sqrt(S.max_dist_sq) << "m"
                  << "  scene_diag=" << params.scene_diag
                  << std::endl;
    }

    if (out_post_jitter_matched) *out_post_jitter_matched = post_jitter_matched;

    return S;
}

inline void rebuild_correspondences_v3r(
    CmaesRefine::EvalContextStaticV3& S,
    const CmaesRefine::SRTParamsV3&   cur_best,
    const ParamsV3R&                  params,
    const std::vector<int>&           subset_idx_voxel)
{
    using namespace CmaesRefine;

    if (S.base_positions.empty() || S.tgt_points.empty() ||
        subset_idx_voxel.empty()) {
        if (params.verbose) {
            std::cerr << "[V3R] rebuild_correspondences: empty context"
                      << " or subset; skipping refresh." << std::endl;
        }
        return;
    }

    const glm::mat4 M = build_srt_matrix_v3(cur_best, S.centroid);

    std::vector<glm::vec3> transformed;
    apply_srt_to_points(M, S.base_positions, transformed);

    std::vector<glm::vec3> subset_transformed;
    subset_transformed.reserve(subset_idx_voxel.size());
    for (int vi : subset_idx_voxel) {
        if (vi >= 0 && (size_t)vi < transformed.size()) {
            subset_transformed.push_back(transformed[(size_t)vi]);
        }
    }
    if (subset_transformed.empty()) {

        return;
    }

    if (label_hard_gate_active(params)) {
        LabelClassTrees classTrees;
        classTrees.build(transformed, subset_idx_voxel,
                         params.lab_src_voxel, params.label_participate_mask);
        long dropUnlab = 0, dropNoClass = 0, farKept = 0;
        int  kept = 0;
        const float bound = label_hard_search_bound(params, S.max_dist_sq);
        for (size_t i = 0; i < S.tgt_points.size(); i++) {
            const uint8_t c = (i < params.lab_tgt_voxel.size())
                                  ? params.lab_tgt_voxel[i] : (uint8_t)255;
            float d2 = 0.0f;
            const int vi = classTrees.match(S.tgt_points[i], c, bound,
                                            params.label_participate_mask,
                                            dropUnlab, dropNoClass, &d2);
            S.tgt_to_eval[i] = vi;
            if (vi >= 0) {
                kept++;
                if (d2 >= S.max_dist_sq) farKept++;
            }
        }

        if (!g_hardGateRebuildAnnounced.exchange(true)) {
            std::ostringstream os;
            os << "[V3R] rebuild(hard-gate): kept=" << kept
               << "  drop_unlabelled=" << dropUnlab
               << "  drop_no_src_class=" << dropNoClass
               << "  far_kept=" << farKept
               << (params.label_hard_keep_far ? "" : " (keep_far OFF: far pairs dropped)")
               << "  (of " << S.tgt_points.size()
               << " tgt voxels; sample from one run)\n";
            std::cout << os.str() << std::flush;
        }
    } else {
        Reg3DCustom::NanoflannAdaptor adaptor(subset_transformed);
        auto tree = Reg3DCustom::buildKDTree(adaptor);

        for (size_t i = 0; i < S.tgt_points.size(); i++) {
            size_t nn_local;
            float  dist_sq;
            if (Reg3DCustom::searchKNN1(*tree, S.tgt_points[i], nn_local, dist_sq)
                && dist_sq < S.max_dist_sq) {
                S.tgt_to_eval[i] = subset_idx_voxel[nn_local];
            } else {
                S.tgt_to_eval[i] = -1;
            }
        }
    }

    if (label_hard_gate_active(params) && params.label_hard_bidir) {

        build_label_gate_reverse(transformed, S.tgt_points, subset_idx_voxel,
                                 params, S.max_dist_sq, S.src_to_eval);
    } else if (params.bidirectional_matching) {
        S.src_to_eval.assign(S.base_positions.size(), -1);
        Reg3DCustom::NanoflannAdaptor tgt_adaptor(S.tgt_points);
        auto tgt_tree = Reg3DCustom::buildKDTree(tgt_adaptor);
        for (int vi : subset_idx_voxel) {
            if (vi < 0 || (size_t)vi >= transformed.size()) continue;
            size_t nn_t;
            float  dist_sq;
            if (Reg3DCustom::searchKNN1(*tgt_tree, transformed[(size_t)vi],
                                        nn_t, dist_sq)
                && dist_sq < S.max_dist_sq) {
                S.src_to_eval[(size_t)vi] = (int)nn_t;
            }
        }
    }
}

inline void run_one_bipop_v3r(
    CmaesRefine::RunContext& rc,
    const ParamsV3R&         params)
{
    using namespace CmaesRefine;

    if (!rc.liver_voxel_positions || !rc.liver_full_positions
        || !rc.tgt_voxel_points    || !rc.tgt_full_points) {
        std::cerr << "[V3R] run_one_bipop: null input pointer(s); "
                     "Run aborted." << std::endl;
        rc.best_rmse_inner = 9.9f;
        rc.best_rmse_full  = rc.rmse_before;
        rc.improved        = false;
        rc.stop_reason     = "NullInput";
        return;
    }
    if (rc.liver_voxel_positions->empty() || rc.tgt_voxel_points->empty()) {
        std::cerr << "[V3R] run_one_bipop: empty liver_voxel or tgt_voxel; "
                     "Run aborted." << std::endl;
        rc.best_rmse_inner = 9.9f;
        rc.best_rmse_full  = rc.rmse_before;
        rc.improved        = false;
        rc.stop_reason     = "EmptyInput";
        return;
    }

    const glm::vec3 c_jitter = compute_centroid_v3(*rc.liver_voxel_positions);

    auto step_now    = []{ return std::chrono::high_resolution_clock::now(); };
    using step_ms    = std::chrono::duration<double, std::milli>;
    const auto t_step_t0 = step_now();

    SRTParamsV3            jitter_used = rc.jitter;
    std::vector<glm::vec3> liver_after_jitter;
    std::vector<glm::vec3> liver_normals_after_jitter;
    int                    post_jitter_matched = 0;

    const bool is_quad_all =
        (params.quadrant_mask == LiverLeftRightLabel::QUAD_ALL);

    const int min_required_for_retry = std::max(
        10,
        (int)(params.subset_idx_voxel.size() * 0.05));

    int   jitter_retry = 0;
    float sigma_factor = 1.0f;
    while (true) {
        const glm::mat4 M_jitter_local =
            build_srt_matrix_v3(jitter_used, c_jitter);
        liver_after_jitter.clear();
        apply_srt_to_points(M_jitter_local,
                            *rc.liver_voxel_positions, liver_after_jitter);
        liver_normals_after_jitter.clear();

        rc.ctx = build_eval_context_v3r(
            liver_after_jitter,
            liver_normals_after_jitter,
            *rc.tgt_voxel_points,
            params,
            rc.init_matched,
            params.subset_idx_voxel,
            &post_jitter_matched);

        if (is_quad_all) break;

        if (post_jitter_matched >= min_required_for_retry) break;

        if (jitter_retry >= 3) break;

        sigma_factor *= 0.5f;
        jitter_used.tx     *= 0.5f;
        jitter_used.ty     *= 0.5f;
        jitter_used.tz     *= 0.5f;
        jitter_used.rx_deg *= 0.5f;
        jitter_used.ry_deg *= 0.5f;
        jitter_used.rz_deg *= 0.5f;
        jitter_used.scale   = 1.0f + (jitter_used.scale - 1.0f) * 0.5f;
        jitter_retry++;
        std::cerr << "[V3R] jitter retry " << jitter_retry
                  << "/3: sigma_factor=" << sigma_factor
                  << "  post_jitter_matched=" << post_jitter_matched
                  << " < " << min_required_for_retry
                  << "  (Q=" << LiverLeftRightLabel::quadrantMaskString(
                         params.quadrant_mask) << ")"
                  << std::endl;
    }

    if (!is_quad_all
        && jitter_retry >= 3
        && post_jitter_matched < min_required_for_retry) {
        std::cerr << "[V3R] WARNING: jitter retry exhausted, "
                  << "starting from un-jittered pose"
                  << "  (Q=" << LiverLeftRightLabel::quadrantMaskString(
                         params.quadrant_mask) << ")"
                  << std::endl;
        jitter_used = SRTParamsV3{};
        liver_after_jitter = *rc.liver_voxel_positions;
        liver_normals_after_jitter.clear();
        rc.ctx = build_eval_context_v3r(
            liver_after_jitter,
            liver_normals_after_jitter,
            *rc.tgt_voxel_points,
            params,
            rc.init_matched,
            params.subset_idx_voxel,
            &post_jitter_matched);
    }

    rc.jitter = jitter_used;

    const auto t_step_t1 = step_now();
    const double t_step_build_eval =
        step_ms(t_step_t1 - t_step_t0).count();

    if (rc.ctx.base_positions.empty() || rc.ctx.tgt_points.empty()) {
        std::cerr << "[V3R] run_one_bipop: build_eval_context failed; "
                     "Run aborted." << std::endl;
        rc.best_rmse_inner = 9.9f;
        rc.best_rmse_full  = rc.rmse_before;
        rc.improved        = false;
        rc.stop_reason     = "EmptyContext";
        return;
    }

    if (params.verbose) {
        std::cout << "[V3R] Run " << (rc.run_index + 1)
        << "  " << (rc.is_local_regime ? "Local" : "Global")
        << "  sigma0=" << rc.sigma0
        << "  cma_seed=" << rc.cma_seed
        << "  mode=" << name_of_search_mode(params.search_mode)
        << "(DIM=" << dim_for_search_mode(params.search_mode) << ")"
        << std::endl;
    }

    const int DIM = dim_for_search_mode(params.search_mode);
    double lb[7], ub[7], xstart[7];
    for (int d = 0; d < DIM; d++) {
        lb[d] = -1.0; ub[d] = 1.0; xstart[d] = 0.0;
    }
    cmaes_t* evo = cmaes_init(DIM, xstart, rc.sigma0,
                              params.lambda, lb, ub);
    if (rc.cma_seed != 0) {
        cmaes_set_seed(evo, (unsigned int)rc.cma_seed);
        if (params.verbose) {
            std::cout << "[V3R] Deterministic seed: " << rc.cma_seed
                      << std::endl;
        }
    }

    double best_x[7] = {0,0,0,0,0,0,0};
    float  best_rmse   = rc.ctx.initial_rmse;

    std::vector<EvalContextScratchV3> scratch_pool(1);

    const char* stop = nullptr;
    auto now = []{ return std::chrono::high_resolution_clock::now(); };
    using ms_dur = std::chrono::duration<double, std::milli>;

    const auto t_loop_start = now();
    double t_eval = 0.0, t_rebuild = 0.0;

    int gen = 0;
    for (gen = 0; gen < params.maxgen && !stop; gen++) {
        auto tg0 = now();

        double**            pop = cmaes_SamplePopulation(evo);
        std::vector<double> fval(evo->lambda);

        for (int k = 0; k < evo->lambda; k++) {
            SRTParamsV3 srt = srt_from_population_v3r_mode(pop[k], params);
            int   matched = 0;

            const bool rim_path =
                (((params.beta_rim_weight   > 0.0f) && !params.is_rim_src_voxel.empty()) ||
                 ((params.gamma_redge_weight > 0.0f) && !params.is_redge_src_voxel.empty()))
                && !params.is_rim_tgt_voxel.empty();

            const bool gate_path =
                params.label_hard_gate && params.label_hard_keep_far &&
                !params.lab_src_voxel.empty() && !params.lab_tgt_voxel.empty();
            const bool label_path =
                (((params.lambda_label_weight   > 0.0f) ||
                  (params.lambda_label_mismatch > 0.0f)) &&
                 !params.lab_src_voxel.empty() && !params.lab_tgt_voxel.empty())
                || gate_path;
            const bool weighted_path = rim_path || label_path;
            CmaesRefineV3R::LabelTermCfg labcfg;
            if (label_path) {
                labcfg.src             = &params.lab_src_voxel;
                labcfg.tgt             = &params.lab_tgt_voxel;
                labcfg.lambda_match    = params.lambda_label_weight;
                labcfg.lambda_mismatch = params.lambda_label_mismatch;
                labcfg.participate     = params.label_participate_mask;
                labcfg.keep_far            = gate_path;
                labcfg.class_weight_direct = gate_path;
                for (int c = 0; c < LABEL_N_CLASS; c++)
                    labcfg.class_weight[c] = params.label_class_weight[c];
            }
            float rmse;
            if (weighted_path) {
                rmse = evaluate_one_v3r_weighted(
                    rc.ctx, scratch_pool[0], srt,
                    params.is_rim_src_voxel,
                    params.is_rim_tgt_voxel,
                    params.beta_rim_weight,
                    matched,
                    params.is_redge_src_voxel,
                    params.gamma_redge_weight,
                    params.bidirectional_all_points,
                    labcfg);
            } else {
                rmse = evaluate_one_v3(rc.ctx, scratch_pool[0],
                                       srt, matched);
            }

            const bool bad = (matched < rc.ctx.matched_min_required)
                             || (rmse == 0.0f);
            fval[k] = bad ? (double)params.penalty_value : (double)rmse;

            if (fval[k] < best_rmse) {
                best_rmse = (float)fval[k];
                for (int d = 0; d < DIM; d++) best_x[d] = pop[k][d];
            }
        }

        auto tg1 = now();
        t_eval += ms_dur(tg1 - tg0).count();

        cmaes_UpdateDistribution(evo, fval.data());

        if (gen > 0 && gen % params.update_interval == 0) {
            auto tr0 = now();
            const SRTParamsV3 cur_best = srt_from_xvec_v3r_mode(best_x, params);
            rebuild_correspondences_v3r(rc.ctx, cur_best, params,
                                        params.subset_idx_voxel);
            auto tr1 = now();
            t_rebuild += ms_dur(tr1 - tr0).count();
        }

        if (params.verbose && (gen % params.log_every == 0)) {
            std::cout << "[V3R] Gen " << std::setw(4) << gen
                      << "  best=" << std::fixed << std::setprecision(5)
                      << best_rmse
                      << "  sigma=" << std::setprecision(4) << evo->sigma
                      << std::endl;
        }

        stop = cmaes_TestForTermination(evo, params.maxgen,
                                        params.tolfun, params.tolx);
    }

    const double t_loop_total = ms_dur(now() - t_loop_start).count();
    const int    evo_lambda   = evo->lambda;
    rc.generations            = evo->gen;
    rc.stop_reason            = stop ? stop : "MaxGen";
    cmaes_exit(evo);

    rc.best_srt        = srt_from_xvec_v3r_mode(best_x, params);
    rc.best_rmse_inner = best_rmse;

    rc.best_rmse_full = -1.0f;
    rc.improved       = false;

    if (params.verbose) {
        const int    total_evals    = rc.generations * evo_lambda;
        const double t_total        = t_loop_total;
        const double t_other        = t_total - t_eval - t_rebuild;
        const int    rebuild_calls  = (rc.generations - 1)
                                  / params.update_interval;

        std::cout << std::fixed << std::setprecision(1)
                  << "[V3R] === Run " << (rc.run_index + 1)
                  << " Time Breakdown (total " << (int)t_total
                  << " ms, " << total_evals << " evals) ===" << std::endl;
        if (t_total > 0.0) {
            std::cout << "[V3R]   evaluate_one (sum) : " << (int)t_eval
                      << " ms (" << (int)(100*t_eval/t_total) << "%)"
                      << std::endl
                      << "[V3R]   rebuild_corr (sum) : " << (int)t_rebuild
                      << " ms (" << (int)(100*t_rebuild/t_total) << "%)"
                      << "  [" << rebuild_calls << " calls]"
                      << std::endl
                      << "[V3R]   cmaes/log/other    : " << (int)t_other
                      << " ms (" << (int)(100*t_other/t_total) << "%)"
                      << std::endl;
        }
        std::cout << "[V3R]   build_eval_ctx     : "
                  << (int)t_step_build_eval << " ms"
                  << "   compute_full_rmse  : (deferred to top-K)"
                  << std::endl;
        std::cout << std::defaultfloat << std::setprecision(6)
                  << "[V3R] Run " << (rc.run_index + 1)
                  << "  best_inner=" << rc.best_rmse_inner
                  << "  best_full=(deferred)"
                  << "  stop="       << rc.stop_reason
                  << std::endl;
    }
}

}

#endif

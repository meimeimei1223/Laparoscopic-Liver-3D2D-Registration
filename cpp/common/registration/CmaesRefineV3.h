#pragma once
#ifndef CMAES_REFINE_V3_H
#define CMAES_REFINE_V3_H

#include <vector>
#include <string>
#include <cmath>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <unordered_map>
#include <memory>
#include <cstdint>
#include <random>
#include <algorithm>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

extern "C" {
#include "third_party/c-cmaes/wrapper/cmaes.h"
}

#include "mCutMesh.h"
#include "NoOpen3DRegistration.h"

namespace CmaesRefine {

struct SRTParamsV3 {
    float tx     = 0.0f;
    float ty     = 0.0f;
    float tz     = 0.0f;
    float rx_deg = 0.0f;
    float ry_deg = 0.0f;
    float rz_deg = 0.0f;
    float scale  = 1.0f;
};

struct ParamsV3 {

    float tx_range        = 0.5f;
    float ty_range        = 0.5f;
    float tz_range        = 0.5f;
    float rx_range        = 10.0f;
    float ry_range        = 10.0f;
    float rz_range        = 10.0f;
    float scale_lo        = 0.90f;
    float scale_hi        = 1.10f;

    float jitter_local_t  = 0.0f;
    float jitter_global_t = 0.0f;

    float min_match_ratio = 0.30f;
    float penalty_value   = 9.9f;

    int      maxgen   = 150;
    int      lambda   = 0;
    double   sigma0   = 0.3;
    double   tolfun   = 1e-6;
    double   tolx     = 1e-8;
    bool     verbose  = true;
    int      log_every    = 30;
    bool     save_debug_jpg = false;

    uint32_t rng_seed = 0;

    float src_voxel_ratio = 0.0f;
    float tgt_voxel_ratio = 0.0f;

    float scene_diag = 0.0f;

    int update_interval = 10;

    bool parallel_population = false;
    bool parallel_runs       = false;
    int  max_threads         = 0;

    bool bidirectional_matching = false;

    bool bidirectional_all_points = false;
};

struct EvalContextStaticV3 {

    std::vector<glm::vec3> base_positions;
    std::vector<glm::vec3> base_normals;

    glm::vec3 centroid = glm::vec3(0.0f);

    std::vector<int> tgt_to_eval;

    std::vector<int> src_to_eval;

    std::vector<glm::vec3> tgt_points;

    float max_dist_sq = 0.0f;

    int matched_min_required = 10;

    float initial_rmse = 0.0f;
};

struct alignas(64) EvalContextScratchV3 {

    std::vector<glm::vec3> work_positions;

    std::vector<glm::vec3> work_normals;

    int   matched_count = 0;
    float last_rmse     = 0.0f;
};

struct RunContext {

    int      run_index     = 0;
    bool     is_local_regime = true;
    uint32_t cma_seed      = 0;
    double   sigma0        = 0.3;
    SRTParamsV3 jitter;

    float rmse_before  = 0.0f;

    int   init_matched = 0;

    float max_dist_sq  = 0.0f;

    const std::vector<glm::vec3>* liver_full_positions = nullptr;
    const std::vector<glm::vec3>* liver_full_normals   = nullptr;

    const std::vector<glm::vec3>* liver_voxel_positions = nullptr;

    const std::vector<glm::vec3>* tgt_full_points      = nullptr;

    const std::vector<glm::vec3>* tgt_voxel_points     = nullptr;

    EvalContextStaticV3 ctx;

    SRTParamsV3 best_srt;
    float       best_rmse_inner = 0.0f;
    float       best_rmse_full  = 0.0f;
    bool        improved        = false;
    int         generations     = 0;
    std::string stop_reason;
};

inline float evaluate_one_v3(
    const EvalContextStaticV3& S,
    EvalContextScratchV3&      W,
    const SRTParamsV3&         srt,
    int&                       matched_out);

inline float compute_full_rmse_local(
    const SRTParamsV3&            jitter,
    const SRTParamsV3&            cma_best,
    const std::vector<glm::vec3>& liver_voxel,
    const std::vector<glm::vec3>& liver_full,
    const std::vector<glm::vec3>& tgt_full,
    float                         max_dist_sq);

inline void voxel_downsample_v3(
    const std::vector<glm::vec3>& in_points,
    float                         voxel_size,
    std::vector<glm::vec3>&       out_points);

inline glm::mat4 build_srt_matrix_v3(const SRTParamsV3& srt,
                                     const glm::vec3&   centroid)
{
    const float deg2rad = (float)(M_PI / 180.0);
    glm::mat4 T  = glm::translate(glm::mat4(1.0f),
                                 glm::vec3(srt.tx, srt.ty, srt.tz));
    glm::mat4 Rx = glm::rotate(glm::mat4(1.0f),
                               srt.rx_deg * deg2rad,
                               glm::vec3(1, 0, 0));
    glm::mat4 Ry = glm::rotate(glm::mat4(1.0f),
                               srt.ry_deg * deg2rad,
                               glm::vec3(0, 1, 0));
    glm::mat4 Rz = glm::rotate(glm::mat4(1.0f),
                               srt.rz_deg * deg2rad,
                               glm::vec3(0, 0, 1));
    glm::mat4 S  = glm::scale(glm::mat4(1.0f),
                             glm::vec3(srt.scale));
    glm::mat4 toCentroid   = glm::translate(glm::mat4(1.0f), -centroid);
    glm::mat4 fromCentroid = glm::translate(glm::mat4(1.0f),  centroid);
    return T * fromCentroid * Rz * Ry * Rx * S * toCentroid;
}

inline glm::vec3 compute_centroid_v3(const std::vector<glm::vec3>& verts)
{
    glm::vec3 centroid(0.0f);
    int cnt = 0;
    for (const glm::vec3& v : verts) {
        centroid += v;
        cnt++;
    }
    if (cnt > 0) centroid /= (float)cnt;
    return centroid;
}

inline void apply_srt_to_points(const glm::mat4&              M,
                                const std::vector<glm::vec3>& src,
                                std::vector<glm::vec3>&       dst)
{
    if (dst.size() != src.size()) dst.resize(src.size());
    for (size_t i = 0; i < src.size(); i++) {
        glm::vec4 p(src[i].x, src[i].y, src[i].z, 1.0f);
        glm::vec4 tp = M * p;
        dst[i] = glm::vec3(tp.x, tp.y, tp.z);
    }
}

inline void voxel_downsample_v3(
    const std::vector<glm::vec3>& in_points,
    float                         voxel_size,
    std::vector<glm::vec3>&       out_points)
{
    if (in_points.empty() || voxel_size <= 0.0f) {

        out_points = in_points;
        return;
    }

    auto in_pc = std::make_shared<Reg3DCustom::PointCloud>();
    in_pc->points = in_points;

    Reg3DCustom::NoOpen3DRegistration reg;
    auto out_pc = reg.voxelDownSample(in_pc, voxel_size);

    out_points = std::move(out_pc->points);
    if (out_points.size() > 1) {
        std::sort(out_points.begin(), out_points.end(),
                  [](const glm::vec3& a, const glm::vec3& b) {
                      if (a.x != b.x) return a.x < b.x;
                      if (a.y != b.y) return a.y < b.y;
                      return a.z < b.z;
                  });
    }
}

inline float evaluate_one_v3(const EvalContextStaticV3& S,
                             EvalContextScratchV3&      W,
                             const SRTParamsV3&         srt,
                             int&                       matched_out)
{

    const glm::mat4 M = build_srt_matrix_v3(srt, S.centroid);

    apply_srt_to_points(M, S.base_positions, W.work_positions);

    const size_t T = S.tgt_points.size();
    float sumSq = 0.0f;
    int   count = 0;
    for (size_t i = 0; i < T; i++) {
        int j = S.tgt_to_eval[i];
        if (j < 0) continue;
        glm::vec3 d  = W.work_positions[(size_t)j] - S.tgt_points[i];
        float     sq = glm::dot(d, d);
        if (sq < S.max_dist_sq) {
            sumSq += sq;
            count++;
        }
    }

    matched_out     = count;
    W.matched_count = count;

    if (count == 0) {
        W.last_rmse = 9.9f;
        return 9.9f;
    }

    W.last_rmse = std::sqrt(sumSq / (float)count);
    return W.last_rmse;
}

inline float compute_full_rmse_local(
    const SRTParamsV3&            jitter,
    const SRTParamsV3&            cma_best,
    const std::vector<glm::vec3>& liver_voxel,
    const std::vector<glm::vec3>& liver_full,
    const std::vector<glm::vec3>& tgt_full,
    float                         max_dist_sq)
{
    if (liver_full.empty() || tgt_full.empty()) {
        return 9.9f;
    }

    const glm::vec3 c_jitter = compute_centroid_v3(liver_voxel);
    const glm::mat4 M_jitter = build_srt_matrix_v3(jitter, c_jitter);

    std::vector<glm::vec3> voxel_after_jitter;
    apply_srt_to_points(M_jitter, liver_voxel, voxel_after_jitter);
    const glm::vec3 c_best = compute_centroid_v3(voxel_after_jitter);
    const glm::mat4 M_best = build_srt_matrix_v3(cma_best, c_best);

    std::vector<glm::vec3> after_jitter;
    apply_srt_to_points(M_jitter, liver_full, after_jitter);

    std::vector<glm::vec3> after_best;
    apply_srt_to_points(M_best, after_jitter, after_best);

    Reg3DCustom::NanoflannAdaptor adaptor(after_best);
    auto tree = Reg3DCustom::buildKDTree(adaptor);

    float     sumSq = 0.0f;
    int       count = 0;
    const long long n_tgt = (long long)tgt_full.size();

#ifdef _OPENMP
#pragma omp parallel for reduction(+:sumSq) reduction(+:count) schedule(static)
#endif
    for (long long i = 0; i < n_tgt; i++) {
        size_t nnIdx;
        float  dist_sq;
        if (Reg3DCustom::searchKNN1(*tree, tgt_full[(size_t)i], nnIdx, dist_sq)
            && dist_sq < max_dist_sq) {
            sumSq += dist_sq;
            count++;
        }
    }

    if (count == 0) return 9.9f;
    return std::sqrt(sumSq / (float)count);
}

}

#endif

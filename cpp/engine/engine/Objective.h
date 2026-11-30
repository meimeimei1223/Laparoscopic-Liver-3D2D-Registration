#pragma once

#include "engine/Types.h"
#include "engine/Target.h"

namespace cmdr {

using EvalContext = CmaesRefine::EvalContextStaticV3;
using EvalScratch = CmaesRefine::EvalContextScratchV3;
using ParamsV3R   = CmaesRefineV3R::ParamsV3R;

ParamsV3R makeParamsV3R(const SceneScale& sc,
                        const GeometricLabels& labels,
                        const std::vector<uint8_t>& liverLabels,
                        const std::vector<uint8_t>& targetLabels,
                        const Config& cfg, bool verbose);

CmaesRefineV3R::LabelTermCfg makeLabelCfg(const ParamsV3R& p, const VoxelSession& session);

Mat4 buildSrtMatrix(const SrtParams& srt, const Vec3& centroid);

Vec3 centroidOf(const std::vector<Vec3>& pts);

void applySrt(const Mat4& M, const std::vector<Vec3>& src, std::vector<Vec3>& dst);

SrtParams decodePopulation(const double* x, const ParamsV3R& p);

EvalContext buildEvalContext(const std::vector<Vec3>& srcAfterJitter,
                             const std::vector<Vec3>& tgtVoxel,
                             const ParamsV3R& p, int initMatched, int* postJitterMatched);

void fillSessionIntoParams(ParamsV3R& p, const VoxelSession& session);

void rebuildCorrespondences(EvalContext& S, const SrtParams& curBest, const ParamsV3R& p);

float innerObjective(const EvalContext& S, EvalScratch& W, const SrtParams& srt,
                     const CmaesRefineV3R::LabelTermCfg& labcfg, int& matched);

double fitnessOf(float rmse, int matched, const EvalContext& S, const ParamsV3R& p);

float computeFullRmseLocal(const SrtParams& jitter, const SrtParams& cmaBest,
                           const std::vector<Vec3>& liverVoxel,
                           const std::vector<Vec3>& liverFull,
                           const std::vector<Vec3>& tgtFull,
                           float maxDistSq);

struct UnifiedMetrics {
    float rmse  = 0.0f;
    float avg   = 0.0f;
    float max   = 0.0f;
    int   count = 0;
};

UnifiedMetrics unifiedMetricsRmse(const std::vector<float>& liverVerts,
                                  const std::vector<Vec3>& targetPoints,
                                  float maxDistSqRA);

}

#include <Eigen/Core>

namespace cmdr {


struct ClassTreesPorted {
    std::vector<Vec3> pts[kNumClasses];
    std::vector<int>  idx[kNumClasses];
    std::unique_ptr<Reg3DCustom::NanoflannAdaptor> adaptor[kNumClasses];
    std::unique_ptr<Reg3DCustom::KDTree3D>         tree[kNumClasses];
    ClassTreesPorted() = default;
    ClassTreesPorted(const ClassTreesPorted&) = delete;
    ClassTreesPorted& operator=(const ClassTreesPorted&) = delete;
    void build(const std::vector<Vec3>& positions, const std::vector<int>& subsetIdxVoxel,
               const std::vector<uint8_t>& labSrcVoxel, uint16_t participate);
    int  match(const Vec3& p, uint8_t c, float maxDistSq, uint16_t participate, float* outDistSq = nullptr) const;
};


}

namespace cmdr {

enum class ParamMode { AAA_METRES = 0, MM_FIXED = 1 };


}

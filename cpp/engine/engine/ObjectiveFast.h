#pragma once
#include "engine/Objective.h"

namespace cmdr {

UnifiedMetrics unifiedMetricsRmsePar(const std::vector<float>& liverVerts,
                                     const std::vector<Vec3>& targetPoints, float maxDistSqRA, int threads);

float computeFullRmseLocalDet(const SrtParams& jitter, const SrtParams& cmaBest, const std::vector<Vec3>& liverVoxel,
                              const std::vector<Vec3>& liverFull, const std::vector<Vec3>& tgtFull, float maxDistSq, int threads);

void fullRmseAfterBest(const SrtParams& jitter, const SrtParams& cmaBest, const std::vector<Vec3>& liverVoxel,
                       const std::vector<Vec3>& liverFull, std::vector<Vec3>& afterBest, Mat4& Mj, Mat4& Mb);
float fullRmseFromD2(const std::vector<float>& d2, float maxDistSq, int threads);
UnifiedMetrics metricsFromD2(const std::vector<float>& d2, float maxDistSqRA);

}

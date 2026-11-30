#include "engine/ObjectiveFast.h"

#include <omp.h>
#include <cmath>
#include <algorithm>
#include <memory>

namespace cmdr {

UnifiedMetrics unifiedMetricsRmsePar(const std::vector<float>& liverVerts,
                                     const std::vector<Vec3>& targetPoints, float maxDistSqRA, int threads)
{

    auto sourceCloud = std::make_shared<Reg3DCustom::PointCloud>();
    for (size_t i = 0; i + 2 < liverVerts.size(); i += 3)
        sourceCloud->addPoint(Vec3(liverVerts[i], liverVerts[i+1], liverVerts[i+2]));
    Reg3DCustom::NanoflannAdaptor adaptor(sourceCloud->points);
    auto tree = Reg3DCustom::buildKDTree(adaptor);

    const long n = (long)targetPoints.size();
    std::vector<float> D2((size_t)n);
    std::vector<unsigned char> found((size_t)n);
    #pragma omp parallel for schedule(static) num_threads(threads > 0 ? threads : 1)
    for (long i = 0; i < n; ++i) {
        size_t nn; float d2 = 0.0f;
        found[(size_t)i] = Reg3DCustom::searchKNN1(*tree, targetPoints[(size_t)i], nn, d2) ? 1 : 0;
        D2[(size_t)i] = d2;
    }

    float totalErr = 0.0f, sumSq = 0.0f, maxErr = 0.0f;
    int   count = 0;
    for (long i = 0; i < n; i++) {
        if (found[(size_t)i]) {
            const float d2 = D2[(size_t)i];
            if (d2 < maxDistSqRA) {
                float d = std::sqrt(d2);
                totalErr += d;
                sumSq    += d*d;
                if (d > maxErr) maxErr = d;
                count++;
            }
        }
    }
    float nf = count ? (float)count : 1.0f;
    UnifiedMetrics m;
    m.rmse  = std::sqrt(sumSq / nf);
    m.avg   = totalErr / nf;
    m.max   = maxErr;
    m.count = count;
    return m;
}

float computeFullRmseLocalDet(const SrtParams& jitter, const SrtParams& cmaBest, const std::vector<Vec3>& liverVoxel,
                              const std::vector<Vec3>& liverFull, const std::vector<Vec3>& tgtFull, float maxDistSq, int threads)
{
    if (liverFull.empty() || tgtFull.empty()) return 9.9f;

    const glm::vec3 c_jitter = CmaesRefine::compute_centroid_v3(liverVoxel);
    const glm::mat4 M_jitter = CmaesRefine::build_srt_matrix_v3(jitter, c_jitter);
    std::vector<glm::vec3> voxel_after_jitter;
    CmaesRefine::apply_srt_to_points(M_jitter, liverVoxel, voxel_after_jitter);
    const glm::vec3 c_best = CmaesRefine::compute_centroid_v3(voxel_after_jitter);
    const glm::mat4 M_best = CmaesRefine::build_srt_matrix_v3(cmaBest, c_best);
    std::vector<glm::vec3> after_jitter, after_best;
    CmaesRefine::apply_srt_to_points(M_jitter, liverFull, after_jitter);
    CmaesRefine::apply_srt_to_points(M_best, after_jitter, after_best);
    Reg3DCustom::NanoflannAdaptor adaptor(after_best);
    auto tree = Reg3DCustom::buildKDTree(adaptor);

    const long long n = (long long)tgtFull.size();
    const int T = threads > 0 ? threads : 1;
    std::vector<float> partSum((size_t)T, 0.0f);
    std::vector<int>   partCnt((size_t)T, 0);

    #pragma omp parallel for schedule(static, 1) num_threads(T)
    for (int t = 0; t < T; ++t) {
        const long long q = n / T, r = n % T;
        const long long lo = t * q + std::min<long long>(t, r), hi = lo + q + (t < r ? 1 : 0);
        float s = 0.0f; int c = 0;
        for (long long i = lo; i < hi; i++) {
            size_t nnIdx; float dist_sq;
            if (Reg3DCustom::searchKNN1(*tree, tgtFull[(size_t)i], nnIdx, dist_sq) && dist_sq < maxDistSq) { s += dist_sq; c++; }
        }
        partSum[(size_t)t] = s; partCnt[(size_t)t] = c;
    }
    float sumSq = 0.0f; int count = 0;
    for (int t = 0; t < T; ++t) { sumSq += partSum[(size_t)t]; count += partCnt[(size_t)t]; }
    if (count == 0) return 9.9f;
    return std::sqrt(sumSq / (float)count);
}

void fullRmseAfterBest(const SrtParams& jitter, const SrtParams& cmaBest, const std::vector<Vec3>& liverVoxel,
                       const std::vector<Vec3>& liverFull, std::vector<Vec3>& afterBest, Mat4& Mj, Mat4& Mb)
{
    const glm::vec3 c_jitter = CmaesRefine::compute_centroid_v3(liverVoxel);
    Mj = CmaesRefine::build_srt_matrix_v3(jitter, c_jitter);
    std::vector<glm::vec3> voxel_after_jitter;
    CmaesRefine::apply_srt_to_points(Mj, liverVoxel, voxel_after_jitter);
    const glm::vec3 c_best = CmaesRefine::compute_centroid_v3(voxel_after_jitter);
    Mb = CmaesRefine::build_srt_matrix_v3(cmaBest, c_best);
    std::vector<glm::vec3> after_jitter;
    CmaesRefine::apply_srt_to_points(Mj, liverFull, after_jitter);
    CmaesRefine::apply_srt_to_points(Mb, after_jitter, afterBest);
}

float fullRmseFromD2(const std::vector<float>& d2, float maxDistSq, int threads)
{
    const long long n = (long long)d2.size();
    const int T = threads > 0 ? threads : 1;
    std::vector<float> partSum((size_t)T, 0.0f); std::vector<int> partCnt((size_t)T, 0);
    #pragma omp parallel for schedule(static, 1) num_threads(T)
    for (int t = 0; t < T; ++t) {
        const long long q = n / T, r = n % T;
        const long long lo = t * q + std::min<long long>(t, r), hi = lo + q + (t < r ? 1 : 0);
        float s = 0.0f; int c = 0;
        for (long long i = lo; i < hi; i++) { const float v = d2[(size_t)i]; if (v < maxDistSq) { s += v; c++; } }
        partSum[(size_t)t] = s; partCnt[(size_t)t] = c;
    }
    float sumSq = 0.0f; int count = 0;
    for (int t = 0; t < T; ++t) { sumSq += partSum[(size_t)t]; count += partCnt[(size_t)t]; }
    if (count == 0) return 9.9f;
    return std::sqrt(sumSq / (float)count);
}

UnifiedMetrics metricsFromD2(const std::vector<float>& D2, float maxDistSqRA)
{
    float totalErr = 0.0f, sumSq = 0.0f, maxErr = 0.0f;
    int   count = 0;
    for (size_t i = 0; i < D2.size(); i++) {
        const float d2 = D2[i];
        if (d2 < maxDistSqRA) {
            float d = std::sqrt(d2);
            totalErr += d;
            sumSq    += d*d;
            if (d > maxErr) maxErr = d;
            count++;
        }
    }
    float nf = count ? (float)count : 1.0f;
    UnifiedMetrics m;
    m.rmse  = std::sqrt(sumSq / nf);
    m.avg   = totalErr / nf;
    m.max   = maxErr;
    m.count = count;
    return m;
}

}

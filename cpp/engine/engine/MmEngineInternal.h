#pragma once

#include "engine/MmEngine.h"
#include "engine/Objective.h"

#include <limits>
#include <memory>

namespace cmdr {
namespace mm {
namespace detail {

struct CompatTrees {
    int nCls = 0;
    std::vector<std::vector<Vec3>> pts;
    std::vector<std::vector<int>>  idx;
    std::vector<std::unique_ptr<Reg3DCustom::NanoflannAdaptor>> adaptor;
    std::vector<std::unique_ptr<Reg3DCustom::KDTree3D>>         tree;
    CompatTrees() = default;
    CompatTrees(const CompatTrees&) = delete;
    CompatTrees& operator=(const CompatTrees&) = delete;
    void build(const std::vector<Vec3>& positions, const std::vector<uint8_t>& labSrc,
               const CompatTable& compat, const std::vector<uint8_t>& classesPresent);
    int  match(const Vec3& p, uint8_t c, float bound, float* outD2) const;
};

struct Ctx {
    std::vector<Vec3> base, tgt;
    Vec3  centroid = Vec3(0.0f);
    std::vector<int> tgtToEval;
    float maxDistSq = 0.0f;
    int   matchedMin = 10;
    float initialRmseMm = 0.0f;
    int   matched = 0;
};

struct Frame {
    const CompatTable* compat = nullptr;
    std::vector<uint8_t> tgtClassesPresent;
    float maxDistSqV3R = 0.0f;
    float minMatchRatio = 0.3f; int minMatchAbs = 10; bool keepFar = true;
};

Ctx   buildCtx(const std::vector<Vec3>& srcAfterJitter, const std::vector<uint8_t>& labSrc,
               const std::vector<Vec3>& tgtVoxel, const std::vector<uint8_t>& labTgt, const Frame& F);
void  rebuildCtx(Ctx& S, const SrtParams& curBest, const std::vector<uint8_t>& labSrc,
                 const std::vector<uint8_t>& labTgt, const Frame& F);
float innerMm(const Ctx& S, std::vector<Vec3>& work, const SrtParams& srt, bool keepFar, int& matched);

std::vector<uint8_t> classesPresent(const std::vector<uint8_t>& labTgt, const CompatTable& compat);

}
}
}

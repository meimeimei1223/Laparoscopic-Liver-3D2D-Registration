#pragma once

#include "engine/Types.h"
#include "engine/Target.h"
#include "engine/Objective.h"

#include <functional>

namespace cmdr {

struct SessionSeeds {
    uint32_t outerSeed = 0;
    uint32_t cmaBase   = 0;
    uint32_t cmaSeed(int run) const { return cmaBase + (uint32_t)run; }
};
SessionSeeds sessionSeeds(uint32_t trialSeed, uint32_t callIdx);

struct OuterDraw {
    bool      isLocal = true;
    double    sigma0  = 0.0;
    SrtParams jitter;
    float     raw[8]  = {0};
};

std::array<OuterDraw, kNumStarts> bipopOuterRng(uint32_t outerSeed, const SceneScale& sc, const Config& cfg);

struct RunResult {
    int         run        = 0;
    bool        isLocal    = true;
    uint32_t    cmaSeed    = 0;
    double      sigma0     = 0.0;
    SrtParams   jitter;
    SrtParams   bestSrt;
    double      bestX[kDim] = {0};
    float       bestInner  = 0.0f;
    float       initialRmse = 0.0f;
    int         postJitterMatched = 0;
    int         generations = 0;
    std::string stopReason;
    int         rebuildCalls = 0;
    float       bestFull   = -1.0f;
    bool        improved   = false;
};

struct SessionInputs {
    const std::vector<Vec3>*    liverFull  = nullptr;
    const std::vector<Vec3>*    tgtFull    = nullptr;
    const VoxelSession*         voxel      = nullptr;
    const ParamsV3R*            params     = nullptr;
    const SceneScale*           scale      = nullptr;
    float                       rmseBefore = 0.0f;
    int                         initMatched = 0;
};

RunResult runOneBipop(int run, const OuterDraw& draw, uint32_t cmaSeed,
                      const SessionInputs& in, const Config& cfg);

struct SessionResult {
    Mat4        bestWorldMatrix = Mat4(1.0f);
    bool        improved        = false;
    int         bestRunIdx      = -1;
    float       rmseBefore      = 0.0f;
    float       bestFull        = 0.0f;
    SrtParams   bestJitter, bestSrt;
    std::string bestStopReason;
    int         totalGenerations = 0;
    std::array<RunResult, kNumStarts> runs{};
    VoxelSession voxelDiag;
};

void selectBest(SessionResult& r, const SessionInputs& in, const Config& cfg);

Mat4 composeFinalMatrix(const SrtParams& bestJitter, const SrtParams& bestSrt,
                        const std::vector<Vec3>& srcVoxel);

SessionResult runSession(const SessionInputs& in, const SessionSeeds& seeds, const Config& cfg);

struct SessionState {
    OrganSet         organs;
    uint32_t         trialSeed = 20260420u;
    uint32_t         callIdx   = 0;

    float            bestSessionCompRmse = FLT_MAX;
    OrganSnapshot    bestSessionSnapshot;
    bool             haveBestSnapshot = false;

    std::shared_ptr<Cloud> target;
    GeometricLabels  labels;
    SceneScale       scale;
    bool             useVerbatimDriver = false;
};

struct ExportStats {
    float scaleNum = 0.0f;
    float scaleDen = 0.0f;
    float scale    = 1.0f;
    int   triangles = 0;
    std::string path;
};

bool exportTumorStl(const OrganSet& organs, float originalLiverDiagMm,
                    const std::string& outStlPath, const Config& cfg, ExportStats* stats);

}

namespace cmdr {

struct SessionTrace {
    UnifiedMetrics                    phaseA;
    UnifiedMetrics                    phaseF;
    std::array<OuterDraw, kNumStarts> draws{};
    bool                              valid = false;
};

void setSessionTrace(SessionTrace* t);

RunResult runOneBipopVerbatim(int run, const OuterDraw& draw, uint32_t cmaSeed,
                              const SessionInputs& in, const Config& cfg);

void setRunOneImpl(int impl);

}

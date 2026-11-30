#include "engine/Types.h"

#include <cmath>

namespace cmdr {

SceneScale makeSceneScale(float sceneDiag, const Config& cfg)
{
    SceneScale s;
    s.sceneDiag    = sceneDiag;

    s.scaleRatio   = sceneDiag / cfg.refSceneDiag;
    s.maxDistRA    = cfg.refMaxDist * s.scaleRatio;
    s.maxDistSqRA  = s.maxDistRA * s.maxDistRA;
    s.cmaLocalT    = cfg.refCmaLocalT  * s.scaleRatio;
    s.cmaGlobalT   = cfg.refCmaGlobalT * s.scaleRatio;

    s.maxDistV3R   = sceneDiag * (1.0f / cfg.refSceneDiag);
    s.maxDistSqV3R = s.maxDistV3R * s.maxDistV3R;

    s.voxelSize    = cfg.srcVoxelRatio * sceneDiag;
    return s;
}

Pose7 Pose7::fromMatrix(const Mat4& M)
{
    Pose7 p;
    const float sx = glm::length(Vec3(M[0]));
    const float sy = glm::length(Vec3(M[1]));
    const float sz = glm::length(Vec3(M[2]));
    p.s = (sx + sy + sz) / 3.0f;
    for (int c = 0; c < 3; ++c)
        for (int r = 0; r < 3; ++r)
            p.R[c][r] = M[c][r] / p.s;
    p.t = Vec3(M[3]);
    return p;
}

const char* stageName(Stage s)
{
    switch (s) {
    case Stage::E0:  return "E0";
    case Stage::E1:  return "E1";
    case Stage::E1p: return "E1'";
    case Stage::E2:  return "E2";
    case Stage::E3:  return "E3";
    case Stage::E4:  return "E4";
    case Stage::E5:  return "E5";
    case Stage::E6:  return "E6";
    }
    return "?";
}

int ValidationReport::failures(Stage s) const
{
    int n = 0;
    for (const auto& r : rows)
        if (r.stage == s && !r.skipped && !r.advisory && !r.pass) ++n;
    return n;
}

}

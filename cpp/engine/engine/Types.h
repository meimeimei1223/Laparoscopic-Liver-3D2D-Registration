#pragma once

#include "engine/AaaReuse.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cmdr {

using Vec3 = glm::vec3;
using Mat3 = glm::mat3;
using Mat4 = glm::mat4;

using Cloud = Reg3DCustom::PointCloud;

using Mesh = mCutMesh;

using Intrinsics = Reg3DCustom::CameraIntrinsics;

using SrtParams = CmaesRefine::SRTParamsV3;

constexpr int     kNumClasses   = LABEL_N_CLASS;
constexpr uint8_t kUnlabeled    = LABEL_UNLABELED;
constexpr int     kNumOrgans    = 6;
constexpr int     kNumStarts    = 10;
constexpr int     kDim          = 7;

struct Pose7 {
    float s = 1.0f;
    Mat3  R = Mat3(1.0f);
    Vec3  t = Vec3(0.0f);

    static Pose7 fromMatrix(const Mat4& M);
};

struct Aabb {
    Vec3  mn     = Vec3( FLT_MAX);
    Vec3  mx     = Vec3(-FLT_MAX);
    Vec3  center = Vec3(0.0f);
    Vec3  mean   = Vec3(0.0f);
    float diag   = 0.0f;
    int   n      = 0;
    bool  valid  = false;
};

enum OrganIdx : int { LIVER = 0, PORTAL = 1, VEIN = 2, TUMOR = 3, SEGMENT = 4, GB = 5 };

struct OrganSet {
    std::array<Mesh, kNumOrgans> mesh;
    std::array<bool, kNumOrgans> present{};
    std::vector<uint8_t>         liverLabels;

    Mesh&       liver()       { return mesh[LIVER]; }
    const Mesh& liver() const { return mesh[LIVER]; }
    Mesh&       tumor()       { return mesh[TUMOR]; }
    const Mesh& tumor() const { return mesh[TUMOR]; }
};

struct OrganSnapshot {
    std::array<std::vector<float>, kNumOrgans> vertices;
    std::array<std::vector<float>, kNumOrgans> normals;
};

struct GeometricLabels {
    LiverRegionLabel::Result      region;
    LiverLeftRightLabel::Result   lr;
    LiverCranioCaudalLabel::Result cc;
    bool valid() const { return region.valid() && lr.valid() && cc.valid(); }
};

struct Config {

    uint32_t trialSeed      = 20260420u;
    int      ctrlGCount     = 100;
    uint8_t  quadrantMask   = 0x0F;
    int      initRotPreset  = 12;

    float    skirtThreshold = 0.05f;
    int      maskDilate     = 2;
    bool     flipY          = true;
    const char* objVertexFmt = "v %.6f %.6f %.6f\n";

    float    silhouetteCos      = 0.02f;
    float    longEdgeMultiplier = 0.0f;
    float    degenerateAreaEps  = 0.0f;
    float    componentMinRatio  = 0.01f;

    int      maskCloseIters     = 4;
    bool     maskKeepLargest    = false;
    int      occRadiusPx        = 25;
    float    occThresh          = 0.85f;
    float    outsideMaskDist    = 9999.0f;

    float    ySign  = -1.0f;
    float    zNear  = 0.01f;
    float    zFar   = 5.0f;
    float    sceneDiagMin = 1e-3f;

    float    prealignMinScaleChange = 0.02f;
    float    rimTargetMm            = 8.0f;
    int      regionSmoothIters      = 40;
    float    lrPureFrac             = 0.60f;
    float    lrFullFrac             = 0.70f;
    bool     lrFlipManual           = false;
    bool     ccFlipManual           = false;
    float    presetTiltDeg          = 20.0f;

    float    refSceneDiag   = 7.36f;
    float    refMaxDist     = 1.00f;
    float    refCmaLocalT   = 0.50f;
    float    refCmaGlobalT  = 1.50f;
    float    refZThresh     = 0.015f;
    float    srcVoxelRatio  = 0.015f;
    float    tgtVoxelRatio  = 0.015f;
    int      kdLeafSize     = 15;

    bool     labelHardGate     = true;
    bool     labelHardKeepFar  = true;
    bool     labelHardBidir    = false;
    uint16_t labelParticipate  = 0x00FF;
    float    lambdaLabel       = 0.0f;
    float    lambdaMismatch    = 0.0f;
    float    betaRimWeight     = 0.0f;
    float    gammaRedgeWeight  = 0.0f;
    bool     useArVisFilter    = false;
    bool     useCaudalOnly     = false;
    float    minMatchRatio     = 0.30f;
    int      minMatchAbs       = 10;
    float    penaltyValue      = 9.9f;

    float    rxRange   = 10.0f, ryRange = 10.0f, rzRange = 10.0f;
    float    scaleLo   = 0.90f, scaleHi = 1.10f;
    int      maxgen    = 150;
    int      lambda    = 0;
    double   tolfun    = 1e-6;
    double   tolx      = 1e-8;
    int      updateInterval = 10;
    double   sigma0LocalBase  = 0.3, sigma0LocalSpan  = 0.4;
    double   sigma0GlobalBase = 0.5, sigma0GlobalSpan = 0.5;
    float    jitterLocalRotDeg  = 10.0f;
    float    jitterGlobalRotDeg = 30.0f;
    float    jitterLocalScale0  = 0.95f, jitterLocalScaleSpan  = 0.10f;
    float    jitterGlobalScale0 = 0.90f, jitterGlobalScaleSpan = 0.20f;
    bool     parallelRuns = true;
    int      fullRmseThreads = 24;

    float    improvedDisplayThresh = 0.001f;

    bool     liverDiamInvariant = false;
};

struct SceneScale {
    float sceneDiag    = 0.0f;
    float scaleRatio   = 0.0f;
    float maxDistRA    = 0.0f;
    float maxDistSqRA  = 0.0f;
    float maxDistV3R   = 0.0f;
    float maxDistSqV3R = 0.0f;
    float cmaLocalT    = 0.0f;
    float cmaGlobalT   = 0.0f;
    float voxelSize    = 0.0f;
};
SceneScale makeSceneScale(float sceneDiag, const Config& cfg);

struct BestLine {
    int      session      = 0;
    uint32_t callIdx      = 0;
    uint32_t outerSeed    = 0;
    uint32_t cmaBase      = 0;
    float    rmseBefore   = 0.0f;
    float    rmseAfter    = 0.0f;
    int      bestRun      = -1;
    int      totalGens    = 0;
    float    bestFull     = 0.0f;
    bool     improved     = false;
    bool     accepted     = true;
    int      srcVoxels    = 0;
    int      tgtVoxels    = 0;
};

struct RefRun {
    bool        isLocal = true;
    double      sigma0  = 0.0;
    uint32_t    cmaSeed = 0;
    float       inner   = 0.0f;
    int         gens    = 0;
    std::string stop;
    float       full    = -1.0f;
};

struct ReferenceLog {
    std::string path;
    std::string patient, frameStem;
    uint32_t    trialSeed = 0;

    int   objVerts = 0, objFaces = 0;
    int   cleanDegenerate = 0, cleanSilhouette = 0;
    int   cleanVertsAfter = 0, cleanTrisAfter = 0;
    int   boundaryPixels = 0, occDropped = 0;
    int   kept = 0, zFiltered = 0, outOfFrame = 0, outOfMask = 0, total = 0;
    std::array<int, kNumClasses> labelHist{};
    int   labelUnlabeled = 0;
    Vec3  targetCenter = Vec3(0.0f); float targetDiag = 0.0f;

    float prealignS = 0.0f, srcDiagMm = 0.0f, tgtDiag = 0.0f;
    Vec3  srcCenter = Vec3(0.0f), tgtCenter = Vec3(0.0f);
    Vec3  sourceAabbCenter = Vec3(0.0f); float sourceAabbDiag = 0.0f;
    std::array<int, kNumClasses> liverLabelHist{};
    int   regionCore = 0, regionRim = 0, regionPost = 0;
    Vec3  dLr = Vec3(0.0f); int lrPureR = 0, lrBoundary = 0, lrPureL = 0;
    Vec3  dCc = Vec3(0.0f); int ccCranial = 0, ccCaudal = 0;
    Vec3  initCentroid = Vec3(0.0f), initTPos = Vec3(0.0f);

    float voxelSize = 0.0f; int srcVoxels = 0, tgtVoxels = 0;
    std::array<int, kNumClasses> srcVoxelHist{}, tgtVoxelHist{};
    int   gateKeep = 0, gateDropUnlab = 0, gateDropNoSrc = 0, subsetSize = 0;
    std::vector<int> srcVoxelsPerSession;

    float rmseBefore1 = 0.0f; int initMatched1 = 0;

    std::array<RefRun, kNumStarts> runs1{};
    int   bestRun1 = -1; float bestFull1 = 0.0f; float rmseAfter1 = 0.0f; int matchedAfter1 = 0;
    float finalRmse = 0.0f; int finalMatched = 0;

    std::vector<BestLine> sessions;

    float exportScale = 0.0f, exportDen = 0.0f; int exportTris = 0;
};

enum class Stage { E0, E1, E1p, E2, E3, E4, E5, E6 };
const char* stageName(Stage s);

struct CheckRow {
    Stage       stage;
    std::string name;
    std::string ref;
    std::string got;
    std::string tolerance;
    bool        pass = false;
    bool        skipped = false;
    bool        advisory = false;
};

struct ValidationReport {
    std::string            patient, frameStem;
    uint32_t               seed = 0;
    Stage                  until = Stage::E5;
    std::vector<CheckRow>  rows;
    std::vector<BestLine>  trajectory;
    int  failures(Stage s) const;
};

}

#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace cmdr {
namespace bridge {

constexpr int kClasses = 8;
constexpr uint8_t kUnlabeled = 255;

enum class Mode { AAA = 0, MM_FIXED = 1 };

struct Mat4f {
    std::array<float, 16> m{1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    float at(int row, int col) const { return m[(size_t)col * 4 + (size_t)row]; }
};

struct SimPose {
    double s = 1.0;
    double R[9] = {1,0,0, 0,1,0, 0,0,1};
    double t[3] = {0,0,0};
};
SimPose decompose(const Mat4f& M);

struct Inputs {

    std::string patient = "echoPt3";
    int         frame   = 0;
    uint32_t    seed    = 20260420u;

    std::string archivedObj;
    std::string depthBin;
    std::string maskPng;
    std::string labelPng;
    std::string intrinsicsTxt;
    std::string datasetKTxt;
    std::string modelDir;
    std::string workDir;

    std::vector<uint8_t> liverLabelsOverride;
    std::string tumorObjOverride;
    bool noTumor = false;

    std::string refLog;
    std::string refStl;

    Mode mode        = Mode::AAA;
    int  ctrlG       = 100;
    int  threads     = 24;
    int  e6Poses     = 20;
    int  presetOverride = -1;
    bool verbatimDriver = false;
};

struct LadderRow {
    std::string stage;
    std::string name, ref, got, tolerance;
    bool pass = false, skipped = false, advisory = false;
};
struct StageResult {
    bool        ok = false;
    std::string err;
    std::string stage;
    std::vector<LadderRow> rows;
    int  passed = 0, failed = 0, skippedRows = 0;
    bool ladderPass = false;
    double seconds = 0.0;
    std::string summary;
};

struct IntrinsicsLite { float fx = 0, fy = 0, cx = 0, cy = 0; int width = 0, height = 0; };

struct LoadResult : StageResult {
    IntrinsicsLite Kobj, Kdataset;
    bool  usedArchivedObj = true;
    int   objVerts = 0, objFaces = 0;
    int   maskW = 0, maskH = 0; long maskForeground = 0;
    std::array<int, kClasses> labelPx{}; int labelUnlabeled = 0, labelCoerced = 0;
    float depthMin = 0, depthMax = 0; bool haveDepth = false;
    int   liverVerts = 0, liverFaces = 0, tumorVerts = 0, tumorFaces = 0;
    std::array<int, kClasses> liverLabelHist{};
    float originalLiverDiagMm = 0;
    std::string recordedFlags;
    int   initRotPreset = 12;
    bool  haveRefLog = false; int refSessions = 0;
};

struct TargetResult : StageResult {
    int cleanupDegenerate = 0, cleanupSilhouette = 0, cleanupVertsAfter = 0, cleanupTrisAfter = 0;
    int boundaryPixels = 0, occDropped = 0, holeFilled = 0;
    int kept = 0, zFiltered = 0, outOfFrame = 0, outOfMask = 0;
    std::array<int, kClasses> cloudHist{}; int cloudUnlabeled = 0;
    float sceneDiagM = 0;
    float aabbCenterMm[3] = {0,0,0}; float aabbDiagMm = 0;
    float unitScale = 1000.0f;
};

struct InitPoseResult : StageResult {
    float prealignS = 0, srcDiagMm = 0, tgtDiagM = 0;
    float srcCenterMm[3] = {0,0,0}, tgtCenterM[3] = {0,0,0};
    float a = 1.0f;
    float dLr[3] = {0,0,0}, dCc[3] = {0,0,0};
    int regionCore = 0, regionRim = 0, regionPost = 0;
    int lrPureR = 0, lrBoundary = 0, lrPureL = 0, ccCranial = 0, ccCaudal = 0;
    float initCentroidM[3] = {0,0,0}, initTPosM[3] = {0,0,0};
    float unitScale = 1000.0f;
    Mat4f poseEng, poseCv;
};

struct SessionLine {
    int      session = 0;
    uint32_t callIdx = 0, outerSeed = 0, cmaBase = 0;
    float    rmseBefore = 0, rmseAfter = 0, bestFull = 0;
    int      bestRun = -1;
    int      totalGens = 0;
    bool     improved = false, accepted = true;
    int      srcVoxels = 0, tgtVoxels = 0;
};

struct CorrSample {
    std::vector<float>   src, tgt;
    std::vector<uint8_t> cls;
    std::vector<uint8_t> farFlag;
    int   nTotal = 0, nFar = 0;
    float maxDistMm = 0;
    bool  keepFar = true;
    int   matched = 0;
    float initialRmseMm = 0;
};

struct ExportResult : StageResult {
    std::string stlPath;
    float scaleNum = 0, scaleDen = 0, scale = 1;
    int   triangles = 0;
    bool  haveRefStl = false; int refTriangles = 0; float maxAbsDiff = -1; int exactVertices = 0;
    long long bytesRef = 0, bytesOurs = 0, firstByteDiff = -1; bool bytesIdentical = false;
};

struct CloudView {
    std::vector<float>   xyz;
    std::vector<uint8_t> label;
    std::vector<float>   boundaryDist;
};
struct OrganView {
    std::vector<float>    liverVerts;
    std::vector<uint32_t> liverFaces;
    std::vector<uint8_t>  liverLabels;
    std::vector<float>    tumorVerts;
    std::vector<uint32_t> tumorFaces;
    std::vector<float>    liverCtVerts;
    std::vector<float>    tumorCtVerts;
};

enum class Step { None = 0, Load, Target, InitPose, Voxel, Rmse, CtrlG, Export, E6 };

class Stage2Session {
public:
    Stage2Session();
    ~Stage2Session();
    Stage2Session(const Stage2Session&) = delete;
    Stage2Session& operator=(const Stage2Session&) = delete;

    void reset();
    bool canRun(Step s) const;

    LoadResult     loadInputs(const Inputs& in);
    TargetResult   buildTarget();
    InitPoseResult initPose();

    ExportResult   exportStl(const std::string& outStlPath = "");

    std::vector<LadderRow> ladder() const;

    Mode  mode() const;
    float unitScale() const;
    float scaleA() const;
    bool  targetCloud(CloudView& out) const;
    bool  organs(OrganView& out) const;
    bool  correspondences(CorrSample& out, int maxPairs = 3000) const;
    Mat4f poseEng() const;
    Mat4f poseCv() const;
    std::vector<SessionLine> trajectory() const;
    const Inputs& inputs() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
}

#include "engine/MmEngine.h"

namespace cmdr {
namespace bridge {

bool mmProblemFromStage2(const Stage2Session& s, mm::Problem& out, std::vector<uint32_t>* tumorFaces = nullptr,
                         float sceneDiagM = 0.0f, std::string* err = nullptr);

mm::Settings mmSettingsFromStage2(const Stage2Session& s);

struct MmRefineResult {
    bool        ok = false;
    std::string err;
    std::vector<mm::SessionLine> trajectory;
    mm::Pose    pose;
    float       a0 = 1, sceneDiagMm = 0;
    std::vector<float> modelXyzMm;
    std::vector<float> tumorXyzMm;
    std::string stlPath; float stlScale = 0;
    double      seconds = 0;
};

bool runMmRefine(const mm::Problem& P, const mm::Settings& S, int sessions,
                 const std::function<void(const mm::SessionLine&)>& cb, std::atomic<bool>* cancel,
                 MmRefineResult& out, const std::string& stlPath = "",
                 const std::vector<uint32_t>* tumorFaces = nullptr, float originalLiverDiagMm = 0.0f);

}
}

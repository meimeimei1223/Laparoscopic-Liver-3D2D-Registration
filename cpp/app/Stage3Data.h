#pragma once

#include <string>
#include <vector>
#include <array>
#include <cstdint>
#include <cstdio>
#include <chrono>
#include <mutex>
#include <atomic>
#include <memory>
#include "Common.h"
#include "Stage1Data.h"

namespace cm {

constexpr int kNumClass3 = 6;
constexpr uint8_t kRimRClass = 10, kRimLClass = 11;

constexpr int kCompatN = kNumClass3 + 2;

constexpr int kNumBands = 6;
inline const char* kBandKeys[kNumBands] = {"sil_R", "sil_L", "lig", "gb", "rim_R", "rim_L"};
enum BandIdx { B_SIL_R = 0, B_SIL_L = 1, B_LIG = 2, B_GB = 3, B_RIM_R = 4, B_RIM_L = 5 };

using Pt2 = std::array<double, 2>;
struct Band {
    bool present = false;
    bool absent = false;
    std::vector<std::vector<Pt2>> lines;
    double length() const;
};
struct BandsResult {
    bool ok = false; std::string err;
    std::string path, frameKey;
    std::string format; int version = 0; int nFramesTotal = 0;
    Band band[kNumBands];
    std::vector<std::array<float, 2>> dots[kNumBands];
    int nPresent() const { int n = 0; for (auto& b : band) if (b.present && !b.absent) ++n; return n; }
};

struct LabelGtResult {
    bool ok = false; std::string err;
    std::string pathCur, pathOld, pathMask;
    int W = 0, H = 0;
    std::vector<uint8_t> cur;
    std::vector<uint8_t> old;
    bool haveOld = false, haveMask = false, rule8 = false;
    long histCur[kNumClass3 + 3] = {0};
    long histOld[kNumClass + 1] = {0};
    long histCurRaw[256] = {0};
    long diffPx = 0;
    long coercedGe8 = 0, coerced5 = 0, coercedMaskOut = 0, inMaskUnlabeled = 0;
};

struct Labels3DResult {
    bool ok = false; std::string err;
    std::string path, savedAt;
    int nV = 0, nF = 0, objNV = 0;
    std::vector<uint8_t> region;
    std::vector<uint8_t> labels8;
    std::vector<std::vector<int>> rimR, rimL, falc;
    std::vector<int> gbBed, falciform;
    long regionHist[kNumClass3 + 1] = {0};
    long labels8Hist[kNumClass + 1] = {0};
    double centroid[3] = {0, 0, 0};
    int regionRimVersion = 0;
};

struct Cand {
    double R[9] = {1,0,0, 0,1,0, 0,0,1};
    double t[3] = {0, 0, 0};
    std::string source; double conf = 0, tre = -1; int view = 0, inp = 0;

    double centZ = 0;
    double frontFrac = 0, inImgFrac = 0;
    bool pass = false;
    double treCalc = -1;
};
struct CandResult {
    bool ok = false; std::string err;
    std::string path, patient, frameKey;
    std::string format; int version = 0; int nFrames = 0;
    std::vector<Cand> cands;
    int bestIdx = -1;
    int selIdx = -1;
    std::vector<double> gtPts; std::string gtPath;
};

struct CompatTable {
    bool m[kCompatN][kCompatN] = {};
    void setDefault() {
        for (int i = 0; i < kCompatN; ++i) for (int j = 0; j < kCompatN; ++j) m[i][j] = (i == j);
        m[0][2] = true; m[1][4] = true;
    }
    CompatTable() { setDefault(); }
};

enum RimCombine3 { RIMC_SUM = 0, RIMC_ALT = 1, RIMC_SUM3D = 2, RIMC_LINE = 3 };
inline const char* kRimCombineNames3[] = {"(a) normalized sum", "(b) alternating (odd = cloud, even = RIM)", "sum3d (RMSE_cloud + RMSE_line3D, mm)"};

enum LineMode3 { LINE_2D = 0, LINE_3D = 1 };
struct RimOpts3 {
    bool   enabled = false;
    int    combine = RIMC_SUM3D;
    int    lineMode = LINE_3D;
    double rMm = 5.0;
    bool   merge = false;

    bool   useR = true, useL = true, useF = true;
    bool   line3dVisible = true;
    bool   line3dVisSentinel = true;
    bool   line3dVisMinCount = true;
    bool   useG = false;
    std::string layersTag() const { std::string t; if (useR) t += 'R'; if (useL) t += 'L'; if (useF) t += 'F'; if (useG) t += 'G'; return t; }

    int    kernel = 0;
    double gmSFullPx = 100.0;
};

struct RimKernelCli3 { int kernel = 0; double sFullPx = 100.0; };
inline RimKernelCli3& rimKernelCli3() { static RimKernelCli3 k; return k; }

struct RimTraj3 {
    int session = 0; int kind = 0;
    double rmse0Mm = 0, rmseAfterMm = 0, d0 = 0, dAfter = 0, eBefore = 0, eAfter = 0;
    double bestRunRmseMm = -1, bestRunD = -1;
    bool improved = false, accepted = false;
    long evals = 0; double evalSeconds = 0;
};
inline const char* rimKindName3(int k) { return k == 0 ? "cloud" : (k == 1 ? "sum" : (k == 3 ? "total (3D)" : "RIM")); }

struct RimOverlay3 {
    int session = -1;
    int w = 0, h = 0, div = 4; bool merged = false;
    double D = 0;
    std::array<double, 3> d{}; std::array<long, 3> linePx{}; std::array<bool, 3> present{};
    std::vector<uint8_t> line, region;
    std::array<std::vector<std::array<float, 2>>, 3> hand;
    bool ok() const { return w > 0 && line.size() == size_t(w) * h; }

    bool has3d = false; Pose pose3d;
    double rmseCloud3d = -1, rmse3d = -1;
    std::array<double, 3> rmse3dLayer{}; std::array<long, 3> n3dLayer{};

    bool visOnly = false; std::array<std::vector<double>, 3> visSegCt;
};
enum Stage3InitMode { S3I_CAND = 0, S3I_PRESET = 1 };
struct MmTraj3 {
    int session = 0; float rmseBeforeMm = 0, rmseAfterMm = 0, rmseBefore = 0, rmseAfter = 0;
    int bestRun = -1, totalGens = 0; bool improved = false, accepted = true; int srcVox = 0, tgtVox = 0; double seconds = 0;
    double sigmaKept = -1;
    double eAccBefore = -1, eAccAfter = -1, eAccState = -1; long eAccN = -1;
};
struct MmResult3 {
    bool ok = false; std::string err;
    std::string initNote;
    int initMode = S3I_CAND; int candIdx = -1;
    size_t nCloud = 0, nModel = 0; int nCloudLabeled = 0;
    float a0 = 0, a0Diag = 0;
    long a0Samples = 0;
    float sceneDiagMm = 0;
    std::string compatDesc;
    std::vector<MmTraj3> traj;
    int improvedSessions = 0;
    double r6ZminFinalMm = 0; bool r6FailZ5 = false; double r6A0Frame = -1, r6AGroup = -1, r6K = -1;
    double sigmaTotal = 1, aFinal = 0;
    Pose poseInit, poseFinal;
    double rmseFirstBeforeMm = -1, rmseLastAfterMm = -1;
    double treBefore = -1, treAfter = -1;
    std::string csvPath;
    double seconds = 0;
    bool cancelled = false;

    Pose   poseFinalSim;
    std::string stlPath; float stlScale = 0;
    int  presetUsed = -1;
    double initSeconds = 0, engineSeconds = 0;
    long modelLabelHist[256] = {0};
    long cloudLabelHist[256] = {0};

    bool rimUsed = false; int rimCombine = 0; double rimR = 5.0; bool rimMerge = false;
    std::string rimNote;
    std::vector<RimTraj3> rimTraj;
    double rimDInit = -1, rimDFinal = -1;
    long rimEvals = 0; double rimEvalSeconds = 0;

    int rimLineMode = LINE_2D;
    std::array<double, 3> line3dLayerFinal{}; std::array<long, 3> line3dCount{};
};

struct Sil3dPrep; struct Sil3dViewResult;

}

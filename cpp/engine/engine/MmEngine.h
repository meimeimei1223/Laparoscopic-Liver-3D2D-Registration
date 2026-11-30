#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace cmdr {
namespace mm {

constexpr uint8_t kUnlabeled = 255;
constexpr int     kDim       = 7;
constexpr int     kNumStarts = 10;

struct Mat4f {
    std::array<float, 16> m{1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    float  at(int row, int col) const { return m[(size_t)col * 4 + (size_t)row]; }
    float& at(int row, int col)       { return m[(size_t)col * 4 + (size_t)row]; }
};
Mat4f mul(const Mat4f& A, const Mat4f& B);

struct CompatTable {
    std::vector<std::vector<uint8_t>> sets;
    static CompatTable identity(int nClasses);
    void   set(uint8_t tgtClass, const std::vector<uint8_t>& srcClasses);
    void   add(uint8_t tgtClass, uint8_t srcClass);
    bool   allows(uint8_t tgtClass, uint8_t srcClass) const;
    int    maxTargetClass() const { return (int)sets.size() - 1; }
    std::string describe() const;
};

enum class ScaleParam { SIGMA_AAA = 0, LOG_A = 1 };

struct Settings {
    uint32_t cmaSeedOffset   = 0u;
    uint32_t trialSeed       = 20260420u;

    float    refSceneDiag    = 7.36f;
    float    refMaxDist      = 1.00f;
    float    refCmaLocalT    = 0.50f;
    float    refCmaGlobalT   = 1.50f;
    float    srcVoxelRatio   = 0.015f;
    float    tgtVoxelRatio   = 0.015f;

    bool     keepFar         = true;
    float    minMatchRatio   = 0.30f;
    int      minMatchAbs     = 10;
    float    penaltyValue    = 9.9f;

    float    rxRange = 10.0f, ryRange = 10.0f, rzRange = 10.0f;
    float    scaleLo = 0.90f, scaleHi = 1.10f;
    int      maxgen = 150, lambda = 0;
    double   tolfun = 1e-6, tolx = 1e-8;
    int      updateInterval = 10;
    double   sigma0LocalBase = 0.3, sigma0LocalSpan = 0.4, sigma0GlobalBase = 0.5, sigma0GlobalSpan = 0.5;
    float    jitterLocalRotDeg = 10.0f, jitterGlobalRotDeg = 30.0f;
    float    jitterLocalScale0 = 0.95f, jitterLocalScaleSpan = 0.10f, jitterGlobalScale0 = 0.90f, jitterGlobalScaleSpan = 0.20f;
    bool     parallelRuns    = true;
    int      fullRmseThreads = 24;

    double     fitnessUnitMm = 0.0;
    ScaleParam scaleParam    = ScaleParam::SIGMA_AAA;
    double     logARange     = 0.09531017980432486;
    bool       optimiseScale = true;
    double     scalePriorKappaMm = 0;
    double     sigmaTotalLo = 0, sigmaTotalHi = 0;
    bool       verbose       = true;
};

struct Problem {

    std::vector<float>   cloudXyz;
    std::vector<uint8_t> cloudLabel;
    std::vector<float>   cloudRay;
    float                cloudScale0 = 1.0f;
    float                depthOffsetMm = 0.0f;
    float                sceneDiagMm = 0.0f;

    std::vector<float>   modelXyz;
    std::vector<uint8_t> modelLabel;
    Mat4f                pose0;
    std::vector<std::vector<float>> extraXyz;
    CompatTable          compat;
};

struct RunLine {
    int    run = 0; bool isLocal = true; uint32_t cmaSeed = 0; double sigma0 = 0;
    float  inner = 0;
    float  innerMm = 0;
    float  full = -1;
    int    gens = 0; std::string stop; bool improved = false;
    double eAccMm = -1;
};

struct SessionLine {
    int      session = 0; uint32_t callIdx = 0, outerSeed = 0, cmaBase = 0;
    float    rmseBefore = 0, rmseAfter = 0, bestFull = 0;
    float    rmseBeforeMm = 0, rmseAfterMm = 0, bestFullMm = 0;
    int      bestRun = -1;
    int      totalGens = 0;
    bool     improved = false, accepted = true;
    int      srcVoxels = 0, tgtVoxels = 0, matchedBefore = 0, matchedAfter = 0;
    std::array<RunLine, kNumStarts> runs{};
    double   seconds = 0;
    double   sigmaKept = -1;
    double   eAccBefore = -1, eAccAfter = -1, eAccState = -1; long eAccN = -1;
};

struct Pose {
    Mat4f  similarity;
    Mat4f  rigid;
    double sigmaTotal = 1;
    double a = 1;
};

struct CorrSample {
    std::vector<float>   src, tgt;
    std::vector<uint8_t> cls;
    std::vector<uint8_t> farFlag;
    int nTotal = 0, nFar = 0, matched = 0;
    float maxDistMm = 0, initialRmseMm = 0;
    std::array<int, 256> pairsPerClass{};
};

class ExtraTerm {
public:
    virtual ~ExtraTerm() = default;

    virtual double eval(const Mat4f& ctToCv, int slot) const = 0;

    virtual bool evalBatch(const std::vector<Mat4f>&  , std::vector<double>&  ) const { return false; }

    virtual bool hasBatch() const { return false; }

    virtual bool hasGuard() const { return false; }
    virtual void guardBegin(const Mat4f&  ) const {}
    virtual bool guardOk(const Mat4f&  , std::string*  ) const { return true; }
};
enum class Combine { SUM = 0, ALTERNATE_SESSIONS = 1, SUM3D = 2, LINE_ONLY = 3 };

enum class SessionKind { CLOUD = 0, SUM = 1, EXTRA = 2, SUM3D = 3 };

struct GenTask {
    int run = 0;
    std::array<float, 16> M{};
    bool line = false;
    std::array<double, 9> Ai{};
    std::array<double, 3> t{};
    double s = 1.0;
};
struct GenResult {
    float sumSq = 0.0f; int count = 0;
    std::array<double, 3> lineSum{};
    bool lineFallback = false;
};
class GenGpu {
public:
    virtual ~GenGpu() = default;
    virtual bool setTargets(const std::vector<float>& tgtVoxelXyz) = 0;
    virtual bool setRun(int run, const std::vector<float>& baseXyz, float maxDistSq, bool keepFar) = 0;
    virtual bool setTgtToEval(int run, const std::vector<int>& tgtToEval) = 0;
    virtual bool evaluate(const std::vector<GenTask>& tasks, std::vector<GenResult>& out) = 0;
    virtual std::string info() const = 0;

    virtual bool nnSetCloud(const std::vector<float>& xyz) = 0;
    virtual bool nnSetBase(const std::vector<float>& baseXyz, double maxDistBase) = 0;
    virtual bool nnQuery(const std::array<double, 16>& toBase, const std::vector<float>& actualXyz, float maxDistSq, std::vector<float>& d2) = 0;
};

struct ExtraHook {
    std::shared_ptr<const ExtraTerm> term;
    Combine combine = Combine::SUM;
    std::shared_ptr<GenGpu> gpu;

    std::shared_ptr<const ExtraTerm> add;
};
struct ExtraLine {
    int    session = 0; SessionKind kind = SessionKind::CLOUD;
    double rmse0Mm = 0, d0 = 0;
    double rmseAfterMm = 0, dAfter = 0;
    double eBefore = 0, eAfter = 0;
    double bestRunRmseMm = -1, bestRunD = -1;
    bool   improved = false, accepted = false;
    long   evals = 0;
    double evalSeconds = 0;
};

class Engine {
public:
    Engine(const Problem& problem, const Settings& settings);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    bool               ok() const;
    const std::string& error() const;
    const Settings&    settings() const;
    float  cloudScale0() const;
    float  sceneDiagMm() const;
    double fitnessUnitMm() const;
    int    srcVoxels() const;
    int    tgtVoxels() const;

    SessionLine runSession();

    std::vector<SessionLine> run(int n, const std::function<void(const SessionLine&)>& cb = nullptr,
                                 std::atomic<bool>* cancel = nullptr);
    const std::vector<SessionLine>& trajectory() const;
    int  sessionsDone() const;

    Pose   pose() const;
    void   modelXyzCurrent(std::vector<float>& out) const;
    void   extraXyzCurrent(int i, std::vector<float>& out) const;
    bool   correspondences(CorrSample& out, int maxPairs = 3000) const;

    bool   exportStl(int extraIdx, const std::vector<uint32_t>& faces, float originalLiverDiagMm,
                     const std::string& path, float* scaleOut = nullptr, std::string* err = nullptr) const;

    void setExtraHook(const ExtraHook& hook);
    const std::vector<ExtraLine>& extraTrajectory() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
}

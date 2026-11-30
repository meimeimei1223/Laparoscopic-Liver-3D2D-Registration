#pragma once

#include <array>
#include <atomic>
#include <memory>
#include <string>
#include <vector>
#include "Stage3Data.h"
#include "Stage2Data.h"
#include "engine/MmEngine.h"
#include "Sil3dOutline.h"

namespace cmdr {
namespace gpuv3 { class Shared; }
namespace sil3d {

struct Scratch;

struct Sil3dSpec {
    std::vector<double>   pts;
    std::vector<double>   V;
    std::vector<uint32_t> F;
    std::vector<uint8_t>  vExcl;

    bool outline = false;
    OutlineCam cam;
    std::vector<std::array<double, 6>> rimSeg;
    std::vector<uint8_t> rimSide;
    std::vector<uint8_t> region;
    OutlineExcl ex;
    std::vector<uint8_t> ptSide;

    std::vector<uint8_t> fovOk;
    double zRef = 0;
    std::array<std::vector<std::vector<double>>, 2> handStrokes;
};

struct Sil3dDetail {
    double rmse = 0, mean = 0, max = 0;
    long   n = 0;
    int    segs = 0;
    bool   degenerate = false;
};

constexpr double kDegeneratePenaltyMm = 1.0e4;

constexpr int kSilCand = 4;
constexpr int kSilMaxEdge = 32767;
static_assert(kSilCand == 4, "Sil3dGpu packs exactly 4 candidate indices");
class Sil3dBackend {
public:
    virtual ~Sil3dBackend() = default;
    virtual bool setPoints(const std::vector<float>& ptsCentred) = 0;
    virtual bool setMesh(const std::vector<double>& V, const std::vector<double>& fn, const std::vector<double>& fd, const std::vector<uint32_t>& edges) = 0;
    virtual bool run(const std::vector<double>& pose, const std::vector<float>& win, const std::vector<int>& active,
                     std::vector<int>& cnt, std::vector<int>& unsure, std::vector<uint32_t>& res) = 0;
    virtual std::string info() const = 0;
};
struct Sil3dBatchStats {
    long calls = 0, poses = 0, points = 0, cpuSearched = 0, candidates = 0, failures = 0, unsurePoses = 0;
    double tPrep = 0, tGpu = 0, tFinish = 0;
};

class Sil3dTerm final : public mm::ExtraTerm {
public:
    explicit Sil3dTerm(const Sil3dSpec& s);
    bool ok() const { return ok_; }
    const std::string& error() const { return err_; }

    double eval(const mm::Mat4f& ctToCv, int slot) const override;

    double evalDetail(const mm::Mat4f& ctToCv, Sil3dDetail& out, std::vector<double>* perPoint = nullptr, std::vector<double>* segsOut = nullptr, std::vector<int>* perIdx = nullptr) const;

    bool setBackend(std::shared_ptr<Sil3dBackend> b, std::string* err);
    bool hasBackend() const { return backend_ && !broken_.load(); }
    bool hasBatch() const override { return (hasBackend() && !om_) || (om_ && hasOutlineGpu()); }

    bool evalBatch(const std::vector<mm::Mat4f>& ctToCv, std::vector<double>& out) const override;

    bool evalBatchDetail(const std::vector<mm::Mat4f>& ctToCv, std::vector<Sil3dDetail>& out, std::vector<std::vector<double>>* perPoint = nullptr,
                         std::vector<std::vector<int>>* perIdx = nullptr, std::vector<std::vector<uint8_t>>* cpuSearched = nullptr) const;
    const Sil3dBatchStats& batchStats() const { return bst_; }
    long nPoints() const { return (long)(pts_.size() / 3); }
    const std::vector<double>& points() const { return pts_; }
    const std::vector<uint8_t>& pointSides() const { return ptSide_; }
    double zRef() const { return zRef_; }
    bool orderOn() const { return ord_; }
    long orderHandCount(int sd) const { long n = 0; for (const auto& h : handOrd_[sd]) n += (long)(h.size() / 2); return n; }

    bool orderPairs(const mm::Mat4f& ctToCv, std::array<std::vector<double>, 2>& handUv, std::array<std::vector<double>, 2>& matchUv) const;
    bool sided() const { return !ptSide_.empty(); }
    int  edgesManifold() const { return nManifold_; }
    int  edgesCandidate() const { return (int)cand_.size(); }
    int  edgesNonManifold() const { return nNonManifold_; }
    int  edgesSameOrient() const { return nSameOrient_; }
    long verticesExcluded() const { return nVExcl_; }
    long evalCount() const { return evals_.load(); }
    double evalSeconds() const { return (double)evalNs_.load() * 1e-9; }
    long degenerateCount() const { return degen_.load(); }

    bool outlineMode() const { return (bool)om_; }
    const OutlineModel* outlineModel() const { return om_.get(); }

    bool outlineAt(const mm::Mat4f& ctToCv, OutlineResult& out, bool detail) const;


    bool setOutlineGpu(std::shared_ptr<gpuv3::Shared> g, std::string* err);
    bool hasOutlineGpu() const { return ogpu_ && !obroken_.load(); }
    bool outlineGpuRays() const { return orays_; }
    struct OutlineGpuStats {
        long calls = 0, poses = 0, cpuPoses = 0, finishFail = 0, rays = 0, raysGpu = 0, failures = 0, chkRays = 0, chkRayBad = 0;
        long long chkCovPx = 0; long chkPoses = 0, chkCovBad = 0, chkCandBad = 0, chkTriBad = 0, chkPts = 0, chkPtsBad = 0, chkStatusBad = 0, chkSegBad = 0, chkValBad = 0;
        double tGpu = 0, tFinish = 0, tPoseCpu = 0;
    };
    const OutlineGpuStats& outlineGpuStats() const { return ost_; }
private:
    bool outlineGpuBatch(const std::vector<mm::Mat4f>& M, std::vector<double>& out) const;
    std::shared_ptr<gpuv3::Shared> ogpu_;
    mutable std::atomic<bool> obroken_{false};
    bool orays_ = false;
    mutable OutlineGpuStats ost_;
    std::shared_ptr<OutlineModel> om_;
    double evalImpl(const mm::Mat4f& M, Sil3dDetail& out, std::vector<double>* perPoint, std::vector<double>* segsOut, std::vector<int>* perIdx = nullptr) const;

    bool poseFrame(const mm::Mat4f& M, double A[3][3], double t[3], double c[3]) const;

    bool poseSegments(const mm::Mat4f& M, std::vector<uint8_t>& front, std::vector<double>& seg, std::vector<int>* eid = nullptr) const;
    bool batchImpl(const std::vector<mm::Mat4f>& M, std::vector<Sil3dDetail>& out, std::vector<std::vector<double>>* perPoint,
                   std::vector<std::vector<int>>* perIdx, std::vector<std::vector<uint8_t>>* cpuSearched) const;
    std::shared_ptr<Sil3dBackend> backend_;
    std::vector<double> c0_;
    double ptsMax_ = 0;
    mutable std::atomic<bool> broken_{false};
    mutable Sil3dBatchStats bst_;
    struct Edge { uint32_t a, b, f0, f1; };
    std::vector<double> pts_, V_;
    std::vector<uint8_t> ptSide_;
    std::vector<double> sidePts_[2];
    std::vector<int> sideIdx_[2];

    bool fov_ = false, d2_ = false; double zRef_ = 0; std::vector<uint8_t> fovOk_;
    std::vector<double> ptsD_, sidePtsD_[2];
    bool prepSegs(std::vector<double>& seg, std::vector<uint8_t>& segSide, std::vector<double>* seg3) const;

    bool ord_ = false; double stepPl_ = 0, tauPl_ = 0; long nHandOrd_ = 0;
    std::vector<std::vector<double>> handOrd_[2];
    double orderDistance(Scratch& S, bool segOk, Sil3dDetail& out, std::vector<double>* perPoint, std::array<std::vector<double>, 2>* matchPl) const;
    std::vector<double> fn_;
    std::vector<double> fd_;
    std::vector<Edge> cand_;
    int nManifold_ = 0, nNonManifold_ = 0, nSameOrient_ = 0; long nVExcl_ = 0;
    bool ok_ = false; std::string err_;
    mutable std::atomic<long> evals_{0}; mutable std::atomic<long long> evalNs_{0}; mutable std::atomic<long> degen_{0};
};

}
}

namespace cm {

struct Sil3dBuild {
    std::string depthMode;
    int innerR = 0;
    long contourPx = 0, nTrue = 0, nInst = 0, nBorder = 0, nRim = 0;
    long noDepth = 0;
    long nPoints = 0;
    int  maskComponents = 0;
    int  islandsRemoved = 0; long islandPxRemoved = 0;
    std::vector<long> componentAreas;
    bool instMissing = false;
    double pixelCheckMaxMm = -1;
    long innerMedianCountMin = 0, innerMedianCountMax = 0; double innerMedianCountMean = 0;
    std::vector<int> px;
    std::string instPath;
    std::string modelMode = "edges";
    cmdr::sil3d::OutlineExcl ex;

    std::vector<int> exclPx; std::vector<uint8_t> exclCls;

    bool hand = false; long handPx[2] = {0, 0}, handNoDepth[2] = {0, 0}, handPts[2] = {0, 0};
    long handFallback[2] = {0, 0};
    std::vector<uint8_t> side;
    long fovOkPx = 0; double zRef = 0;
    std::string fovRule;
};

constexpr long kMinComponentPx = 100;

constexpr int kHandSilFallbackR = 25;

std::shared_ptr<cmdr::sil3d::Sil3dTerm> buildSil3dTerm(const FrameInputs& fi, const std::string& instPng, const DepthMap& dm, const BandsResult& bands,
                                                        const std::vector<float>& cloudXyz, const std::vector<int>& cloudPix, bool pixCentre, double a0,
                                                        const LiverModel& model, const Labels3DResult& l3, const std::string& depthMode,
                                                        Sil3dBuild& info, std::string* err, const std::string& modelMode = "edges",
                                                        const cmdr::sil3d::OutlineExcl& ex = cmdr::sil3d::OutlineExcl());
std::string sil3dBuildText(const cmdr::sil3d::Sil3dTerm& t, const Sil3dBuild& b);

}

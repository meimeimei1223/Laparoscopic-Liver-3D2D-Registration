#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "engine/MmEngine.h"
#include "engine/Line3dTerm.h"
#include "AaaRayVis.h"

namespace cmdr {
namespace gpuv3 { class Shared; }
namespace line3d {

struct VisCam { double fx = 0, fy = 0, cx = 0, cy = 0; int W = 0, H = 0; double off = 0; };
constexpr double kVisNearMm = 1.0;
constexpr double kVisSentinelDefaultMm = 1.0e4;
constexpr double kVisGuardRatio = 0.30;
constexpr long   kVisGuardAbs = 10;

struct Line3dVisDetail {
    Line3dDetail d;
    std::array<long, kLayers> samples{}, visSamples{};
    std::array<long, kLayers> outside{}, occluded{};
    std::array<long, kLayers> outView{}, outViewPrevVis{}, outViewRayVis{};
    std::array<long, kLayers> zbOnly{}, rayOnly{};
    std::array<double, kLayers> lenMm{}, visLenMm{};
    std::array<bool, kLayers> skipped{};
    bool allSkipped = false, degenerate = false;

    long gbN = 0, gbSegsUsed = 0; double gbRmse = 0, gbMean = 0, gbMax = 0; bool gbNone = false;

    std::array<long, kLayers> crossN{}, crossK{}; std::array<std::array<long, kLayers>, kLayers> crossTo{};
    long crossKAll = 0, crossNAll = 0;
    double crossPenaltyMm = 0;
};

class Line3dVisTerm final : public mm::ExtraTerm {
public:

    Line3dVisTerm(std::shared_ptr<const Line3dTerm> base, const std::vector<double>& V, const std::vector<uint32_t>& F, const VisCam& cam);
    bool ok() const { return ok_; }
    const std::string& error() const { return err_; }

    double eval(const mm::Mat4f& ctToCv, int slot) const override;

    double evalDetail(const mm::Mat4f& ctToCv, Line3dVisDetail& out, std::vector<double>* perPoint = nullptr,
                      std::array<std::vector<uint8_t>, kLayers>* vis = nullptr, std::array<std::vector<double>, kLayers>* nearestCt = nullptr,
                      bool forceAllVisible = false) const;

    const Line3dTerm& base() const { return *base_; }
    const VisCam& cam() const { return cam_; }
    float diag() const { return diag_; }
    long evalCount() const { return evals_.load(); }
    double evalSeconds() const { return 1e-9 * (double)evalNs_.load(); }
    long skippedCount(int l) const { return skips_[(size_t)l].load(); }
    long allSkippedCount() const { return allSkips_.load(); }

    void setViewMask(std::vector<uint8_t> m) { viewMask_ = std::move(m); }
    bool viewMaskOn() const { return !viewMask_.empty(); }
    void setSentinelMm(double mm) { sentinelMm_ = mm; }
    double sentinelMm() const { return sentinelMm_; }
    static long guardMin(long n0) { return n0 <= 0 ? 0 : std::min(n0, std::max((long)std::floor(kVisGuardRatio * (double)n0), kVisGuardAbs)); }
    bool hasGuard() const override { return minCountOn_; }
    void setGuards(bool sentinel, bool minCount) { sentinelOn_ = sentinel; minCountOn_ = minCount; }
    bool sentinelOn() const { return sentinelOn_; }
    bool minCountOn() const { return minCountOn_; }
    void guardBegin(const mm::Mat4f& ctToCv) const override;
    bool guardOk(const mm::Mat4f& ctToCv, std::string* why) const override;
    std::array<long, kLayers> guardN0() const { std::array<long, kLayers> a{}; for (int l = 0; l < kLayers; ++l) a[(size_t)l] = gN0_[(size_t)l].load(); return a; }
    long guardChecks() const { return gChecks_.load(); }
    long guardRejects() const { return gRejects_.load(); }
    long guardRejectsLayer(int l) const { return gRejL_[(size_t)l].load(); }
    std::string text() const;

    struct OrderStroke { std::vector<double> uv; };
    bool setOrder(const std::array<std::vector<OrderStroke>, kLayers>& strokes, double stepPx, double tauPx, double zRef, std::string* err);
    bool orderOn() const { return order_; }
    long orderHandCount(int l) const { return nHand_[(size_t)l]; }

    bool orderPairs(const mm::Mat4f& ctToCv, std::array<std::vector<double>, kLayers>& handUv, std::array<std::vector<double>, kLayers>& matchUv) const;

    bool setGb(const std::vector<double>& handPx, const std::vector<double>& segCt, double zRef, std::string* err);
    bool gbOn() const { return gb_; }
    long gbHandCount() const { return (long)(gbHand_.size() / 2); }
    long gbSegCount() const { return (long)(gbSeg_.size() / 6); }

    bool setCross(const std::array<std::vector<OrderStroke>, kLayers>& strokes, double dPx, double wMm, double stepPx, double zRef, std::string* err, bool visOnly = true);
    bool crossOn() const { return cross_; }
    bool crossVisOnly() const { return crossVis_; }
    double crossDPx() const { return crossDPx_; }
    double crossWMm() const { return crossWMm_; }
    double crossZRef() const { return crossZRef_; }
    bool crossHandLayer(int l) const { return crossHand_[(size_t)l]; }
    bool crossLayerActive(int l) const { return crossLayer_[(size_t)l]; }
    long crossSegments(int l) const { return (long)(crossSeg_[(size_t)l].size() / 4); }
    long crossHits() const { return crossHits_.load(); }
    int crossHandLayers() const { int n = 0; for (bool b : crossHand_) n += b ? 1 : 0; return n; }

    double evalDetailImageOnly(const mm::Mat4f& ctToCv, Line3dVisDetail& out) const;

    bool setGpu(std::shared_ptr<gpuv3::Shared> g, std::string* err);
    bool hasGpu() const { return gpu_ && !gbroken_.load(); }
    bool gpuRays() const { return lrays_; }
    bool hasBatch() const override { return hasGpu(); }

    bool evalBatch(const std::vector<mm::Mat4f>& ctToCv, std::vector<double>& out) const override;

    bool samplePixels(const mm::Mat4f& ctToCv, std::vector<int>& pix) const;
    struct GpuStats {
        long calls = 0, poses = 0, cpuPoses = 0, zMiss = 0, failures = 0, raysGpu = 0, chkRays = 0, chkRayBad = 0, nnFast = 0, nnTie = 0, chkNn = 0, chkNnBad = 0;
        long chkPoses = 0, chkZ = 0, chkZBad = 0, chkVisBad = 0, chkValBad = 0;
        double tGpu = 0, tFinish = 0, tPoseCpu = 0;
    };
    const GpuStats& gpuStats() const { return gst_; }

private:
    struct ZProv {
        const std::vector<int>* pix; const std::vector<double>* z;
        const uint8_t* rv; const float* camG; long* rayGpu; long* rayChk; long* rayBad;
        long* nnFast; long* nnTie; long* nnChk; long* nnBad;
    };
    double evalImpl(const mm::Mat4f& ctToCv, Line3dVisDetail& out, std::vector<double>* perPoint, std::array<std::vector<uint8_t>, kLayers>* vis,
                    std::array<std::vector<double>, kLayers>* nearestCt, bool forceAllVisible, const ZProv* zp, long* zMiss, long* zChk, long* zChkBad, bool imageOnly = false) const;
    std::shared_ptr<gpuv3::Shared> gpu_;
    mutable std::atomic<bool> gbroken_{false};
    bool lrays_ = false; std::array<int, kLayers> sOff_{};
    mutable GpuStats gst_;
    mutable std::array<std::atomic<long long>, 3> phNs_{};
public:
    double phaseSeconds(int i) const { return 1e-9 * (double)phNs_[(size_t)i].load(); }
private:
    struct Layer {
        std::vector<double> P;
        std::vector<int> curveStart;

        std::vector<double> pts; std::vector<int> prev, next; std::vector<uint8_t> axis; std::vector<int> orig;
        double len = 0;
    };
    void buildLayer(int l, bool force = false);
    double nearestVisible(const Layer& L, const uint8_t* visTree, const double q[3], int* bestOut) const;
    std::shared_ptr<const Line3dTerm> base_;
    VisCam cam_;
    std::vector<float> Vf_; aaa::BVHTree bvh_; float diag_ = 0;
    std::vector<double> Vd_; std::vector<uint32_t> F_;
    std::array<Layer, kLayers> L_;

    bool order_ = false; double stepPx_ = 0, tauPx_ = 0, zRef_ = 0, stepPl_ = 0, tauPl_ = 0;
    std::array<std::vector<std::vector<double>>, kLayers> hand_;
    std::array<long, kLayers> nHand_{};
    double orderLayer(int l, const double A[3][3], const double t[3], const std::vector<uint8_t>& vis, std::vector<double>* perPoint,
                      std::vector<double>* matchPl, double& mean, double& mx) const;

    bool gb_ = false; double gbZRef_ = 0;
    std::vector<double> gbHand_;
    std::vector<double> gbSeg_;
    double gbLayer(const double A[3][3], const double t[3], Line3dVisDetail& out, std::vector<double>* perPoint) const;

    bool cross_ = false, crossVis_ = true; double crossDPx_ = 0, crossWMm_ = 0, crossStepPx_ = 0, crossStepPl_ = 0, crossZRef_ = 0;
    std::array<bool, kLayers> crossHand_{}, crossLayer_{};
    std::array<std::vector<double>, kLayers> crossSeg_;
    struct CrossGrid { int gw = 0, gh = 0; double cell = 0; std::vector<int> start, list; };
    std::array<CrossGrid, kLayers> crossGrid_;
    bool layerActive(int l) const { return base_->layerPresent(l) || (cross_ && crossLayer_[(size_t)l]); }
    double crossNear2(int m, double u, double v) const;
    void crossLayer(int l, const double A[3][3], const double t[3], const std::vector<uint8_t>& vis, Line3dVisDetail& out) const;
    mutable std::atomic<long> crossHits_{0};
    bool ok_ = false; std::string err_;
    mutable std::atomic<long> evals_{0}; mutable std::atomic<long long> evalNs_{0};
    mutable std::array<std::atomic<long>, kLayers> skips_{}; mutable std::atomic<long> allSkips_{0};
    double sentinelMm_ = kVisSentinelDefaultMm;
    std::vector<uint8_t> viewMask_;
    bool sentinelOn_ = true, minCountOn_ = true;
    mutable std::array<std::atomic<long>, kLayers> gN0_{}, gRejL_{}; mutable std::atomic<long> gChecks_{0}, gRejects_{0};
};

}
}

#pragma once

#include "engine/MmEngine.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cmdr {
namespace rim {

struct Intrinsics { double fx = 0, fy = 0, cx = 0, cy = 0; };

struct RimSpec {

    std::vector<double>   vertsCt;
    std::vector<uint32_t> faces;
    std::vector<std::vector<int>> rimPathR, rimPathL;
    std::vector<std::vector<int>> falcPath;

    std::vector<std::vector<std::array<double, 2>>> handR, handL;
    std::vector<std::vector<std::array<double, 2>>> handF;
    bool useR = true, useL = true, useF = true;
    Intrinsics K;
    int W = 1920, H = 1080;
    double rMm = 5.0;
    bool   merge = false;

    int    div = 4;
    double tauPx = 8.0;
    double sampleStepPx = 0.5;
    int    borderPx = 3;
    int    slots = mm::kNumStarts + 2;

    int    kernel = 0;
    double gmSPx = 25.0;
};
enum Kernel { KERNEL_TRUNC = 0, KERNEL_GM = 1 };

struct SideDetail {
    bool   present = false;
    long   regionPx = 0;
    long   creasePx = 0;
    long   edgePx = 0;
    long   linePx = 0;
    int    nSamples = 0;
    double h2rMean = 0, r2hMean = 0, d = 0;
    double h2rMedian = 0;
    double h2rMedianUntrunc = -1;

    double h2rRawMean = -1, r2hRawMean = -1, h2rRhoMin = -1, h2rRhoMax = -1;
};
constexpr int kLayers = 3;
struct EvalDetail {
    double D = 0;
    int    nSides = 0;
    std::array<SideDetail, kLayers> side{};
    long   liverPx = 0;
    int w = 0, h = 0;

    std::vector<uint8_t> region, line;
};

class RimTerm final : public mm::ExtraTerm {
public:
    explicit RimTerm(const RimSpec& spec);
    ~RimTerm() override;

    bool ok() const { return ok_; }
    const std::string& error() const { return err_; }

    double eval(const mm::Mat4f& ctToCv, int slot) const override;

    double evalDetail(const mm::Mat4f& ctToCv, int slot, EvalDetail& out, bool wantImage = true, bool wantUntruncMedian = false) const;

    int  facesR() const { return nFacesR_; }
    int  facesL() const { return nFacesL_; }
    int  facesF() const { return nFacesF_; }
    bool layerOn(int s) const { return s >= 0 && s < kLayers && on_[(size_t)s]; }
    int  nFaces() const { return nF_; }
    bool merged() const { return merge_; }
    int  nSides() const { int n = 0; for (bool p : present_) n += p ? 1 : 0; return n; }
    bool sidePresent(int s) const { return s >= 0 && s < kLayers && present_[(size_t)s]; }
    int  samples(int s) const { return (s >= 0 && s < kLayers) ? nSamples_[(size_t)s] : 0; }
    int  pathSegments(int s) const { return (s >= 0 && s < kLayers) ? (int)(segs_[(size_t)s].size() / 2) : 0; }
    int  w() const { return w_; }
    int  h() const { return h_; }
    int  div() const { return div_; }
    double tau() const { return tau_; }
    int    kernel() const { return kernel_; }
    double gmS() const { return gmS_; }
    double penaltyMax() const { return kernel_ == KERNEL_GM ? 1.0 : tau_; }
    int  slots() const { return (int)scratch_.size(); }

    bool culling() const { return cullSign_ != 0; }

    const std::vector<std::array<float, 2>>& sampleXY(int s) const { return sampleXY_[(size_t)(s < 0 ? 0 : (s >= kLayers ? kLayers - 1 : s))]; }

    long   evalCount() const;
    double evalSeconds() const;

    std::array<double, 5> phaseSeconds() const;

private:
    struct Scratch;
    double evalImpl(const mm::Mat4f& M, Scratch& S, EvalDetail* det, bool wantImage, bool wantUntrunc) const;

    bool ok_ = false; std::string err_;
    int nV_ = 0, nF_ = 0, w_ = 0, h_ = 0, div_ = 4, border_ = 3;
    bool merge_ = false;
    double tau_ = 8.0;
    int kernel_ = KERNEL_TRUNC; double gmS_ = 25.0, gmS2_ = 625.0;
    bool closed_ = false; int orient_ = 0, cullSign_ = 0;
    double fx_ = 0, fy_ = 0, cx_ = 0, cy_ = 0;
    std::vector<float>    V_;
    std::vector<uint32_t> F_;
    std::vector<uint8_t>  faceSide_;
    int nFacesR_ = 0, nFacesL_ = 0, nFacesF_ = 0;
    std::array<bool, kLayers> on_{};
    std::array<std::vector<int>, kLayers> segs_;
    std::array<bool, kLayers> present_{};
    std::array<int, kLayers>  nSamples_{};
    std::array<std::vector<int>, kLayers>   samplePix_;
    std::array<std::vector<float>, kLayers> sampleWt_;
    std::array<std::vector<std::array<float, 2>>, kLayers> sampleXY_;
    std::array<std::vector<float>, kLayers> dtHand_;
    struct Off { int dx, dy; float d; };
    std::vector<Off> offs_;
    std::vector<std::unique_ptr<Scratch>> scratch_;
};

void edtSquared(const std::vector<uint8_t>& src, int W, int H, std::vector<double>& out);

}
}

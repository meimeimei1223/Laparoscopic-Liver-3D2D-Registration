#pragma once

#include "engine/MmEngine.h"

#include <array>
#include <atomic>
#include <memory>
#include <cstdint>
#include <string>
#include <vector>

namespace cmdr {
namespace line3d {

constexpr int kLayers = 3;
using Curve = std::vector<std::array<double, 3>>;

struct Line3dSpec {
    std::array<std::vector<float>, kLayers> targetXyz;
    std::array<std::vector<Curve>, kLayers> sourceCurves;
    double maxSegMm = 0.5;
};

struct Line3dDetail {
    double rmse = 0;
    long   n = 0;
    std::array<double, kLayers> rmseLayer{};
    std::array<long, kLayers>   nLayer{};
    std::array<double, kLayers> meanLayer{}, maxLayer{};
};

struct PoseInv { double Ai[9]; double t[3]; };
class NearestBackend {
public:
    virtual ~NearestBackend() = default;
    virtual bool setup(const std::array<std::vector<double>, kLayers>& verts, const std::array<std::vector<float>, kLayers>& targets,
                       const std::array<bool, kLayers>& present) = 0;
    virtual bool run(const std::vector<PoseInv>& poses, std::vector<int>& idx) = 0;
    virtual std::string info() const = 0;
};

class Line3dTerm final : public mm::ExtraTerm {
public:
    explicit Line3dTerm(const Line3dSpec& spec);
    ~Line3dTerm() override;

    bool ok() const { return ok_; }
    const std::string& error() const { return err_; }

    double eval(const mm::Mat4f& ctToCv, int slot) const override;
    double evalDetail(const mm::Mat4f& ctToCv, Line3dDetail& out) const;

    bool layerPresent(int l) const { return l >= 0 && l < kLayers && present_[(size_t)l]; }
    int  nLayersPresent() const { int n = 0; for (bool p : present_) n += p ? 1 : 0; return n; }
    long targetCount(int l) const { return (l >= 0 && l < kLayers) ? (long)(tgt_[(size_t)l].size() / 3) : 0; }
    int  sourceVertices(int l) const { return (l >= 0 && l < kLayers) ? (int)src_[(size_t)l].pts.size() / 3 : 0; }
    int  sourceCurves(int l) const { return (l >= 0 && l < kLayers) ? (int)curves_[(size_t)l].size() : 0; }
    double sourceLengthMm(int l) const { return (l >= 0 && l < kLayers) ? len_[(size_t)l] : 0.0; }
    double maxSegMm() const { return maxSeg_; }

    const std::vector<Curve>& curves(int l) const { return curves_[(size_t)(l < 0 ? 0 : (l >= kLayers ? kLayers - 1 : l))]; }

    long   evalCount() const { return evals_.load(); }

    enum class Search { KD = 0, FAST = 1 };

    double evalDetailWith(const mm::Mat4f& ctToCv, Line3dDetail& out, Search s, std::vector<double>* perPoint = nullptr) const;

    bool evalBatch(const std::vector<mm::Mat4f>& ctToCv, std::vector<double>& out) const override;
    bool evalBatchDetail(const std::vector<mm::Mat4f>& ctToCv, std::vector<Line3dDetail>& out, std::vector<std::vector<double>>* perPoint) const;
    bool setBackend(std::shared_ptr<NearestBackend> b, std::string* err);

    bool poseOf(const mm::Mat4f& ctToCv, PoseInv& P, double& s) const { return poseInv(ctToCv, P, s); }
    const std::vector<double>& kdPts(int l) const { return src_[(size_t)l].pts; }
    const std::vector<int>& kdPrev(int l) const { return src_[(size_t)l].prev; }
    const std::vector<int>& kdNext(int l) const { return src_[(size_t)l].next; }
    const std::vector<float>& targets(int l) const { return tgt_[(size_t)l]; }

    double rmseFromSums(const std::array<double, kLayers>& sum) const;
    void countEvals(long n) const { evals_.fetch_add(n, std::memory_order_relaxed); }
    bool hasBackend() const { return (bool)backend_; }
    void setBatchThreads(int n) { batchThreads_ = n > 0 ? n : 1; }
    long backendUnproven() const { return unproven_.load(); }
    long backendQueries() const { return bqueries_.load(); }
    static Search defaultSearch();
    long   tieFallbacks() const { return ties_.load(); }

private:
    struct Kd {
        std::vector<double> pts;
        std::vector<int>    prev, next;
        std::vector<uint8_t> axis;
        void build(const std::vector<Curve>& curves);
        double nearestDist(const double q[3]) const;
    };
    struct Fast {
        struct Node { double mn[3], mx[3]; int lo, hi, left, right; };
        std::vector<Node> nodes;
        std::vector<int> items;
        std::vector<double> ipts;
        void build(const Kd& kd);

        double nearest(const double q[3], int& bi, int& ties) const;

        double nearestHint(const double q[3], int hint, int& bi, int& ties) const;
        std::vector<int> itemPos;
    };
    std::array<Fast, kLayers> fast_;
    bool poseInv(const mm::Mat4f& M, PoseInv& P, double& s) const;
    double evalCore(const PoseInv& P, double s, Line3dDetail& out, Search search, std::vector<double>* perPoint, const int* given) const;
    std::shared_ptr<NearestBackend> backend_;
    int batchThreads_ = 1;
    mutable std::atomic<long> unproven_{0}, bqueries_{0};
    mutable double bsec_ = 0;
    mutable std::vector<int> bidx_;
    mutable std::atomic<long> ties_{0};
    Search search_ = Search::FAST;
    bool ok_ = false; std::string err_;
    double maxSeg_ = 0.5;
    std::array<bool, kLayers> present_{};
    std::array<std::vector<float>, kLayers> tgt_;
    std::array<std::vector<Curve>, kLayers> curves_;
    std::array<double, kLayers> len_{};
    std::array<Kd, kLayers> src_;
    mutable std::atomic<long> evals_{0};
};

}
}

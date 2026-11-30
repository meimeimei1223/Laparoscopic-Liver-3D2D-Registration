#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "engine/MmEngine.h"

namespace cmdr {
namespace sil3d { struct OutlineModel; struct OutlinePoint; }
namespace aaa { class BVHTree; }
namespace gpuv3 {

struct ZCam { double fx = 0, fy = 0, cx = 0, cy = 0; int W = 0, H = 0; double off = 0; };

enum PoseStatus : uint8_t { PS_OK = 0, PS_INACTIVE = 1, PS_NEAR = 2, PS_UNSURE = 3, PS_OVERFLOW = 4 };

class GpuZbuf {
public:
    GpuZbuf();
    ~GpuZbuf();
    bool init();
    bool setMesh(const std::vector<double>& V, const std::vector<uint32_t>& F, const ZCam& cam);

    bool sameMesh(const std::vector<double>& V, const std::vector<uint32_t>& F) const
    { return V.size() == hostV_.size() && F.size() == hostF_.size() && (V.empty() || std::memcmp(V.data(), hostV_.data(), V.size() * sizeof(double)) == 0)
             && (F.empty() || std::memcmp(F.data(), hostF_.data(), F.size() * sizeof(uint32_t)) == 0); }

    bool setBvh(const aaa::BVHTree& bvh, float diag);

    bool setSamples(const std::vector<float>& xyz);
    struct Job { double A[9] = {}, t[3] = {}; float cam[3] = {0, 0, 0}; bool active = false; const std::vector<int>* linePix = nullptr; };
    struct Res {
        uint8_t status = PS_INACTIVE;
        std::vector<uint32_t> candPix;
        std::vector<int> candTri;
        std::vector<float> candPf;
        std::vector<uint8_t> candVis;
        std::vector<double> lineZ;
        std::vector<uint8_t> lineVis;
        const uint32_t* cov = nullptr;
    };

    bool run(const std::vector<Job>& jobs, bool wantOutline, bool rays, std::vector<Res>& res);
    int WW() const { return (cam_.W + 31) / 32; }
    const ZCam& cam() const { return cam_; }
    std::string info() const { return info_; }

    long calls = 0, poses = 0, nearPoses = 0, unsurePoses = 0, overflowCalls = 0, maxTileList = 0;
    long long queries = 0, cands = 0, tileEntries = 0, raysCand = 0, raysLine = 0, raysUnsure = 0;
    double tUp = 0, tGpu = 0, tRead = 0, tSort = 0;
    bool profile = false; double tK[8] = {0, 0, 0, 0, 0, 0, 0, 0};
private:
    struct Impl;
    Impl* d_ = nullptr;
    ZCam cam_;
    std::string info_;
    bool bvhSet_ = false; int nS_ = 0;
    std::vector<double> hostV_; std::vector<uint32_t> hostF_;
};

class Shared {
public:
    std::shared_ptr<GpuZbuf> gpu;
    bool wantOutline = false;
    bool rays = true;
    std::function<bool(const mm::Mat4f&, std::vector<int>&)> linePix;

    bool ensure(const std::vector<mm::Mat4f>& M);
    const GpuZbuf::Res& res(size_t p) const { return res_[p]; }
    const std::vector<int>& linePixOf(size_t p) const { return pix_[p]; }
    const float* camOf(size_t p) const { return jobs_[p].cam; }

    bool shareBvh(const aaa::BVHTree& bvh, float diag);
    long ensureCalls = 0, cacheHits = 0, failures = 0;
    double tPrep = 0;
    long failAfter = -1;
private:
    std::vector<mm::Mat4f> key_;
    bool have_ = false, lastOk_ = false;
    std::vector<GpuZbuf::Job> jobs_;
    std::vector<GpuZbuf::Res> res_;
    std::vector<std::vector<int>> pix_;
    std::vector<float> bvhNodes_, bvhTris_; std::vector<int> bvhIdx_; float bvhDiag_ = 0; bool bvhHave_ = false;
};

bool finishOutline(const sil3d::OutlineModel& m, const double A[3][3], const double t[3], const double c[3],
                   const uint32_t* cov, const std::vector<uint32_t>& candPix, const std::vector<int>& candTri,
                   const float* candPf, const uint8_t* candVis, const float* camG,
                   std::vector<double>& seg, std::vector<sil3d::OutlinePoint>* allPts, long* rayCpu, long* rayGpu, long* rayChk, long* rayBad,
                   std::vector<uint8_t>* segSide = nullptr);

void cpuZbufferTri(const sil3d::OutlineModel& m, const double A[3][3], const double t[3], std::vector<int>& tri);

}
}

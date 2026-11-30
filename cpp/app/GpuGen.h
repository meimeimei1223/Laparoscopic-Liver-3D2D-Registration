#pragma once
#include "engine/MmEngine.h"
#include "engine/Line3dTerm.h"
#include <string>
#include <vector>

namespace cmdr {

class GpuGen final : public mm::GenGpu {
public:
    GpuGen();
    ~GpuGen() override;
    bool init();
    bool setLine(const line3d::Line3dTerm& term);
    bool setTargets(const std::vector<float>& tgtVoxelXyz) override;
    bool setRun(int run, const std::vector<float>& baseXyz, float maxDistSq, bool keepFar) override;
    bool setTgtToEval(int run, const std::vector<int>& tgtToEval) override;
    bool evaluate(const std::vector<mm::GenTask>& tasks, std::vector<mm::GenResult>& out) override;
    std::string info() const override { return info_; }
    bool nnSetCloud(const std::vector<float>& xyz) override;
    bool nnSetBase(const std::vector<float>& baseXyz, double maxDistBase) override;
    bool nnQuery(const std::array<double, 16>& toBase, const std::vector<float>& actualXyz, float maxDistSq, std::vector<float>& d2) override;
    double tNnBuild = 0, tNnQuery = 0; long nnBuilds = 0, nnQueries = 0; double nnAvgCand = 0;
    double tPrep = 0, tGpu = 0; double tK[4] = {0, 0, 0, 0}; long calls = 0, tasks = 0; bool profile = false;

private:
    struct Impl;
    Impl* d_ = nullptr;
    std::string info_;
};

}

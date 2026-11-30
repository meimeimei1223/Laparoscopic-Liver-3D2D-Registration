#pragma once
#include "engine/Line3dTerm.h"
#include <string>
#include <vector>

namespace cmdr {
namespace line3d {

class Line3dGpu final : public NearestBackend {
public:
    Line3dGpu();
    ~Line3dGpu() override;
    bool init();
    bool setup(const std::array<std::vector<double>, kLayers>& verts, const std::array<std::vector<float>, kLayers>& targets,
               const std::array<bool, kLayers>& present) override;
    bool run(const std::vector<PoseInv>& poses, std::vector<int>& idx) override;
    std::string info() const override { return info_; }

    double tUp = 0, tGpu = 0, tRead = 0, tCompute = 0; long calls = 0, poses = 0; bool profile = false;

private:
    struct Impl;
    Impl* d_ = nullptr;
    std::string info_;
};

}
}

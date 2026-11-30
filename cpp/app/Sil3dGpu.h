#pragma once
#include "Stage3Sil3d.h"
#include <string>
#include <vector>

namespace cmdr {
namespace sil3d {

class Sil3dGpu final : public Sil3dBackend {
public:
    Sil3dGpu();
    ~Sil3dGpu() override;
    bool init();
    bool setPoints(const std::vector<float>& ptsCentred) override;
    bool setMesh(const std::vector<double>& V, const std::vector<double>& fn, const std::vector<double>& fd, const std::vector<uint32_t>& edges) override;
    bool run(const std::vector<double>& pose, const std::vector<float>& win, const std::vector<int>& active,
             std::vector<int>& cnt, std::vector<int>& unsure, std::vector<uint32_t>& res) override;
    std::string info() const override { return info_; }
    double tUp = 0, tGpu = 0, tCompute = 0; long calls = 0, poses = 0; bool profile = false;

private:
    struct Impl;
    Impl* d_ = nullptr;
    std::string info_;
};

}
}

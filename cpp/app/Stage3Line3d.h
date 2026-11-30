#pragma once

#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "Stage3Data.h"
#include "Stage2Data.h"
#include "engine/MmEngine.h"
#include "engine/Line3dTerm.h"

namespace cm {

struct Line3dBuild3 {
    std::array<std::vector<int>, 3> idx;
    std::array<long, 3> maskPx{};
    std::array<long, 3> rasterPx{};
    long cloudOutside = 0;
};

void rasterHandLines3(const BandsResult& bands, int W, int H, const RimOpts3& o, std::vector<uint8_t>& mask, Line3dBuild3* info = nullptr);

std::shared_ptr<cmdr::line3d::Line3dTerm> buildLine3dTerm3(const std::vector<float>& cloudXyzMm, const std::vector<int>& pix,
                                                           const Labels3DResult& l3, const LiverModel& model, const BandsResult& bands,
                                                           int W, int H, const RimOpts3& o, Line3dBuild3* info = nullptr, std::string* err = nullptr);
std::string line3dTermText3(const cmdr::line3d::Line3dTerm& t, const RimOpts3& o, const Line3dBuild3& b);

std::string line3dDetailText3(double rmseCloudMm, const cmdr::line3d::Line3dDetail& d, const cmdr::line3d::Line3dTerm& t, bool merged);

std::string line3dTrajText3(const RimTraj3& t);
cmdr::mm::Combine hookCombine3(int rimCombine);
const char* line3dCombineName3(int rimCombine);

bool runMmRefineHook3(const cmdr::mm::Problem& P, const cmdr::mm::Settings& S, int sessions,
                      std::shared_ptr<const cmdr::mm::ExtraTerm> term, cmdr::mm::Combine combine,
                      const std::function<void(const cmdr::mm::SessionLine&, const cmdr::mm::ExtraLine&, const cmdr::mm::Pose&)>& cb,
                      std::atomic<bool>* cancel, eb::MmRefineResult& out, std::vector<cmdr::mm::ExtraLine>& xtraj,
                      const std::string& stlPath = "", const std::vector<uint32_t>* tumorFaces = nullptr, float originalLiverDiagMm = 0.0f,
                      std::shared_ptr<const cmdr::mm::ExtraTerm> add = nullptr);

}

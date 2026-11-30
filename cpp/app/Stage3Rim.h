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
#include "engine/RimTerm.h"

namespace cm {

RimTraj3 rimTrajFrom3(const cmdr::mm::ExtraLine& x);
std::string rimTrajText3(const RimTraj3& t);

std::shared_ptr<cmdr::rim::RimTerm> buildRimTerm3(const LiverModel& model, const Labels3DResult& l3, const BandsResult& bands,
                                                  const Intrinsics& K, int W, int H, const RimOpts3& o, std::string* err = nullptr);
std::string rimTermText3(const cmdr::rim::RimTerm& t, const RimOpts3& o);

void rimOverlayAt3(const cmdr::rim::RimTerm& t, const cmdr::mm::Mat4f& ctToCv, int session, RimOverlay3& out);
cmdr::mm::Mat4f mat4fFromPose3(const Pose& P);

bool writeRimOverlayPng3(const std::string& path, const std::vector<uint8_t>& rgba, int W, int H, const RimOverlay3& ov, const std::string& caption = "");

bool runMmRefineRim3(const cmdr::mm::Problem& P, const cmdr::mm::Settings& S, int sessions,
                     std::shared_ptr<const cmdr::rim::RimTerm> term, int combine,
                     const std::function<void(const cmdr::mm::SessionLine&, const cmdr::mm::ExtraLine&, const cmdr::mm::Pose&)>& cb,
                     std::atomic<bool>* cancel, eb::MmRefineResult& out, std::vector<cmdr::mm::ExtraLine>& xtraj,
                     const std::string& stlPath = "", const std::vector<uint32_t>* tumorFaces = nullptr, float originalLiverDiagMm = 0.0f);

}

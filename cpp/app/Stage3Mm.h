#pragma once

#include <string>
#include <vector>
#include <functional>
#include <atomic>
#include "Stage3Data.h"
#include "Stage2Logic.h"

namespace cm {

bool estimateCloudScale3(const LiverModel& model, const Pose& P, const Intrinsics& K, int W, int H, const PointCloud& pc, float& a0, long& samples);

float cloudScaleDiag3(const LiverModel& model, const PointCloud& pc);

bool writeMmTrajectoryCsv3(const std::string& path, const MmResult3& r, std::string* err = nullptr);

std::string mmTrajText3(const MmTraj3& t);

}

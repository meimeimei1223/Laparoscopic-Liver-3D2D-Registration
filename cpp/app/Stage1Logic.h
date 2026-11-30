#pragma once

#include <string>
#include <vector>
#include <functional>
#include <atomic>
#include "Stage1Data.h"

namespace cm {

using LogFn = std::function<void(const std::string&)>;

bool loadRgbAndK(FrameInputs& fi, std::string* err = nullptr);

bool loadMask(FrameInputs& fi, std::string* err = nullptr);

bool loadLabel8(FrameInputs& fi, std::string* err = nullptr, const std::string& labelFile = "label_gt.png");

bool loadDepthMetricBin(const std::string& path, DepthMap& out, std::string* err = nullptr);

void depthRange(const DepthMap& dm, const FrameInputs* fi, bool maskOnly, float& dmin, float& dmax);

bool loadLiverModel(const std::string& modelDir, LiverModel& out, std::string* err = nullptr, const std::string& tumorPath = std::string(), bool readLiverLabels = true, bool readTumor = true);

double maxAbsDiff(const std::vector<float>& a, const std::vector<float>& b);

bool umeyama(const std::vector<double>& A, const std::vector<double>& B, double& s, double R[9], double t[3], double* rms = nullptr, std::string* err = nullptr);

bool loadGtProfile(const std::string& path, std::vector<double>& pts, std::string* err = nullptr);

double treFrame(const std::vector<double>& gt, const std::vector<double>& tumorUnique, int kIcp = 10, std::vector<double>* corr = nullptr);

std::string logFileName(int seed, const std::string& patient, int frame);


}

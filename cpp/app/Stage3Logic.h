#pragma once

#include <string>
#include <vector>
#include <functional>
#include "Stage3Data.h"
#include "Stage1Logic.h"

namespace cm {


bool loadLabelGt3(const std::string& curPath, const std::string& oldPath, const std::string& maskPath, LabelGtResult& out, std::string* err = nullptr, bool rule8 = false);

bool loadBands3(const std::string& jsonPath, const std::string& frameKey, BandsResult& out, std::string* err = nullptr);

void resamplePolyline1px(const std::vector<Pt2>& line, std::vector<std::array<float, 2>>& out);

bool loadLabels3D(const std::string& jsonPath, int objNV, Labels3DResult& out, std::string* err = nullptr, bool r4 = false);



}

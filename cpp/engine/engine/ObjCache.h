#pragma once
#include "engine/Target.h"
#include <string>

namespace cmdr {

Mesh exportDepthToObjRoundtripCached(const DepthBin& depth, const std::vector<uint8_t>& mask255, const Intrinsics& K,
                                     const std::string& outObjPath, const Config& cfg, const std::string& cachePath,
                                     std::string* note);

}

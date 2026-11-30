#pragma once

#include <string>
#include <vector>
#include <cstdint>
#include "obj_exporter.hpp"
#include "OBJTargetExtraction.h"

namespace depthexport {

struct Request {

    const uint8_t*               rgbPixels = nullptr;
    int                          width = 0;
    int                          height = 0;
    const std::vector<float>*    depthMetric = nullptr;
    const std::vector<uint8_t>*  mask = nullptr;
    Reg3DCustom::CameraIntrinsics K;
    std::string                  tag;

    std::string                  outDir;

    float skirtThreshold       = 0.05f;
    int   fullMeshStride       = 10;
    int   maskDilate           = 2;

    bool  writeTaggedCopies    = false;
    bool  writeNoSkirtVariants = false;
    bool  writeTextureImage    = true;
};

struct Result {
    bool ok = false;
    std::string canonicalMaskedObj;
    std::string canonicalFullObj;
    std::string canonicalIntrinsics;
    std::string canonicalTexture;
    std::vector<std::string> debugCopies;
};

struct DepthBin {
    int width = 0, height = 0;
    std::vector<float> depth;
    bool valid() const { return width > 0 && height > 0 && !depth.empty(); }
};
bool loadDepthMetricBin(const std::string& path, DepthBin& out);

}

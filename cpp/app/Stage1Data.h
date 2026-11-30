#pragma once

#include <string>
#include <vector>
#include <array>
#include <map>
#include <cstdint>
#include "Common.h"

namespace cm {

struct FrameInputs {
    std::string dir;
    std::string patient;
    std::string frameId;
    std::string stem;
    int frameIdx = -1;
    int W = 0, H = 0;
    std::vector<uint8_t> rgb;
    Intrinsics K;
    std::vector<uint8_t> mask;
    long fgPixels = 0;
    std::vector<uint8_t> label8;
    long labelHist[kNumClass + 1] = {0};
    bool hasRgb = false, hasK = false, hasMask = false, hasLabel = false;
};

struct DepthMap {
    int W = 0, H = 0;
    std::vector<float> d;
    float dmin = 0, dmax = 0;
    std::string path;
    bool fromCache = false;
    double seconds = 0;
    std::string cmdLine;
    bool valid() const { return W > 0 && H > 0 && d.size() == size_t(W) * H; }
    float at(int x, int y) const { return d[size_t(y) * W + x]; }
};

struct PointCloud {
    std::vector<float> xyz;
    std::vector<uint8_t> label;
    std::vector<uint8_t> rgb;
    std::vector<int32_t> pix;
    long countPerClass[kNumClass + 1] = {0};
    float bboxMin[3] = {0,0,0}, bboxMax[3] = {0,0,0};
    double centroid[3] = {0,0,0};
    long skippedInvalidDepth = 0;
    size_t n() const { return xyz.size() / 3; }
    void clear() { xyz.clear(); label.clear(); rgb.clear(); pix.clear(); for (auto& c : countPerClass) c = 0; skippedInvalidDepth = 0; }
};

struct LiverModel {
    std::string dir;
    Mesh liver, tumor;
    std::vector<uint8_t> vlabel;
    long countPerClass[kNumClass] = {0};
    std::string labelHeader;
    double centroid[3] = {0,0,0};
    double aabbDiag = 0;
    bool hasLiver = false, hasLabels = false, hasTumor = false;
};

struct BestLine {
    double a = 0, b = 0;
    std::string bestRun;
    long gens = 0;
    std::string aStr, bStr;
    bool operator==(const BestLine& o) const { return aStr == o.aStr && bStr == o.bStr && bestRun == o.bestRun && gens == o.gens; }
    bool operator!=(const BestLine& o) const { return !(*this == o); }
};

struct InitRot {
    bool valid = false;
    std::string preset;
    double scale = 1;
    double tPos[3] = {0,0,0}, dLr[3] = {0,0,0}, dCc[3] = {0,0,0};
};

struct RefLog {
    std::string path;
    bool exists = false;

    std::string batch_line;
    std::string fg_pixels;
    std::string depth_range;
    std::string masked_mesh;
    std::string label_px;
    std::string liver_labels;
    std::string cleanup_comp;
    std::string target_kept;
    std::string prealign;
    std::string initrot;
    std::string voxel_tgt;
    std::string voxel_src1;
    std::string hardgate;
    std::string tumor_export;
    std::string done;
    int prealignCount = 0;
    std::vector<BestLine> best;

    Intrinsics K;
    long fgPixelsNum = 0;
    double depthMin = 0, depthMax = 0;
    long labelHist[kNumClass + 1] = {0};
    long liverLabelCount[kNumClass] = {0};
    long liverLabelN = 0;
    long targetKept = 0;
    double prealignS = 0;
    InitRot initRot;
    double tumorScale = 0;
    std::string sam2Cmd;
    std::string exePath;
    double finalRmse() const { return best.empty() ? 0.0 : best.back().b; }
    const std::string& field(int i) const;
};

struct ReproResult {
    std::string stlPath;
    std::string refStlPath;
    std::vector<float> stlRaw;
    std::vector<float> tumorTri;
    std::vector<double> tumorUnique;
    size_t nTri = 0;
    bool hasStl = false;

    Pose pose;
    double umeyamaRms = 0;
    bool hasPose = false;

    bool hasRefStl = false;
    double stlMaxDiffMm = -1;
    double stlCentroidDiffMm = -1;

    std::string gtProfilePath;
    std::vector<double> gtPts;
    std::vector<double> gtCorr;
    double tre = -1;
    bool hasTre = false;
    double treOfficial = -1;
    void clear() { *this = ReproResult(); }
};

}

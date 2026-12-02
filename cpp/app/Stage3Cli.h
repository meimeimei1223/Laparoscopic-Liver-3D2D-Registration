#pragma once

#include <string>

namespace cm {

struct Run3Args {
    std::string pt = "echoPt3";
    int frame = 0;
    int seed = 20260420;
    std::string arm = "S1";
    int sessions = 100;
    int threads = 24;
    std::string outDir;
    std::string source = "cache";
    bool optimiseScale = true;
    bool verbose = false;

    std::string combine = "a";
    double rimR = 5.0;
    bool rimMerge = false;
    std::string rimLayers = "RLF";

    std::string lineMode = "3d";

    std::string line3dEval;

    bool gpu = false;
    std::string line3dCheck; int checkN = 200; double checkRotDeg = 10.0, checkTransMm = 20.0, checkScale = 0.10;

    bool sil3d = false; std::string sil3dDepth = "inner10"; std::string sil3dEval;

    std::string sil3dCheck;

    std::string sil3dModel = "outline";

    double sil3dRimR = 30.0, sil3dRimL = 5.0; bool sil3dBack = true;

    bool sil3dHand = false;

    bool sil3dFov = false, sil3dDist2d = false;

    std::string initPoses;
    std::string searchLog, searchGate;   // zlreg gui step mode: per-search record files / wait for <dir>/go_<k> before search k (no effect on the result)
    std::string r4Dataset, r4Lines, r4DepthDir, r4EvalDir; bool r4NoTre = false;
    int sil3dSide = -1;
    bool line3dMute = false;
    std::string cloudClasses;
    bool cloudAgnostic = false;
    bool cloudDominant = false;
    float scalePriorKappa = 0;
    float scaleRangeLo = 0, scaleRangeHi = 0;
    float aGroup = 0; std::string a0Only, viewMask; uint32_t cmaSeedOffset = 0;
    float a0Fixed = 0;

    bool line3dVisible = true;

    bool line3dVisSentinel = true, line3dVisMinCount = true;

    bool line3dOrder = false; double line3dOrderStepPx = 5.0, line3dOrderTauPx = 100.0;

    bool sil3dOrder = false;

    bool line3dCross = false; double line3dCrossDPx = 20.0, line3dCrossWMm = 20.0;

    bool line3dCrossVis = true;
};

int run3(const Run3Args& a);

}

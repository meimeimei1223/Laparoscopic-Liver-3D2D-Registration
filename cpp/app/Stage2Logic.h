#pragma once

#include <string>
#include <vector>
#include <map>
#include <functional>
#include <atomic>
#include "Stage2Data.h"
#include "Stage1Logic.h"

namespace cm {

struct Stage2PathArgs {
    std::string root;
    std::string scratchRoot;
    std::string datasetRoot;
    std::string refLogDir;
    std::string refStlRoot;
    std::string cacheRoot;
    std::string workRoot;
    std::string patient; int frame = 0; int seed = 20260420; std::string stem;
    int  source = S2S_AUTO;
    int  mode = S2M_AAA; int ctrlG = 100; int threads = 24; int e6Poses = 20; bool verbatimDriver = false;
};

bool resolveStage2Inputs(const Stage2PathArgs& a, eb::Inputs& out, std::string& workDir, std::string* note = nullptr, std::string* err = nullptr);

}

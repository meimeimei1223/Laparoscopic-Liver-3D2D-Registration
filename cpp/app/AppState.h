#pragma once

#include <string>
#include <vector>
#include <thread>
#include <atomic>
#include <functional>
#include <chrono>
#include "imgui.h"
#include "Common.h"
#include "Stage1Data.h"
#include "Stage1Logic.h"
#include "src/WorkRoot.h"

struct GLFWwindow;

namespace cm {

}
#include "Stage2Data.h"
#include "Stage2Logic.h"
#include "Stage3Data.h"
#include "Stage3Logic.h"
namespace cm {

// The work root: ZLREG_WORK_ROOT if set, else the folder given to CMake.
inline std::string projectRoot() { return toSlash(p2WorkRoot()); }

}

#pragma once

#include <string>
#include <vector>
#include <array>
#include <memory>
#include <mutex>
#include <atomic>
#include <cstdint>
#include <chrono>
#include "Common.h"
#include "Stage1Data.h"
#include "engine/Bridge.h"

namespace cm {

namespace eb = cmdr::bridge;

enum Stage2Mode { S2M_AAA = 0, S2M_MM_FIXED = 1 };
enum Stage2Source { S2S_AUTO = 0, S2S_SCRATCH = 1, S2S_CACHE = 2 };

}
